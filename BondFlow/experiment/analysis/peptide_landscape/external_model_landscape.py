"""Pool existing APCyc/RFpeptide outputs with the corrected peptide landscape.

The external benchmark manifests contain both successful and failed topology
predictions. For a map, a record is retained when its C-alpha trace is complete
and finite. Chemical validity and topology availability remain explicit fields;
unknown/failed topology is never silently converted to a linear bond pattern.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from .joint_weight_sweep import EXTENDED_SOURCE_STYLE
from .landscape import (_import_one_design, _json_record, _topology_vector,
                        conformation_features_from_shape, independent_cycle_rank,
                        write_jsonl)
from .split_linear import sha256

SOURCE_STYLES = EXTENDED_SOURCE_STYLE


def map_eligible(record):
    """Require a complete finite C-alpha vector, while allowing unknown topology."""
    shape = record.get('_shape_feature')
    return bool(record.get('status', 'ok') == 'ok'
                and int(record.get('coordinates_n', 0)) == int(record.get('length', 0))
                and isinstance(shape, (list, tuple, np.ndarray))
                and np.asarray(shape).shape == (133,)
                and np.isfinite(np.asarray(shape, dtype=float)).all())


def normalize_external_record(record, source):
    normalized = dict(record)
    normalized['source'] = source
    normalized['chemically_valid'] = bool(record.get('valid', False))
    normalized['map_eligible'] = map_eligible(record)
    normalized['topology_available'] = record.get('topology_status') == 'known'
    return normalized


def _import_job(job):
    item, source, root = job
    imported = _import_one_design((item, root))
    return normalize_external_record(imported, source)


def import_manifest(path, source, workers=1):
    path = Path(path).resolve()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    jobs = [(row, source, str(path.parent)) for row in rows]
    if workers <= 1:
        return [_import_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        return list(pool.map(_import_job, jobs, chunksize=8))


def _load_reference(reference_root, joint_root):
    records = [json.loads(line) for line in
               (reference_root / 'topology_structure_axes_records.jsonl').read_text().splitlines()
               if line.strip()]
    with np.load(reference_root / 'topology_structure_axes_features.npz') as axes:
        topology = axes['topology_features'].copy()
        conformation = axes['conformation_features'].copy()
        ids = axes['ids'].astype(str).tolist()
    if ids != [str(r.get('id', '')) for r in records]:
        raise ValueError('Reference records and feature IDs are misaligned')
    with np.load(joint_root / 'joint_features.npz') as full:
        shape = full['shape'].copy()
        full_topology = full['topology'].copy()
        full_ids = full['row_index'].copy()
    if len(records) != len(shape) or not np.array_equal(full_ids, np.arange(len(records))):
        raise ValueError('Reference full-shape cache is not row aligned')
    np.testing.assert_array_equal(topology, full_topology)
    return records, topology, shape


def build_combined(reference_root, reference_joint, manifests, output_root, workers=1):
    reference_root = Path(reference_root).resolve()
    reference_joint = Path(reference_joint).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f'Output directory must be new or empty: {output_root}')
    old_records, old_topology, old_shape = _load_reference(reference_root, reference_joint)
    if any(r.get('source') not in {'natural', 'bondflow'} for r in old_records):
        raise ValueError('Reference cache has unexpected source')
    source_records = []
    for source, manifest in manifests.items():
        source_records.extend(import_manifest(manifest, source, workers=workers))
    selected = [r for r in source_records if r['map_eligible']]
    records = []
    for r in old_records:
        row = dict(r)
        row.setdefault('chemically_valid', bool(row.get('valid', False)))
        row.setdefault('map_eligible', True)
        row.setdefault('topology_available', row.get('topology_status') == 'known')
        records.append(row)
    records.extend(selected)
    external_topology = np.vstack([_topology_vector(r) for r in selected]) if selected else np.empty((0, 209))
    external_shape = np.vstack([np.asarray(r['_shape_feature'], dtype=float) for r in selected]) if selected else np.empty((0, 133))
    topology = np.vstack((old_topology, external_topology)).astype(np.float32)
    shape = np.vstack((old_shape, external_shape)).astype(np.float64)
    conformation = conformation_features_from_shape(shape).astype(np.float32)
    if not np.isfinite(topology).all() or not np.isfinite(shape).all():
        raise ValueError('Combined feature matrix contains nonfinite values')
    output_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(source_records, output_root / 'external_candidates.jsonl')
    write_jsonl(selected, output_root / 'external_map_selected.jsonl')
    write_jsonl(records, output_root / 'topology_structure_axes_records.jsonl')
    np.savez_compressed(output_root / 'topology_structure_axes_features.npz',
                        ids=np.asarray([str(r['id']) for r in records]),
                        topology_features=topology,
                        conformation_features=conformation)
    sources = {name: sha256(output_root / name) for name in
               ('topology_structure_axes_records.jsonl', 'topology_structure_axes_features.npz')}
    signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    fit_root = output_root / 'joint_umap_n100_md03_spectral_e800'
    fit_root.mkdir()
    np.savez_compressed(fit_root / 'joint_features.npz', signature=signature,
                        row_index=np.arange(len(records)), topology=topology, shape=shape,
                        beta1=np.asarray([independent_cycle_rank(r) for r in records]))
    summary = {
        'reference_root': str(reference_root), 'reference_joint': str(reference_joint),
        'manifests': {source: str(Path(path).resolve()) for source, path in manifests.items()},
        'source_counts_all_candidates': dict(Counter(r['source'] for r in source_records)),
        'source_counts_map_selected': dict(Counter(r['source'] for r in selected)),
        'source_counts_pooled': dict(Counter(r['source'] for r in records)),
        'topology_status_all_candidates': {source: dict(Counter(r.get('topology_status')
            for r in source_records if r['source'] == source)) for source in manifests},
        'topology_status_map_selected': {source: dict(Counter(r.get('topology_status')
            for r in selected if r['source'] == source)) for source in manifests},
        'chemical_validity_map_selected': {source: dict(Counter(bool(r.get('chemically_valid'))
            for r in selected if r['source'] == source)) for source in manifests},
        'n_records': len(records), 'n_reference_records': len(old_records),
        'n_external_candidates': len(source_records), 'n_external_map_selected': len(selected),
        'feature_dimensions': {'topology': int(topology.shape[1]), 'shape': int(shape.shape[1]),
                               'conformation': int(conformation.shape[1])},
        'source_hashes': sources, 'joint_feature_signature': signature,
        'map_policy': 'Keep complete finite C-alpha traces from status=ok manifests; preserve topology_status and chemically_valid flags; unknown topology is not relabeled as linear.',
        'source_styles': SOURCE_STYLES, 'created_unix': time.time(),
    }
    (output_root / 'external_model_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv=None):
    project = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--reference-joint', type=Path, required=True)
    parser.add_argument('--apcyc-manifest', type=Path, required=True)
    parser.add_argument('--rfpeptide-manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('workers must be positive')
    summary = build_combined(
        args.reference_root, args.reference_joint,
        {'apcyc': args.apcyc_manifest, 'rfpeptide': args.rfpeptide_manifest},
        args.output_root, workers=args.workers)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
