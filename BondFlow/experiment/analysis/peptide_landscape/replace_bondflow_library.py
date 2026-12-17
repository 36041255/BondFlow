"""Replace generated samples while retaining the exact corrected PDB reference.

Read all declared sidecar bonds, including upstream failed bonds. Reuse existing
landscape checks/chemistry classes and cached reference features; no threshold
relaxation, reference rescan, geometric redundancy policy change, or old generated
sample retention. Run joint_weight_sweep against the resulting cache separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from BondFlow.experiment.model_eval.benchmark_structures import read_peptide
from .joint_weight_sweep import load_shape_checkpoint
from .landscape import (_import_one_design, _topology_vector, conformation_features_from_shape,
                        independent_cycle_rank, write_jsonl)
from .split_linear import sha256
from .umap_axes import load_cached_features


def import_refined_design(path, library_id, peptide_chain='A'):
    """Import one structure without discarding failed sidecar bonds or flags."""
    path = Path(path).resolve()
    sidecar = path.with_name('bonds_' + path.stem + '.txt')
    if not sidecar.is_file():
        raise ValueError(f'Missing required bond sidecar: {sidecar}')
    with sidecar.open() as handle:
        reader = csv.DictReader(handle)
        required = {'res1_chain', 'res2_chain', 'res1_idx', 'res2_idx',
                    'atom1_name', 'atom2_name', 'is_valid'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Unrecognized sidecar schema: {sidecar}')
        rows = list(reader)
    if any(row['res1_chain'] != peptide_chain or row['res2_chain'] != peptide_chain for row in rows):
        raise ValueError(f'Sidecar includes another chain: {sidecar}')
    if any(row['is_valid'] not in {'0', '1'} for row in rows):
        raise ValueError(f'Unexpected sidecar validity flag: {sidecar}')
    peptide = read_peptide(path, peptide_chain)
    # Sidecar endpoints in this export are numbered 1..L, matching the PDB. Abort
    # rather than silently dropping an edge that the generic reader filtered.
    declared = {frozenset(((int(row['res1_idx']), row['atom1_name']),
                           (int(row['res2_idx']), row['atom2_name']))) for row in rows}
    imported = {frozenset(((b['res1'], b['atom1']), (b['res2'], b['atom2'])))
                for b in peptide['bonds']}
    if len(declared) != len(rows) or not declared.issubset(imported):
        raise ValueError(f'Duplicate or unretained declared sidecar bond: {sidecar}')
    item = {**peptide, 'dataset_id': library_id, 'model_id': 'bondflow', 'target_id': '',
            'design_id': f'{library_id}__{path.stem}', 'structure_path': str(path), 'status': 'ok',
            'structure_sha256': sha256(path), 'bonds_sha256': sha256(sidecar),
            'n_declared_bonds': len(rows), 'upstream_bond_flags': [int(r['is_valid']) for r in rows],
            'upstream_all_bonds_valid': all(r['is_valid'] == '1' for r in rows)}
    record = _import_one_design((item, str(path.parent)))
    reasons = []
    if record.get('status') != 'ok':
        reasons.append('import_error')
    if not record.get('backbone_valid', False):
        reasons.append('backbone')
    if not record.get('validity', {}).get('valid', False):
        reasons.append('bond_distance')
    if not record.get('topology_validity', {}).get('valid', False):
        reasons.append('topology_chemistry')
    if record.get('topology_status') != 'known':
        reasons.append('unknown_topology')
    if record.get('coordinates_n') != record.get('length'):
        reasons.append('incomplete_ca')
    record['rejection_reasons'] = reasons
    record['valid'] = bool(record.get('valid') and not reasons)
    return record


def _import_job(job):
    return import_refined_design(*job)


def replacement_cohort(reference_records, reference_topology, reference_shape, imported):
    """Select natural rows by source; append only valid replacement rows."""
    if len(reference_topology) != len(reference_records) or len(reference_shape) != len(reference_records):
        raise ValueError('Reference feature row count mismatch')
    indices = [i for i, row in enumerate(reference_records) if row.get('source') == 'natural']
    natural = [{k: v for k, v in reference_records[i].items()
                if k not in {'topology_pc1', 'structure_pc1'}} for i in indices]
    generated = [r for r in imported if r.get('valid')]
    if any(r.get('source') != 'bondflow' for r in generated):
        raise ValueError('Replacement rows must be BondFlow samples')
    topology = np.vstack([reference_topology[indices]] +
                         ([_topology_vector(r)[None] for r in generated]))
    shape = np.vstack([reference_shape[indices]] +
                      ([np.asarray(r['_shape_feature'])[None] for r in generated]))
    if not np.isfinite(topology).all() or not np.isfinite(shape).all():
        raise ValueError('Nonfinite pooled features')
    return natural + generated, topology, shape


def main(argv=None):
    project = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bondflow-root', type=Path, required=True)
    parser.add_argument('--library-id', default='monomer_20261203')
    parser.add_argument('--peptide-chain', default='A')
    parser.add_argument('--reference-root', type=Path,
                        default=project / 'outputs/peptide_landscape_corrected_20261126')
    parser.add_argument('--reference-joint', type=Path)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args(argv)
    started = time.monotonic()
    if args.workers < 1:
        parser.error('workers must be positive')
    output = args.output_root.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Use an empty new output-root to preserve prior outputs')
    paths = sorted(args.bondflow_root.resolve().glob('final_refined_structure_*.pdb'),
                   key=lambda p: int(p.stem.rsplit('_', 1)[-1]))
    if not paths:
        parser.error('No final_refined_structure_*.pdb files found')
    reference_joint = args.reference_joint or (
        args.reference_root / 'joint_umap_n100_md03_spectral_e800_20261203')
    manifest = json.loads((reference_joint / 'run_manifest.json').read_text())
    hashes = {name: sha256(args.reference_root / name) for name in (
        'topology_structure_axes_records.jsonl', 'topology_structure_axes_features.npz')}
    if hashes != manifest['sources_sha256']:
        raise ValueError('Reference cache hashes differ from the saved joint run')
    old_records, old_topology, old_conformation = load_cached_features(args.reference_root)
    feature_path = reference_joint / 'joint_features.npz'
    if sha256(feature_path) != manifest['feature_sha256']:
        raise ValueError('Reference full-shape cache hash differs from the saved joint run')
    signature = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    old_shape = load_shape_checkpoint(feature_path, signature, len(old_records))
    with np.load(feature_path) as cached:
        np.testing.assert_array_equal(cached['topology'], old_topology)
    np.testing.assert_allclose(conformation_features_from_shape(old_shape), old_conformation,
                               atol=1e-6, rtol=1e-6)
    jobs = [(str(path), args.library_id, args.peptide_chain) for path in paths]
    print(f'Importing {len(jobs)} replacement structures with {args.workers} CPU processes', flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        imported = list(pool.map(_import_job, jobs, chunksize=8))
    records, topology, shape = replacement_cohort(old_records, old_topology, old_shape, imported)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(imported, output / 'bondflow_candidates.jsonl')
    write_jsonl([r for r in imported if r['valid']], output / 'bondflow_selected.jsonl')
    write_jsonl([r for r in imported if not r['valid']], output / 'bondflow_rejected.jsonl')
    write_jsonl([r for r in records if r['source'] == 'natural'] + imported, output / 'records.jsonl')
    write_jsonl(records, output / 'topology_structure_axes_records.jsonl')
    np.savez_compressed(output / 'topology_structure_axes_features.npz',
                        ids=np.array([r['id'] for r in records]),
                        topology_features=topology.astype(np.float32),
                        conformation_features=conformation_features_from_shape(shape).astype(np.float32))
    new_hashes = {name: sha256(output / name) for name in hashes}
    new_signature = hashlib.sha256(json.dumps(new_hashes, sort_keys=True).encode()).hexdigest()
    joint_output = output / 'joint_umap_n100_md03_spectral_e800'
    joint_output.mkdir()
    np.savez_compressed(joint_output / 'joint_features.npz', signature=new_signature,
                        row_index=np.arange(len(records)), topology=topology.astype(np.float32),
                        shape=shape, beta1=np.array([independent_cycle_rank(r) for r in records]))
    counts = dict(Counter(r['source'] for r in records))
    summary = {'bondflow_root': str(args.bondflow_root.resolve()), 'library_id': args.library_id,
               'n_bondflow_candidates': len(imported), 'n_bondflow_valid': counts.get('bondflow', 0),
               'n_bondflow_rejected': sum(not r['valid'] for r in imported),
               'source_counts': counts, 'reference_root': str(args.reference_root.resolve()),
               'reference_joint': str(reference_joint.resolve()), 'reference_hashes': hashes,
               'reference_joint_features_sha256': sha256(feature_path),
               'n_old_bondflow_excluded': sum(r['source'] == 'bondflow' for r in old_records),
               'rejection_counts_overlapping': dict(Counter(reason for r in imported
                   for reason in r['rejection_reasons'])),
               'length_distribution': {s: dict(sorted(Counter(r['length'] for r in records
                   if r['source'] == s).items())) for s in counts},
               'beta1_distribution': {s: dict(sorted(Counter(independent_cycle_rank(r) for r in records
                   if r['source'] == s).items())) for s in counts},
               'selected_topology_types': dict(Counter(r['topology_type'] for r in imported if r['valid'])),
               'selected_upstream_all_bonds_valid': dict(Counter(r['upstream_all_bonds_valid']
                   for r in imported if r['valid'])),
               'input_files': [{'path': r['structure_path'], 'sha256': r['structure_sha256'],
                                'bonds_path': r['bonds_path'], 'bonds_sha256': r['bonds_sha256']}
                               for r in imported],
               'policy': {'thresholds': 'Unchanged existing landscape distance/chemistry/backbone checks',
                          'backbone_cn_angstrom': [1.1, 1.8],
                          'sidecar': 'All declared bonds retained regardless of upstream is_valid flag; generic reader may also add positive geometric detections',
                          'upstream_flags': 'Reported separately; not a new selection criterion',
                          'ester_class': 'Sidechain esters retain historical other classification',
                          'deduplication': 'Reference unchanged; all valid generated samples, as in the previous joint run; no RMSD deduplication',
                          'quality_scope': 'Local backbone/bond distances and supported endpoint checks; not full stereochemical or stability validation'},
               'script_sha256': sha256(Path(__file__)), 'seconds': time.monotonic() - started}
    (output / 'library_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('n_bondflow_candidates', 'n_bondflow_valid',
        'n_bondflow_rejected', 'source_counts', 'rejection_counts_overlapping',
        'selected_upstream_all_bonds_valid')}, indent=2), flush=True)
    print(f'Prepared cache: {output}; joint output: {joint_output}', flush=True)


if __name__ == '__main__':
    main()
