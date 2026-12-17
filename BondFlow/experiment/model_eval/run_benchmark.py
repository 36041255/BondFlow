#!/usr/bin/env python3
"""One YAML/one command: generate, evaluate and aggregate cyclic peptide designs."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
import csv
import importlib.metadata
import json
import logging
import math
import os
import shutil
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
import uuid
import hashlib

import yaml

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'BondFlow.experiment.model_eval'

from .benchmark_config import load_config, metric_options, STAGES
from .benchmark_metrics import search_novelty, run_existing
from .benchmark_models import normalize_legacy, run_model
from .benchmark_state import atomic_json, file_hash, fingerprint, cache_valid, save_state
from .benchmark_structures import (classify_bond, import_designs, read_jsonl, write_jsonl,
                                   topology_type, STRUCT_EXTS, ID_KEYS)
from .benchmark_timing import (TIMING_FILE, imports_designs, measure_generation,
                               bind_generation_timing, generation_timing_summary)
from .peptide_reference import load_reference_manifest, structural_coverage
from .topology_metrics import deduplicate_topology_records, topology_metrics

LOG = logging.getLogger('benchmark')
HERE = Path(__file__).resolve().parent
REFOLD_METRICS = {'refold', 'complex_refold'}
CACHEABLE_METRIC_STATUSES = {'ok', 'unsupported', 'no_hit'}
HF4_RMSD_THRESHOLDS = {
    'linear': 3.0,
    'head_tail': 1.0,
    'disulfide': 2.0,
    'disulfide+head_tail': 2.0,
}


def _write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ID_KEYS
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    tmp.replace(path)


def _archive_results(out, names):
    paths = [out / name for name in names if (out / name).exists()]
    if paths:
        previous = out / 'history' / uuid.uuid4().hex
        previous.mkdir(parents=True)
        for path in paths:
            shutil.move(str(path), str(previous / path.name))


def _inputs(dataset, records=(), model=None):
    paths = [p for p in Path(dataset['benchmark_dir']).glob('*') if p.suffix.lower() in STRUCT_EXTS]
    for source in dataset.get('design_roots', {}).values():
        if isinstance(source, str):
            source = {'root': source}
        if source.get('manifest'):
            paths.append(Path(source['manifest']))
        if source.get('root'):
            paths.extend(p for p in Path(source['root']).rglob('*') if p.is_file() and p.suffix.lower() in STRUCT_EXTS | {'.txt', '.json'})
    for row in records:
        paths.extend(Path(row[k]) for k in ('structure_path', 'bonds_path') if row.get(k))
    if model and model.get('ranked_run_root'):
        source = Path(model['ranked_run_root'])
        paths.extend(p for p in (source / 'specs').glob('*') if p.is_file())
        paths.extend(p for p in (source / 'boltzgen_runs').glob('*/*/final_ranked_designs/**/*')
                     if p.is_file() and p.suffix.lower() in STRUCT_EXTS | {'.csv'})
        if (source / 'manifest.jsonl').is_file():
            paths.append(source / 'manifest.jsonl')
    return paths


def _provenance(config):
    """Hash tool code/weights once per run, not once per peptide."""
    result = {'python': sys.version, 'packages': {}, 'sources': {}, 'assets': {}}
    for name in ('numpy', 'biopython', 'PyYAML', 'pandas'):
        try:
            result['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result['packages'][name] = None
    for p in HERE.rglob('*.py'):
        result['sources'][str(p)] = file_hash(p)
    for p in HERE.rglob('*.sh'):
        result['sources'][str(p)] = file_hash(p)
    evaluator = HERE.parent / 'analysis/evaluate_benchmark_designs.py'
    result['sources'][str(evaluator)] = file_hash(evaluator)
    for directory in (HERE.parent / 'analysis', HERE.parents[1] / 'data'):
        for source in directory.glob('*.py'):
            result['sources'][str(source)] = file_hash(source)
    def visit(value):
        if not isinstance(value, dict):
            return
        for key, v in value.items():
            if isinstance(v, dict):
                visit(v)
            elif isinstance(v, str) and key in {'bundle', 'checkpoint', 'ckpt', 'model_dir', 'root', 'pdb_db', 'training_db',
                                               'binary', 'usalign_path', 'link_csv', 'template_cfg', 'guidance_file',
                                               'config', 'rf_ckpt_override', 'cpsea_root', 'cpsea_relax_dir'}:
                p = Path(v)
                if key in {'pdb_db', 'training_db'}:
                    # A database prefix is itself usually a data file, alongside
                    # separate coordinates, lookup tables and indexes.
                    parts = sorted(p.parent.glob(p.name + '*'))
                    result['assets'][v] = {'files': {str(q): [q.stat().st_size, q.stat().st_mtime_ns] for q in parts if q.is_file()}}
                elif p.is_file():
                    result['assets'][v] = {'sha256': file_hash(p)}
                elif p.is_dir():
                    markers = sorted(p.glob('*provenance*.json')) + sorted(p.glob('*deployment*.json'))
                    result['assets'][v] = {'markers': {str(q): file_hash(q) for q in markers}}
                    if (p / '.git').exists():
                        r = subprocess.run(['git', '-C', str(p), 'rev-parse', 'HEAD'], capture_output=True, text=True)
                        result['assets'][v]['revision'] = r.stdout.strip()
                    if key == 'model_dir':
                        result['assets'][v]['weights'] = {q.name: file_hash(q) for q in p.glob('*.bin')}
                    if key == 'root':
                        actual = {}
                        for folder, directories, files in os.walk(p):
                            directories[:] = [d for d in directories if d not in {
                                'env', '.git', '__pycache__', 'smoke', 'checkpoints', 'outputs',
                                'upstream', 'build', 'dist', '.cache'} and not d.startswith('.')]
                            for name in files:
                                source = Path(folder) / name
                                if source.suffix in {'.py', '.xml'}:
                                    actual[str(source.relative_to(p))] = file_hash(source)
                        result['assets'][v]['actual_sources'] = actual
    visit(config)
    novelty = metric_options(config, 'novelty')
    if novelty is False:
        novelty = metric_options(config, 'complex_novelty')
    if novelty is not False:
        try:
            result['foldseek_version'] = subprocess.run([novelty.get('binary', 'foldseek'), 'version'], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            result['foldseek_version'] = 'unavailable'
    return result


def _metric_result(prefix, result):
    return {f'{prefix}_{k}': v for k, v in result.items()}


def _is_finite_number(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _hf4_supported_topology(record):
    """Return the verified HighFold4 topology, or ``None`` when unsupported.

    ``topology_type`` is derived from realized geometry and can fall back to
    ``linear`` when an unsupported declared bond was not realized.  RMSD
    denominators must therefore use the declared topology and the explicit
    bond records instead of that fallback label.
    """
    if record.get('status', 'ok') != 'ok':
        return None
    declared = str(record.get('declared_topology_type') or record.get('planned_topology') or '').strip().lower()
    declared_parts = set(declared.split('+')) if declared else set()
    if declared_parts and declared_parts.issubset({'disulfide', 'head_tail'}):
        declared = '+'.join(sorted(declared_parts))
    bonds = record.get('bonds')
    if not isinstance(bonds, list):
        return None

    sequence = record.get('sequence', '')
    bond_types = []
    for bond in bonds:
        if not isinstance(bond, dict):
            return None
        bond_type = str(bond.get('type') or '').strip().lower()
        if not bond_type:
            try:
                bond_type = classify_bond(
                    bond['res1'], bond['atom1'], bond['res2'], bond['atom2'], len(sequence))
            except (KeyError, TypeError, ValueError):
                return None
        if bond_type not in {'disulfide', 'head_tail'}:
            return None
        # When a sequence is available, verify the atom mapping as HighFold4
        # does.  Legacy minimal manifests may omit sequence, so their explicit
        # bond type remains usable for aggregation.
        if sequence:
            try:
                if classify_bond(bond['res1'], bond['atom1'], bond['res2'], bond['atom2'],
                                len(sequence)) != bond_type:
                    return None
            except (KeyError, TypeError, ValueError):
                return None
        bond_types.append(bond_type)

    if not bond_types:
        # An empty bond list is linear only when it was actually declared as
        # linear (or when legacy records have no declaration at all).
        return 'linear' if declared in {'', 'linear'} else None

    actual = '+'.join(sorted(set(bond_types)))
    if declared in {'isopeptide', 'lactone', 'other', 'unknown'}:
        return None
    if declared and declared != actual:
        # Do not let a stale/realized topology label silently change the
        # topology whose HighFold4 support is being measured.
        return None
    return actual if actual in HF4_RMSD_THRESHOLDS else None


def _hf4_rmsd_thresholds(config):
    thresholds = dict(HF4_RMSD_THRESHOLDS)
    options = config.get('metrics', {}).get('self_consistency', False)
    if isinstance(options, dict):
        configured = options.get('rmsd_pass_thresholds', {})
        if isinstance(configured, dict):
            for topology, value in configured.items():
                if topology in thresholds:
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value) and value >= 0:
                        thresholds[topology] = value
    return thresholds


def _hf4_rmsd_summary(records, config):
    """Summarize topology-specific monomer scRMSD pass rates.

    Unsupported chemical topologies are excluded from the denominator.  The
    micro rate is passed/supported, while the macro rate is the unweighted mean
    of per-topology rates with at least one supported record.  Missing or
    non-finite RMSDs remain in ``supported`` but not ``valid`` or ``passed``.
    """
    thresholds = _hf4_rmsd_thresholds(config)
    by_type = {topology: {'supported': 0, 'valid': 0, 'passed': 0}
               for topology in thresholds}
    for record in records:
        topology = _hf4_supported_topology(record)
        if topology is None:
            continue
        stats = by_type[topology]
        stats['supported'] += 1
        value = record.get('scRMSD')
        if not _is_finite_number(value):
            continue
        stats['valid'] += 1
        if float(value) <= thresholds[topology]:
            stats['passed'] += 1

    supported = sum(item['supported'] for item in by_type.values())
    valid = sum(item['valid'] for item in by_type.values())
    passed = sum(item['passed'] for item in by_type.values())
    per_type_rates = [item['passed'] / item['supported'] for item in by_type.values()
                      if item['supported']]
    result = {
        'HF4_scRMSD_Passed_n': passed,
        'HF4_scRMSD_Supported_n': supported,
        'HF4_scRMSD_Valid_n': valid,
        'HF4_scRMSD_Pass_Rate_Micro': passed / supported if supported else None,
        'HF4_scRMSD_Pass_Rate_Macro': (sum(per_type_rates) / len(per_type_rates)
                                       if per_type_rates else None),
        'HF4_scRMSD_Valid_Rate': valid / supported if supported else None,
    }
    for topology, threshold in thresholds.items():
        label = _metric_type_label(topology)
        item = by_type[topology]
        result[f'HF4_scRMSD_Threshold_{label}'] = threshold
        result[f'HF4_scRMSD_Passed_n_{label}'] = item['passed']
        result[f'HF4_scRMSD_Supported_n_{label}'] = item['supported']
        result[f'HF4_scRMSD_Valid_n_{label}'] = item['valid']
        result[f'HF4_scRMSD_Pass_Rate_{label}'] = (
            item['passed'] / item['supported'] if item['supported'] else None)
    # Keep explicit zero counts for unsupported declared topologies that occur
    # in this model's records, so summaries make the excluded denominator
    # visible (for example ``HF4_scRMSD_Supported_n_isopeptide = 0``).
    unsupported_labels = set()
    for record in records:
        declared = str(record.get('declared_topology_type') or record.get('planned_topology') or '').strip()
        if declared and declared not in thresholds:
            unsupported_labels.add(_metric_type_label(declared))
    for label in unsupported_labels:
        result.setdefault(f'HF4_scRMSD_Passed_n_{label}', 0)
        result.setdefault(f'HF4_scRMSD_Supported_n_{label}', 0)
        result.setdefault(f'HF4_scRMSD_Valid_n_{label}', 0)
        result.setdefault(f'HF4_scRMSD_Pass_Rate_{label}', None)
    return result


def _binding_energy_improvement(record):
    if record.get('status') != 'ok':
        return None
    try:
        reference = float(record['Benchmark_Binding_Energy_dG'])
        design = float(record['Binding_Energy_dG'])
    except (KeyError, TypeError, ValueError):
        return None
    improvement = reference - design
    return improvement if math.isfinite(improvement) else None


def _set_benchmark_closure(row, *, evaluated):
    # The manifest carries adapter diagnostics; the benchmark uses link.csv geometry.
    if row.get('closure_standard') != 'link_csv_geometry':
        for key in ('closure_status', 'closure_error', 'closure_distances', 'chemical_closure_validated'):
            if key in row:
                row.setdefault('model_' + key, row.pop(key))
    row['closure_standard'] = 'link_csv_geometry'
    if not evaluated or row.get('status') != 'ok':
        row.pop('Cyclization_Success', None)
        row['closure_status'] = 'not_run'
        return
    score = str(row.get('Cyclization_Success', ''))
    if score in {'1', '1.0', '0', '0.0'}:
        row['closure_status'] = 'passed' if float(score) else 'failed'
    else:
        row.pop('Cyclization_Success', None)
        row['closure_status'] = 'error'


def _metric_type_label(value):
    return str(value).replace('+', '_plus_').replace('-', '_')


def _put_reference_value(fields, prefix, item):
    fields[prefix] = item.get('value')
    fields[prefix + '_n_valid'] = item.get('n')
    fields[prefix + '_status'] = item.get('status')


def flatten_reference_metrics(result):
    """Flatten reference metric JSON into stable summary CSV columns."""
    fields = {}
    structural = result.get('structural', {})
    fields['ShortPeptide_PDB_Matching_qTM'] = structural.get('matching_qtm')
    fields['ShortPeptide_PDB_Matching_qTM_n_valid'] = structural.get('n_matched', 0)
    fields['ShortPeptide_PDB_Coverage_status'] = structural.get('status')
    for threshold, item in structural.get('coverage', {}).items():
        _put_reference_value(fields, f'ShortPeptide_PDB_Coverage_at_{threshold}', item)
    topology = result.get('topology', {})
    fields['Topology_Distance_Version'] = topology.get('distance_version', 'cs_ged_separate_ring_v1')
    for metric_name in ('novelty', 'matching'):
        metric = topology.get(metric_name, {})
        title = 'Topology_Novelty_CS_GED' if metric_name == 'novelty' else 'Topology_Matching_CS_GED'
        for aggregate in ('micro', 'macro'):
            item = metric.get(aggregate, {})
            prefix = title if aggregate == 'micro' else title + '_Macro'
            _put_reference_value(fields, prefix, item)
            if 'n_types' in item:
                fields[prefix + '_n_types'] = item['n_types']
        for typ, item in metric.get('by_type', {}).items():
            label = _metric_type_label(typ)
            _put_reference_value(fields, f'{title}_{label}', item)
            if 'reference_n' in item:
                fields[f'{title}_{label}_reference_n'] = item['reference_n']
            if 'generated_n' in item:
                fields[f'{title}_{label}_generated_n'] = item['generated_n']
            within = item.get('within_type')
            if within:
                _put_reference_value(fields, f'{title}_within_type_{label}', within)
    coverage = topology.get('coverage', {})
    for aggregate in ('micro', 'macro'):
        for threshold, item in coverage.get(aggregate, {}).items():
            aggregate_label = '' if aggregate == 'micro' else '_Macro'
            prefix = f'Topology_Coverage_CS_GED{aggregate_label}_at_{threshold}'
            _put_reference_value(fields, prefix, item)
            if 'n_types' in item:
                fields[prefix + '_n_types'] = item['n_types']
    for typ, threshold_values in coverage.get('by_type', {}).items():
        label = _metric_type_label(typ)
        for threshold, item in threshold_values.items():
            _put_reference_value(fields, f'Topology_Coverage_CS_GED_{label}_at_{threshold}', item)
    diversity = topology.get('diversity', {})
    fields['Topology_Diversity_MeanPairCSGED'] = diversity.get('mean_pair_cs_ged')
    fields['Topology_Diversity_MeanPairCSGED_n_pairs'] = diversity.get('pair_n', 0)
    fields['Topology_Diversity_status'] = diversity.get('status')
    for threshold, value in diversity.get('entropy', {}).items():
        fields[f'Topology_Diversity_Entropy_at_{threshold}'] = value
        fields[f'Topology_Diversity_Entropy_at_{threshold}_clusters'] = diversity.get('cluster_n', {}).get(threshold)
    fields['Reference_Metrics_status'] = result.get('status')
    return fields


def evaluate_reference_metrics(records, dataset, config, out):
    """Evaluate peptide-only reference metrics once for one dataset/model."""
    options = metric_options(config, 'peptide_reference')
    if options is False:
        return None
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    manifest = options.get('manifest') or dataset.get('peptide_reference_manifest')
    result = {'status': 'unavailable', 'error': '', 'reference_manifest': manifest or '',
              'structural': {'status': 'unavailable', 'error': 'reference manifest is not configured'},
              'topology': {'status': 'unavailable', 'error': 'reference manifest is not configured'}}
    try:
        if not manifest:
            raise ValueError('metrics.peptide_reference.manifest is required')
        references = load_reference_manifest(manifest, options.get('structures_root'))
        if options.get('exclude_same_pdb_id'):
            generated_ids = {str(row.get('target_id', '')).lower() for row in records}
            references = [row for row in references if str(row.get('pdb_id', '')).lower() not in generated_ids]
        result['reference_n_total'] = len(references)
        topology_references = deduplicate_topology_records(
            references, options.get('deduplicate', 'none'))
        topology_generated = deduplicate_topology_records(
            [row for row in records if row.get('status', 'ok') == 'ok'],
            options.get('deduplicate', 'none'))
        result['topology'] = topology_metrics(
            topology_generated, topology_references,
            options.get('topology_thresholds', [0.1, 0.2, 0.3]),
            options.get('topology_weights'),
        )
        manifest_digest = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()[:16]
        structural_options = {**options, 'reference_cache_dir': str(
            output.parent / f'.peptide_reference_cache_v2_{manifest_digest}')}
        result['structural'] = structural_coverage(records, references, structural_options,
                                                   output / 'reference')
        result['status'] = 'ok' if (result['topology'].get('status') == 'ok'
                                    or result['structural'].get('status') in {'ok', 'no_hit'}) else 'unavailable'
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        result.update(status='error', error=str(exc))
    atomic_json(output / 'reference_metrics.json', result)
    return result


def _run_metric(record, model_id, name, options, directory, gpu_slots):
    gpu = gpu_slots.get() if name in REFOLD_METRICS else None
    try:
        LOG.info('%s/%s %s %s%s', record['target_id'], record['design_id'], model_id,
                 name, f' GPU {gpu}' if gpu is not None else '')
        if name == 'refold':
            from .highfold4 import refold_design
            return refold_design(record, options, directory, gpu=gpu)
        if name == 'complex_refold':
            from .highfold4 import complex_refold_design
            return complex_refold_design(record, options, directory, gpu=gpu)
        return search_novelty(record, options, directory)
    except Exception as exc:
        if name == 'refold':
            return dict(scRMSD=None, PLDDT=None, refolded_path=None,
                        refold_status='error', refold_error=str(exc))
        if name == 'complex_refold':
            return dict(complex_scRMSD=None, complex_PLDDT=None, complex_refolded_path=None,
                        complex_refold_status='error', complex_refold_error=str(exc))
        return dict(max_qtm=None, novelty=None, status='error', error=str(exc))
    finally:
        if gpu is not None:
            gpu_slots.put(gpu)


def _record_metric(row, name, result, errors):
    if name in REFOLD_METRICS:
        row.update(result)
        status = result[f'{name}_status']
        message = result.get(f'{name}_error')
    else:
        row.update(_metric_result(name, result))
        if name == 'novelty':
            row['novelty_mode'] = result.get('mode', 'peptide_only')
        status = result['status']
        message = result.get('error')
    if status not in CACHEABLE_METRIC_STATUSES | {'unsupported_topology', 'unavailable'}:
        errors.append(f'{row["design_id"]}/{name}: {message or status}')
    return status


def _merge_existing(future, rows, existing_metrics, energy_requested, errors):
    try:
        legacy = future.result()
        if not legacy:
            return
        with legacy.open() as handle:
            lookup = {str(Path(r['Design_Path']).resolve()): r for r in csv.DictReader(handle)}
    except Exception as exc:
        errors.append(str(exc))
        for row in rows:
            row.update(existing_status='error', existing_error=str(exc),
                       realized_bonds=[], realized_topology_status='unavailable')
        return

    required = []
    if 'tm' in existing_metrics:
        required += ['TMscore_DesignNorm', 'TMscore_RefNorm']
    if energy_requested:
        required += ['Binding_Energy_dG']
    for row in rows:
        match = lookup.get(str(Path(row['structure_path']).resolve()))
        issues = []
        if not match:
            issues.append(f'No existing metrics for {row["design_id"]}')
            row.setdefault('realized_bonds', [])
            row.setdefault('realized_topology_status', 'unavailable')
        else:
            for key, value in match.items():
                if key in row:
                    continue
                if key in {'declared_bonds', 'realized_bonds', 'closure_edges'} and isinstance(value, str):
                    # The legacy evaluator writes list-valued fields through
                    # pandas CSV. Accept both JSON and Python-list spellings.
                    try:
                        value = json.loads(value)
                    except (TypeError, ValueError):
                        try:
                            value = ast.literal_eval(value)
                        except (SyntaxError, ValueError):
                            pass
                row[key] = value
            if match.get('Error'):
                issues.append(match['Error'])
            for key in required:
                if key == 'Binding_Energy_dG' and match.get('Binding_Energy_Status') == 'unsupported':
                    continue
                try:
                    valid = math.isfinite(float(match.get(key)))
                except (ValueError, TypeError):
                    valid = False
                if not valid:
                    message = match.get('Binding_Energy_Error') if key == 'Binding_Energy_dG' else None
                    issues.append(f'{row["design_id"]}: {message or f"{key} missing or nonfinite"}')
            bond_error = match.get('Bond_Eval_Error')
            if 'bond' in existing_metrics and bond_error and 'inferred from structure' not in bond_error:
                issues.append(bond_error)
            if match.get('Error') or 'realized_bonds' not in match:
                # A missing per-edge result is an unavailable topology check,
                # never evidence that the declared topology was realized.
                row.setdefault('realized_bonds', [])
                row.setdefault('realized_topology_status', 'unavailable')
        row.update(existing_status='error' if issues else 'ok', existing_error='; '.join(issues))
        errors.extend(issues)


def evaluate(records, dataset, model_id, config, out, provenance):
    rows = [{**r, 'topology_type': topology_type(r)} for r in records]
    for row in rows:
        row.setdefault('declared_bonds', deepcopy(row.get('bonds', [])))
        row.setdefault('declared_topology_type', topology_type(row))
    existing_metrics = config['metrics'].get('existing', [])
    energy_requested = metric_options(config, 'energy') is not False
    valid_rows = [row for row in rows if row['status'] == 'ok']
    topology_requested = metric_options(config, 'peptide_reference') is not False
    existing_requested = bool(valid_rows) and (bool(existing_metrics) or energy_requested or topology_requested)
    resources = config.get('resources', {})
    cpu_workers = int(resources.get('cpu_workers', 4))
    errors = []
    for row in rows:
        _set_benchmark_closure(row, evaluated=False)

    metric_options_by_name = {}
    novelty = metric_options(config, 'novelty')
    novelty_threads = 1
    if novelty is not False:
        novelty_threads = min(max(1, int(novelty.get('threads', 4))), cpu_workers)
        options = {**novelty, 'threads': novelty_threads,
                   'mode': novelty.get('mode', 'peptide_only'),
                   'pdb_db': dataset.get('pdb_db', novelty.get('pdb_db'))}
        metric_options_by_name['novelty'] = options
        training = dataset.get('training_db', novelty.get('training_db'))
        if model_id == 'bondflow' and training:
            metric_options_by_name['training_novelty'] = {**options, 'pdb_db': training}
    complex_novelty = metric_options(config, 'complex_novelty')
    if complex_novelty is not False:
        base = novelty if isinstance(novelty, dict) else {}
        complex_options = {**base, **complex_novelty,
                           'mode': 'complex_context',
                           'threads': min(max(1, int(complex_novelty.get(
                               'threads', base.get('threads', 4)))), cpu_workers),
                           'pdb_db': dataset.get('pdb_db', complex_novelty.get(
                               'pdb_db', base.get('pdb_db')))}
        metric_options_by_name['complex_novelty'] = complex_options
    for name, key in (('refold', 'self_consistency'), ('complex_refold', 'complex_self_consistency')):
        options = metric_options(config, key)
        if options is not False:
            metric_options_by_name[name] = options

    novelty_jobs, refold_jobs = [], []
    unavailable = {}
    for name, options in metric_options_by_name.items():
        if name not in REFOLD_METRICS:
            database = options.get('pdb_db')
            if database and not Path(str(database) + '.dbtype').is_file():
                message = f'Foldseek database prefix not found: {database}'
                unavailable[name] = dict(status='unavailable', max_qtm=None, novelty=None, error=message)
                LOG.warning('%s/%s: %s', model_id, name, message)
    for row in valid_rows:
        # The cache depends only on inputs, not on which other metrics finish first.
        record = dict(row)
        base = out / 'metrics' / row['target_id'] / row['design_id']
        inputs = [row['structure_path']] + ([row['bonds_path']] if row.get('bonds_path') else [])
        for name, options in metric_options_by_name.items():
            if name in unavailable:
                _record_metric(row, name, unavailable[name], errors)
                continue
            directory = base / name
            key = fingerprint({'record': record, 'options': options, 'provenance': provenance}, inputs)
            if cache_valid(directory / 'state.json', key):
                result = json.loads((directory / 'result.json').read_text())
                _record_metric(row, name, result, errors)
            else:
                jobs = refold_jobs if name in REFOLD_METRICS else novelty_jobs
                jobs.append((row, record, name, options, directory, key))

    gpu_ids = list(dict.fromkeys(str(gpu).removeprefix('cuda:') for gpu in resources.get('gpus', [0])))
    gpu_slots = SimpleQueue()
    for gpu in gpu_ids:
        gpu_slots.put(gpu)
    if existing_requested or novelty_jobs or refold_jobs:
        foldseek_weights = sorted({int(job[3].get('threads', novelty_threads)) for job in novelty_jobs})
        LOG.info('%s evaluation: shared CPU slots=%d; Foldseek searches=%d (thread weights=%s); HighFold4 GPUs=%s',
                 model_id, cpu_workers, len(novelty_jobs), foldseek_weights,
                 ','.join(gpu_ids) if refold_jobs else 'none')

    def save_result(job, result):
        row, _, name, _, directory, key = job
        status = _record_metric(row, name, result, errors)
        result_file = directory / 'result.json'
        try:
            atomic_json(result_file, result)
            if status in CACHEABLE_METRIC_STATUSES:
                outputs = [result_file]
                refolded_path = result.get('complex_refolded_path', result.get('refolded_path'))
                if refolded_path:
                    outputs.append(Path(refolded_path))
                save_state(directory / 'state.json', key, outputs)
        except (OSError, ValueError) as exc:
            errors.append(f'{row["design_id"]}/{name} cache: {exc}')

    def submit_novelty(jobs):
        if not jobs:
            return None, {}
        job_threads = max(max(1, int(job[3].get('threads', novelty_threads))) for job in jobs)
        workers = min(len(jobs), max(1, cpu_workers // job_threads))
        executor = ThreadPoolExecutor(max_workers=workers)
        searches = {}
        for job in jobs:
            _, record, name, options, directory, _ = job
            searches[executor.submit(_run_metric, record, model_id, name, options, directory, gpu_slots)] = job
        return executor, searches

    with ExitStack() as stack:
        futures = {}
        submitted_novelty = []
        if existing_requested:
            existing_executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            # Use per-run receipts so old result.json files cannot mask a failed worker.
            receipt_dir = (out / 'existing' / f'novelty-receipts-{uuid.uuid4().hex}').resolve()
            for i, (_, record, name, options, directory, _) in enumerate(novelty_jobs):
                submitted_novelty.append(dict(record=record, options=options, metric=name,
                                              directory=str(directory.resolve()),
                                              receipt=str(receipt_dir / f'{i}.json')))
            cpu_config = {**config, 'resources': {**resources, 'cpu_workers': cpu_workers},
                          '_benchmark_novelty_jobs': submitted_novelty}
            future = existing_executor.submit(
                run_existing, out / 'manifest.jsonl', dataset, model_id, cpu_config, out / 'existing',
            )
            futures[future] = None
        else:
            novelty_executor, searches = submit_novelty(novelty_jobs)
            if novelty_executor:
                stack.enter_context(novelty_executor)
            futures.update(searches)
        if refold_jobs:
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=min(len(gpu_ids), len(refold_jobs))))
            for job in refold_jobs:
                _, record, name, options, directory, _ = job
                futures[executor.submit(_run_metric, record, model_id, name, options, directory, gpu_slots)] = job

        try:
            for future in as_completed(futures):
                job = futures[future]
                if job is not None:
                    save_result(job, future.result())
                    continue
                _merge_existing(future, valid_rows, existing_metrics, energy_requested, errors)
                missing = []
                for task, submitted in zip(novelty_jobs, submitted_novelty):
                    try:
                        result = json.loads(Path(submitted['receipt']).read_text())
                    except (OSError, ValueError):
                        missing.append(task)
                    else:
                        save_result(task, result)
                # A failed scoring subprocess must not block independent novelty.
                fallback_executor, fallback = submit_novelty(missing)
                try:
                    for search in as_completed(fallback):
                        save_result(fallback[search], search.result())
                finally:
                    for search in fallback:
                        search.cancel()
                    if fallback_executor:
                        fallback_executor.shutdown(wait=True, cancel_futures=True)
        finally:
            # After an interrupt, don't launch any jobs still waiting in a pool.
            for future in futures:
                future.cancel()

    for row in rows:
        _set_benchmark_closure(row, evaluated=('bond' in existing_metrics or topology_requested))
        if 'realized_bonds' in row:
            realized = row.get('realized_bonds')
            if isinstance(realized, str):
                try:
                    realized = json.loads(realized)
                except (TypeError, ValueError):
                    try:
                        realized = ast.literal_eval(realized)
                    except (SyntaxError, ValueError):
                        realized = None
            row['realized_bonds'] = realized if isinstance(realized, list) else []
            row['realized_topology_type'] = topology_type(row)
            row['topology_type'] = row['realized_topology_type']
        if energy_requested:
            row['Binding_Energy_Improvement_vs_Ref'] = _binding_energy_improvement(row)
    from .bondflow_cyc.site_conditions import score_site_constraints
    for row in rows:
        score_site_constraints(row)
    evaluate_reference_metrics(rows, dataset, config, out)
    return rows, errors


def aggregate(root, config):
    summaries = []
    for ds in config['run']['datasets']:
        for model in config['run']['models']:
            path = root / ds / model / 'design_metrics.jsonl'
            manifest = root / ds / model / 'manifest.jsonl'
            has_evaluation = path.is_file()
            records = read_jsonl(path) if has_evaluation else (read_jsonl(manifest) if manifest.is_file() else [])
            for record in records:
                record['topology_type'] = topology_type(record)
                if not has_evaluation or record.get('closure_standard') != 'link_csv_geometry':
                    _set_benchmark_closure(
                        record, evaluated=has_evaluation and 'Cyclization_Success' in record,
                    )
            row = {'dataset_id': ds, 'model_id': model, 'n_total': len(records),
                   'n_generated': sum(r.get('status') == 'ok' for r in records),
                   'n_generation_failed': sum(r.get('status') != 'ok' for r in records)}
            row.update(_hf4_rmsd_summary(records, config))
            imported = imports_designs(config.get('datasets', {}).get(ds, {}), model,
                                       config.get('models', {}).get(model, {}))
            row.update(generation_timing_summary(path.parent, imported=imported))
            reference_metrics_path = path.parent / 'reference_metrics.json'
            if reference_metrics_path.is_file():
                try:
                    row.update(flatten_reference_metrics(json.loads(reference_metrics_path.read_text())))
                except (OSError, ValueError, TypeError) as exc:
                    row['Reference_Metrics_status'] = 'error'
                    row['Reference_Metrics_error'] = str(exc)
            for metric in ('novelty', 'training_novelty', 'complex_novelty', 'refold', 'complex_refold', 'Binding_Energy'):
                status_key = 'Binding_Energy_Status' if metric == 'Binding_Energy' else f'{metric}_status'
                for state in ('unavailable', 'unsupported'):
                    row[f'{metric}_n_{state}'] = sum(r.get(status_key) == state for r in records)
            for field in ('novelty_novelty', 'training_novelty_novelty', 'complex_novelty_novelty', 'scRMSD', 'PLDDT',
                          'complex_scRMSD', 'complex_PLDDT',
                          'TMscore_DesignNorm', 'TMscore_RefNorm', 'TMscore_Mean', 'Binding_Energy_dG',
                          'Cyclization_Success', 'Closure_Edge_Passed', 'Closure_Edge_Total',
                          'Closure_Edge_Pass_Rate', 'Bond_F1', 'Bond_Precision', 'Bond_Recall', 'Bond_AUC',
                          'Site_Constraint_Declared_Success', 'Site_Constraint_Realized_Success'):
                scored_records = []
                for r in records:
                    try:
                        x = float(r.get(field))
                        if math.isfinite(x):
                            scored_records.append((r, x))
                    except (ValueError, TypeError):
                        pass
                values = [value for _, value in scored_records]
                if field == 'novelty_novelty':
                    peptide_values = [value for record, value in scored_records
                                      if record.get('novelty_mode') == 'peptide_only']
                    legacy_complex_values = [value for record, value in scored_records
                                             if record.get('novelty_mode') != 'peptide_only']
                    row['Peptide_Novelty'] = (sum(peptide_values) / len(peptide_values)
                                              if peptide_values else None)
                    row['Peptide_Novelty_n_valid'] = len(peptide_values)
                    compatibility_values = peptide_values or values
                    row['Novelty'] = (sum(compatibility_values) / len(compatibility_values)
                                      if compatibility_values else None)
                    row['Novelty_n_valid'] = len(compatibility_values)
                    if not any('complex_novelty_status' in record for record in records):
                        row['Complex_Peptide_Novelty'] = (
                            sum(legacy_complex_values) / len(legacy_complex_values)
                            if legacy_complex_values else None
                        )
                        row['Complex_Peptide_Novelty_n_valid'] = len(legacy_complex_values)
                    continue
                labels = {
                    'training_novelty_novelty': ('Training_Novelty',),
                    'complex_novelty_novelty': ('Complex_Peptide_Novelty',),
                }.get(field, (field,))
                for label in labels:
                    if values or label not in row:
                        row[label] = sum(values)/len(values) if values else None
                        row[label + '_n_valid'] = len(values)
            # Recompute from paired scores so saved evaluations can be re-aggregated.
            improvements = []
            if has_evaluation:
                for record in records:
                    improvement = _binding_energy_improvement(record)
                    if improvement is not None:
                        improvements.append(improvement)
            n_paired = len(improvements)
            row['Binding_Energy_Improvement_vs_Ref_n_valid'] = n_paired
            row['Binding_Energy_Improvement_vs_Ref'] = sum(improvements) / n_paired if n_paired else None
            row['Binding_Energy_Better_Than_Ref_Rate'] = (
                sum(improvement > 0 for improvement in improvements) / n_paired if n_paired else None
            )
            edge_passed = sum(float(record['Closure_Edge_Passed']) for record in records
                              if _is_finite_number(record.get('Closure_Edge_Passed')))
            edge_total = sum(float(record['Closure_Edge_Total']) for record in records
                             if _is_finite_number(record.get('Closure_Edge_Total')))
            row['Closure_Edge_Passed'] = edge_passed if edge_total else None
            row['Closure_Edge_Total'] = edge_total if edge_total else None
            row['Closure_Edge_Pass_Rate'] = edge_passed / edge_total if edge_total else None
            # Keep the original target-level diversity/composition summaries available
            # alongside new design-level means. These are equal-weight target means.
            old = root / ds / model / 'existing/benchmark_level_summary.csv'
            if old.is_file():
                with old.open() as handle:
                    old_rows = list(csv.DictReader(handle))
                for old_row in old_rows:
                    # Before Dec 2026 this metric was mean(TM)-1. Prefer the
                    # corrected column and migrate legacy inputs in memory.
                    legacy = old_row.pop('Ligand_Diversity_MeanPairTM_minus1', None)
                    if legacy is not None and 'Ligand_Diversity_MeanPairTM' not in old_row:
                        try:
                            old_row['Ligand_Diversity_MeanPairTM'] = -float(legacy)
                        except (ValueError, TypeError):
                            old_row['Ligand_Diversity_MeanPairTM'] = None
                if old_rows:
                    for field in old_rows[0]:
                        if not any(token in field for token in ('Diversity', 'JSD', 'KL_', 'Cosine', 'L1', 'L2')):
                            continue
                        values = []
                        for old_row in old_rows:
                            try:
                                value = float(old_row[field])
                                if math.isfinite(value):
                                    values.append(value)
                            except (ValueError, TypeError):
                                pass
                        row[field + '_target_mean'] = sum(values)/len(values) if values else None
            for name in ('novelty_status', 'training_novelty_status', 'complex_novelty_status', 'refold_status',
                         'complex_refold_status', 'existing_status', 'closure_status',
                         'model_closure_status', 'topology_status', 'realized_topology_status',
                         'planned_topology', 'declared_topology_type', 'realized_topology_type',
                         'topology_type'):
                statuses = sorted({str(r[name]) for r in records if r.get(name)})
                for status in statuses:
                    label = name.removesuffix('_status')
                    row[label + '_n_' + status] = sum(r.get(name) == status for r in records)
            summaries.append(row)
            _write_csv(root / ds / model / 'summary.csv', [row])
    _write_csv(root / 'run_summary.csv', summaries)
    return summaries


def _refresh_legacy_boltzgen(out, dataset_id, dataset, model, records):
    """Correct a pre-fix manifest before any metric reads the old peptide chain."""
    if not (out / 'boltzgen_runs').is_dir() or not any((out / 'specs').glob('*.command.json')):
        return records
    if any(row.get('ranked_chain_source') for row in records):
        return records
    from .boltzgen import recover_ranked_outputs

    recovery = out / 'ranked_recovery'
    generated = recovery / 'generated.jsonl'
    write_jsonl(generated, recover_ranked_outputs(out, recovery, dataset.get('targets')))
    source_dataset = {**dataset, 'design_roots': {'boltzgen': {'manifest': str(generated)}}}
    corrected = import_designs(dataset_id, 'boltzgen', source_dataset, model, out)
    _archive_results(out, ['manifest.jsonl', 'generate.state.json'])
    manifest = out / 'manifest.jsonl'
    write_jsonl(manifest, corrected)
    if (out / TIMING_FILE).is_file():
        bind_generation_timing(out, manifest, corrected)
    LOG.info('Recovered %d historical BoltzGen records before evaluation', len(corrected))
    return corrected


def run(config, dry_run=False):
    root = Path(config['run']['output_root'])
    stages = config['run']['stages']
    if dry_run:
        for ds in config['run']['datasets']:
            for model in config['run']['models']:
                print(json.dumps({'dataset': ds, 'model': model, 'stages': stages,
                    'generation': run_model(model, config['datasets'][ds], config['models'][model], root / ds / model,
                                            config['resources']['gpus'], dry_run=True)}, ensure_ascii=False))
        return 0
    root.mkdir(parents=True, exist_ok=True)
    (root / 'resolved_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    provenance = _provenance(config)
    atomic_json(root / 'provenance.json', provenance)
    statuses, any_failed = [], False
    for ds in config['run']['datasets']:
        dataset = config['datasets'][ds]
        for model_id in config['run']['models']:
            out = root / ds / model_id
            out.mkdir(parents=True, exist_ok=True)
            manifest = out / 'manifest.jsonl'
            status = {'dataset_id': ds, 'model_id': model_id, 'status': 'ok', 'errors': [],
                      'generation_execution': 'not_requested'}
            model = config['models'][model_id]
            imported = imports_designs(dataset, model_id, model)
            try:
                if not {'generate', 'evaluate'}.intersection(stages):
                    statuses.append(status)
                    continue
                if not Path(dataset['benchmark_dir']).is_dir():
                    raise FileNotFoundError(dataset['benchmark_dir'])
                if 'generate' in stages:
                    previous = read_jsonl(manifest) if manifest.is_file() else []
                    key = fingerprint({'model': model, 'dataset': dataset, 'provenance': provenance}, _inputs(dataset, previous, model))
                    state = out / 'generate.state.json'
                    if not cache_valid(state, key):
                        _archive_results(out, ['manifest.jsonl', 'design_metrics.jsonl', 'design_metrics.csv',
                                               'summary.csv', 'reference_metrics.json', 'generate.state.json', 'evaluate.state.json', 'existing',
                                               TIMING_FILE, 'generation_task_timing.jsonl'])
                        if not imported:
                            _archive_results(out, ['designs', 'configs', 'generated.jsonl'])
                        status['generation_execution'] = 'imported' if imported else 'executed'
                        with measure_generation(out, model_id, config['resources']['gpus'], imported=imported):
                            returned = run_model(model_id, dataset, model, out, config['resources']['gpus'],
                                                 normalize=False)
                        if returned is None and model_id == 'bondflow' and not imported:
                            # Keep per-task seeds, timings, intended sites and
                            # failed attempts from the legacy sampling pool.
                            returned = normalize_legacy(model_id, dataset, model, out)
                        if returned is not None:
                            write_jsonl(out / 'generated.jsonl', returned)
                            source_dataset = deepcopy(dataset)
                            source_dataset.setdefault('design_roots', {})[model_id] = {'manifest': str(out / 'generated.jsonl')}
                        else:
                            source_dataset = dataset
                        records = import_designs(ds, model_id, source_dataset, model, out)
                        write_jsonl(manifest, records)
                        bind_generation_timing(out, manifest, records)
                        if not records:
                            raise RuntimeError('Generation produced no records')
                        if any(r['status'] != 'ok' for r in records):
                            status['errors'].append('Generation incomplete: ' + '; '.join(r.get('error', '') for r in records if r['status'] != 'ok'))
                        else:
                            key = fingerprint({'model': model, 'dataset': dataset, 'provenance': provenance}, _inputs(dataset, records, model))
                            save_state(state, key, [manifest, out / TIMING_FILE] + [Path(r['structure_path']) for r in records])
                    else:
                        status['generation_execution'] = 'imported' if imported else 'cached'
                if 'evaluate' in stages:
                    # Always normalize external imports again so changed structures/sidecars invalidate metrics.
                    if model_id in dataset.get('design_roots', {}) or not manifest.is_file():
                        records = import_designs(ds, model_id, dataset, model, out)
                        write_jsonl(manifest, records)
                    elif model_id == 'diffpepbuilder' and (out / 'designs/_design_summary.csv').is_file():
                        # Reapply the runner's closure metadata when evaluating a
                        # manifest produced before topology was normalized.
                        records = normalize_legacy(model_id, dataset, model, out)
                        write_jsonl(manifest, records)
                    else:
                        records = read_jsonl(manifest)
                        if model_id == 'boltzgen':
                            records = _refresh_legacy_boltzgen(out, ds, dataset, model, records)
                    if not records:
                        raise RuntimeError('No designs found for evaluation')
                    reference_options = metric_options(config, 'peptide_reference')
                    reference_inputs = []
                    if isinstance(reference_options, dict) and reference_options.get('manifest'):
                        reference_inputs.append(reference_options['manifest'])
                    key = fingerprint({'metrics': config['metrics'], 'evaluation': config.get('evaluation', {}),
                                       'dataset': dataset, 'provenance': provenance},
                                      [manifest] + reference_inputs + _inputs(dataset, records))
                    state = out / 'evaluate.state.json'
                    if not cache_valid(state, key):
                        _archive_results(out, ['design_metrics.jsonl', 'design_metrics.csv', 'summary.csv',
                                               'reference_metrics.json', 'evaluate.state.json'])
                        _archive_results(out, ['existing'])
                        rows, errors = evaluate(records, dataset, model_id, config, out, provenance)
                        write_jsonl(out / 'design_metrics.jsonl', rows)
                        _write_csv(out / 'design_metrics.csv', rows)
                        if any(r['status'] != 'ok' for r in records):
                            errors.append('Manifest contains failed designs')
                        if errors:
                            status['errors'].extend(errors)
                        else:
                            artifacts = [out / 'design_metrics.jsonl', out / 'design_metrics.csv']
                            if (out / 'reference_metrics.json').is_file():
                                artifacts.append(out / 'reference_metrics.json')
                            artifacts += [Path(r['refolded_path']) for r in rows if r.get('refolded_path')]
                            artifacts += list((out / 'metrics').rglob('result.json'))
                            if (out / 'existing/design_level_metrics.csv').is_file():
                                artifacts.append(out / 'existing/design_level_metrics.csv')
                            save_state(state, key, artifacts)
            except Exception as exc:
                LOG.exception('%s/%s failed', ds, model_id)
                status['errors'].append(str(exc))
                _archive_results(out, ['design_metrics.jsonl', 'design_metrics.csv',
                                       'summary.csv', 'reference_metrics.json', 'existing', 'evaluate.state.json'])
            if status['errors']:
                status['status'] = 'failed'
                any_failed = True
            statuses.append(status)
    atomic_json(root / 'run_status.json', statuses)
    if 'aggregate' in stages:
        aggregate(root, config)
    return int(any_failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=STAGES, action='append', help='Repeat to select stages; default from YAML')
    parser.add_argument('--output-root')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    config = load_config(args.config)
    if args.stage:
        config['run']['stages'] = args.stage
    if args.output_root:
        p = Path(args.output_root).expanduser()
        config['run']['output_root'] = str((Path(config['_repo_root']) / p).resolve())
    return run(config, args.dry_run)


if __name__ == '__main__':
    sys.exit(main())
