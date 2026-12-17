"""Dispatch existing model runners and official cyclic model adapters."""
from copy import deepcopy
import math
import os
from pathlib import Path
import csv
import json
import re
import subprocess

from .benchmark_structures import import_designs, STRUCT_EXTS, read_peptide, load_structure
from .benchmark_state import atomic_json
from .benchmark_topologies import validate_model_topology_plan

HERE = Path(__file__).resolve().parent
RUNNERS = {
    'bondflow': HERE / 'bondflow_cyc/run_cycpep_benchmark.sh',
    'afcycdesign': HERE / 'afcycdesign/run_colabdesign_cycpep_benchmark.sh',
    'rfdiffusion_mpnn': HERE / 'rfdiffusion_mpnn/run_rfdiffusion_mpnn_benchmark.sh',
    'diffpepbuilder': HERE / 'diffpepbuilder/run_diffpepbuilder_benchmark.sh',
}


def diffpepbuilder_assets(config):
    root = Path(config.get('diffpepbuilder_root', Path(os.environ.get('BONDFLOW_SHARED_ROOT', '/home/public/BondFlow')) / 'DiffPepBuilder'))
    return {name: root / path for name, path in {
        'preprocess': 'experiments/process_receptor.py',
        'inference': 'experiments/run_inference.py',
        'postprocess': 'experiments/run_postprocess.py',
        'weights': 'experiments/checkpoints/diffpepbuilder_v1.pth',
        'esm_weights': 'experiments/checkpoints/esm2_t33_650M_UR50D.pt',
    }.items()}


def build_command(model_id, dataset, config, output_dir, gpus):
    out = Path(output_dir)
    cmd = ['bash', str(RUNNERS[model_id]), '--input-dir', dataset['benchmark_dir'],
           '--gpus', ','.join(('cuda:' if model_id == 'bondflow' else '') + str(g).removeprefix('cuda:') for g in gpus),
           '--num-designs', str(config.get('num_designs', 8))]
    if model_id == 'bondflow':
        cmd += ['--output-design-root', str(out / 'designs'), '--output-cfg-dir', str(out / 'configs')]
    else:
        cmd += ['--out-root', str(out / 'designs')]
    cmd += ['--case-metadata', str(out / 'case_metadata.json')]
    options = {
        'bondflow': ['env', 'template_cfg', 'guidance_file', 'guidance_mode', 'num_cycle', 'inference_step', 'sidechain_refine_steps', 'length_range', 'conda_exe'],
        'afcycdesign': ['env', 'af_params_dir', 'colabdesign_root', 'conda_exe'],
        'rfdiffusion_mpnn': ['rfdiff_repo', 'ligandmpnn_repo', 'rfdiff_env', 'mpnn_env', 'seed', 'diffuser_t', 'rf_ckpt_override'],
        'diffpepbuilder': ['env', 'diffpepbuilder_root', 'max_ss_bond', 'entropy_threshold'],
    }
    for name in options[model_id]:
        if config.get(name) is not None:
            cmd += ['--' + name.replace('_', '-'), str(config[name])]
    if model_id == 'diffpepbuilder':
        cmd += ['--samples-per-design', str(config.get('samples_per_design', 8))]
    if model_id == 'bondflow' and config.get('random_bond_sites') is not None:
        cmd += ['--random-bond-sites', json.dumps(config['random_bond_sites'])]
    extra = config.get('args', [])
    if not isinstance(extra, list) or not all(isinstance(x, str) for x in extra):
        raise ValueError('models.*.args must be a list of command arguments')
    return cmd + extra


def normalize_legacy(model_id, dataset, config, output_dir):
    """Preserve failed attempts and verify requested per-target output counts."""
    out = Path(output_dir)
    # These legacy writers have fixed output chain conventions, independent of
    # the author chain IDs in the input reference complex.
    normalized_config = dict(config)
    # These legacy writers export the newly designed binder as chain A.  The
    # input complex's peptide chain is only conditioning metadata and is not
    # preserved in the generated complex.
    defaults = {'bondflow': 'A', 'rfdiffusion_mpnn': 'A', 'diffpepbuilder': 'A'}
    if model_id in defaults:
        normalized_config.setdefault('peptide_chain', defaults[model_id])
    records = import_designs('_pending', model_id, dataset, normalized_config, out)
    summary = out / 'designs/_design_summary.csv'
    if summary.is_file():
        with summary.open() as handle:
            attempts = list(csv.DictReader(handle))
        for attempt in attempts:
            target = attempt['pdb_id']
            if dataset.get('targets') and target not in dataset['targets']:
                continue
            path = str(Path(attempt['output_pdb']).resolve()) if attempt.get('output_pdb') else ''
            if attempt.get('status') == 'ok' and any(r.get('structure_path') == path for r in records):
                match = next(r for r in records if r.get('structure_path') == path)
                try:
                    runtime = float(attempt.get('runtime_sec'))
                    if math.isfinite(runtime) and runtime >= 0:
                        match['generation_task_seconds'] = runtime
                except (TypeError, ValueError):
                    pass
                sequence = attempt.get('binder_seq')
                if sequence:
                    chains = []
                    for chain in load_structure(path)[0]:
                        try:
                            if read_peptide(path, chain.id)['sequence'] == sequence:
                                chains.append(chain.id)
                        except ValueError:
                            pass
                    if len(chains) == 1:
                        match.update(read_peptide(path, chains[0]))
                    else:
                        match.update(status='failed', error='Generated binder sequence does not identify one peptide chain')
                if model_id == 'diffpepbuilder':
                    built = str(attempt.get('ss_bond_built', '')).strip().lower()
                    match['ss_bond_built'] = built == 'true' if built in {'true', 'false'} else None
                    has_disulfide = any(bond.get('type') == 'disulfide' for bond in match.get('bonds', []))
                    if built == 'false' and not match.get('bonds'):
                        match.update(topology_status='known', topology_source='diffpepbuilder_linear')
                    elif built == 'true' and has_disulfide:
                        match.update(topology_status='known', topology_source='diffpepbuilder_ss_bond')
                continue
            if attempt.get('status') != 'ok' or not Path(path).is_file():
                records.append({'target_id': target,
                                'design_id': f"failed_{attempt.get('design_index', len(records))}_seed{attempt.get('seed','unknown')}",
                                'structure_path': '', 'status': 'failed', 'error': attempt.get('error') or 'No exported design structure',
                                'seed': attempt.get('seed'), 'topology_status': 'unknown', 'bonds': [],
                                'generation_task_seconds': attempt.get('runtime_sec')})
    targets = [p.stem for p in Path(dataset['benchmark_dir']).iterdir() if p.suffix.lower() in STRUCT_EXTS]
    if dataset.get('targets'):
        targets = dataset['targets']
    expected = int(config.get('num_designs', 8))
    if model_id == 'bondflow':
        from .bondflow_cyc.site_conditions import attach_site_plan
        expected *= int(config.get('num_cycle', 8))
        timing_path = out / 'generation_task_timing.jsonl'
        if timing_path.is_file():
            timing_rows = {}
            for line in timing_path.read_text().splitlines():
                try:
                    item = json.loads(line)
                    timing_rows[(item['target_id'], int(item['design_index']))] = item
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    continue
            observed = {}
            for record in records:
                match = re.search(r'(?:final_refined_structure|design)_(\d+)$',
                                  Path(record.get('structure_path', '')).stem)
                if match:
                    index = int(match.group(1))
                    attach_site_plan(record, out, index)
                    observed[(record['target_id'], index)] = record
                    task = timing_rows.get((record['target_id'], index))
                    if task and task.get('generation_task_seconds') is not None:
                        record['generation_task_seconds'] = task['generation_task_seconds']
                    if task and task.get('seed') is not None:
                        record['seed'] = task['seed']
            for target in targets:
                for index in range(expected):
                    if (target, index) in observed:
                        continue
                    task = timing_rows.get((target, index), {})
                    error = task.get('error') or 'No structure was exported for this design task'
                    failed = {'target_id': target,
                                    'design_id': f"design_{index:03d}_seed{task.get('seed', 'unknown')}",
                                    'structure_path': '', 'status': 'failed', 'error': error,
                                    'seed': task.get('seed'), 'bonds': [], 'topology_status': 'unknown',
                                    'generation_task_seconds': task.get('generation_task_seconds')}
                    attach_site_plan(failed, out, index)
                    records.append(failed)
            return records
    for target in targets:
        observed = sum(r['target_id'] == target for r in records)
        if observed > expected:
            raise ValueError(f'{model_id}/{target}: found {observed} designs; expected {expected}; choose a precise design_subdir')
        for i in range(observed, expected):
            records.append({'target_id': target, 'design_id': f'missing_{i:03d}', 'structure_path': '',
                            'status': 'failed', 'error': f'Expected {expected} designs but only {observed} attempts were exported',
                            'seed': None, 'bonds': [], 'topology_status': 'unknown'})
    return records


def selected_dataset(dataset, output_dir):
    """Legacy runners see a filtered directory; never modify the source dataset."""
    if not dataset.get('targets'):
        return dataset
    ds = deepcopy(dataset)
    root = Path(output_dir) / 'selected_inputs'
    root.mkdir(parents=True, exist_ok=True)
    for old in root.iterdir():
        if old.is_symlink():
            old.unlink()
    for target in dataset['targets']:
        hits = [p for p in Path(dataset['benchmark_dir']).glob(target + '.*') if p.suffix.lower() in STRUCT_EXTS]
        if len(hits) != 1:
            raise ValueError(f'Expected one benchmark structure for target {target}')
        (root / hits[0].name).symlink_to(hits[0].resolve())
    ds['benchmark_dir'] = str(root.resolve())
    return ds


def run_model(model_id, dataset, config, output_dir, gpus=('0',), dry_run=False, normalize=True):
    out = Path(output_dir)
    validate_model_topology_plan(model_id, config)
    if config.get('mode') == 'import' or model_id in dataset.get('design_roots', {}):
        return None  # parent imports using the same normalization path
    if dry_run:
        return build_command(model_id, dataset, config, out, gpus) if model_id in RUNNERS else {
            'adapter': model_id, 'config': config, 'dataset': dataset['benchmark_dir']}
    out.mkdir(parents=True, exist_ok=True)
    dataset = selected_dataset(dataset, out)
    if model_id == 'apcyc':
        from .apcyc.adapter import run
        return run(config, dataset, out, gpus=gpus)
    if model_id == 'cp_composer':
        from .cp_composer import run
        return run(config, dataset, out, gpus=gpus)
    if model_id == 'boltzgen':
        from .boltzgen import run
        return run(config, dataset, out, gpus=gpus)
    if model_id == 'diffpepbuilder':
        missing = [str(path) for path in diffpepbuilder_assets(config).values()
                   if not path.is_file() or not path.stat().st_size]
        if missing:
            raise FileNotFoundError('Missing DiffPepBuilder source or weights: ' + ', '.join(missing))
    cmd = build_command(model_id, dataset, config, out, gpus)
    defaults = {k: dataset[k] for k in ('peptide_chain', 'receptor_chains') if k in dataset}
    metadata = {p.stem: {**defaults, **dataset.get('cases', {}).get(p.stem, {})}
                for p in Path(dataset['benchmark_dir']).iterdir() if p.suffix.lower() in STRUCT_EXTS}
    atomic_json(out / 'case_metadata.json', metadata)
    run_env = os.environ.copy()
    if config.get('conda_envs_root'):
        run_env['CONDA_ENVS_PATH'] = str(Path(config['conda_envs_root']).expanduser())
    with (out / 'generation.log').open('w') as log:
        try:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=run_env)
        except subprocess.CalledProcessError as exc:
            from .bondflow_cyc.sample_pool import PARTIAL_FAILURE
            if model_id != 'bondflow' or exc.returncode != PARTIAL_FAILURE:
                raise
            # Still normalize successful batches; missing designs become failed rows.
    return normalize_legacy(model_id, dataset, config, out) if normalize else None
