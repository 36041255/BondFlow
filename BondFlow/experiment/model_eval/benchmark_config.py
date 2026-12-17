"""Configuration for the integrated benchmark; no model imports at CLI startup."""
from copy import deepcopy
import os
from pathlib import Path
import re
import yaml

from .benchmark_topologies import validate_model_topology_plan

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS = {'bondflow', 'apcyc', 'cp_composer', 'afcycdesign', 'rfdiffusion_mpnn', 'diffpepbuilder', 'boltzgen'}
STAGES = ['generate', 'evaluate', 'aggregate']
PATH_KEYS = {'output_root', 'benchmark_dir', 'manifest', 'root', 'bundle', 'checkpoint',
             'model_dir', 'template_cfg', 'guidance_file', 'pdb_db', 'training_db', 'design_dir',
             'af_params_dir', 'colabdesign_root', 'rfdiff_repo', 'ligandmpnn_repo', 'ckpt', 'link_csv'}
PATH_KEYS |= {'diffpepbuilder_root', 'cpsea_root', 'relax_python', 'cpsea_relax_dir', 'relax_dir', 'source_manifest'}
PATH_KEYS |= {'config', 'rf_ckpt_override', 'clone_env', 'base_source', 'ccd_source'}
PATH_KEYS |= {'cache_dir', 'conda_binary', 'shared_root', 'conda_root', 'conda_envs_root'}
PATH_KEYS.add('ranked_run_root')
PATH_KEYS |= {'foldseek_structure_dir', 'structures_root'}

_ENV_PATTERN = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}')


def _expand_environment(value):
    def replace(match):
        name, fallback = match.groups()
        current = os.environ.get(name)
        return current if current not in (None, '') else (fallback or '')

    return os.path.expandvars(_ENV_PATTERN.sub(replace, value))


def metric_options(config, name):
    value = config.get('metrics', {}).get(name, False)
    return {} if value is True else value


def _resolve(value, root, key=''):
    if isinstance(value, dict):
        return {k: _resolve(v, root, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, root, key) for v in value]
    if isinstance(value, str) and (key in PATH_KEYS or (key in {'python', 'binary', 'usalign_path'} and '/' in value)):
        p = Path(_expand_environment(value)).expanduser()
        return str((root / p).resolve() if not p.is_absolute() else p.resolve())
    return value


def load_config(path, repo_root=REPO_ROOT):
    path, root = Path(path).resolve(), Path(repo_root).resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or data.get('schema_version') != 1:
        raise ValueError('schema_version must be 1')
    data = deepcopy(data)
    run = data.setdefault('run', {})
    for key in ('datasets', 'models'):
        selected = run.get(key, [])
        if not isinstance(selected, list) or not selected or len(set(selected)) != len(selected):
            raise ValueError(f'run.{key} must be a nonempty list without duplicates')
        for name in selected:
            if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name):
                raise ValueError(f'Invalid {key} identifier: {name!r}')
            if key == 'models' and name not in MODELS:
                raise ValueError(f'Unknown model {name}; choices: {sorted(MODELS)}')
            if name not in data.get(key, {}):
                raise ValueError(f'Missing {key} configuration for {name}')
            if key == 'models':
                validate_model_topology_plan(name, data[key][name])
    run.setdefault('output_root', 'outputs/cyclic_benchmark')
    run.setdefault('stages', STAGES.copy())
    if not isinstance(run['stages'], list) or not run['stages'] or set(run['stages']) - set(STAGES):
        raise ValueError(f'Invalid stages; choose from {STAGES}')
    for name in run['datasets']:
        ds = data['datasets'][name]
        if not ds.get('benchmark_dir'):
            raise ValueError(f'Dataset {name} needs benchmark_dir')
        # Model IDs in design_roots are data, not path field names.
        ds['design_roots'] = {k: {'root': v} if isinstance(v, str) else v
                              for k, v in ds.get('design_roots', {}).items()}
        if ds.get('targets') and (not isinstance(ds['targets'], list) or len(set(ds['targets'])) != len(ds['targets'])):
            raise ValueError(f'Dataset {name} targets must be a list without duplicates')
    metrics = data.setdefault('metrics', {})
    metrics.setdefault('existing', ['tm', 'bond', 'composition'])
    if set(metrics['existing']) - {'tm', 'bond', 'composition'}:
        raise ValueError('metrics.existing supports tm, bond, composition')
    for key in ('novelty', 'complex_novelty', 'self_consistency', 'complex_self_consistency',
                'energy', 'peptide_reference'):
        metrics.setdefault(key, False)
        if not isinstance(metrics[key], (bool, dict)):
            raise ValueError(f'metrics.{key} must be boolean or mapping')
    resources = data.setdefault('resources', {})
    resources.setdefault('gpus', [0])
    resources.setdefault('cpu_workers', 4)
    if not resources['gpus'] or int(resources['cpu_workers']) < 1:
        raise ValueError('resources requires gpus and positive cpu_workers')
    data = _resolve(data, root)
    conda_envs_root = data.get('conda_envs_root')
    if conda_envs_root:
        for model in data.get('models', {}).values():
            if isinstance(model, dict):
                model.setdefault('conda_envs_root', conda_envs_root)
    data['_repo_root'], data['_config_path'] = str(root), str(path)
    return data
