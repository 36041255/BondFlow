"""Reproducible residue-site conditioning without fixing chemical bond types."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import re

import yaml


def sample_site_pair(length, min_separation, seed):
    """Uniformly choose one unordered, well-separated pair of 1-based sites."""
    if type(length) is not int or type(min_separation) is not int or min_separation < 2:
        raise ValueError('Peptide length and minimum sequence separation must be integers; separation >= 2')
    pairs = [(i, j) for i in range(1, length + 1)
             for j in range(i + min_separation, length + 1)]
    if not pairs:
        raise ValueError(f'No site pair satisfies separation >= {min_separation} for length {length}')
    return random.Random(seed).choice(pairs)


def site_config_path(output_dir, target_id, design_index):
    return Path(output_dir) / 'configs' / 'tasks' / target_id / f'design_{design_index:03d}.yaml'


def materialize_site_conditions(config_path, design_index, sampling_seed):
    """Write each task's effective YAML and untyped site plan; preserve its source."""
    source = Path(config_path)
    cfg = yaml.safe_load(source.read_text())
    policy = cfg.get('design_config', {}).get('random_bond_sites')
    if policy is None:
        return source
    if not isinstance(policy, dict) or policy.get('count', 1) != 1:
        raise ValueError('random_bond_sites currently requires count: 1')
    if (cfg.get('guidance') or {}).get('list'):
        raise ValueError('Random-site control requires guidance to be disabled')
    contigs = cfg['design_config'].get('contigs', [])
    segment = contigs[0][0] if contigs and len(contigs[0]) == 1 else ''
    match = re.fullmatch(r'New_(\d+)-(\d+)', str(segment))
    if not match or match[1] != match[2]:
        raise ValueError('Random-site conditioning requires one fixed-length New_L-L peptide as chain A')
    length = int(match[1])
    separation = policy.get('min_sequence_separation', 4)
    seed = policy.get('seed', 20261205)
    if type(seed) is not int:
        raise ValueError('random_bond_sites.seed must be an integer')
    digest = hashlib.sha256(f'{seed}:{source.stem}:design:{design_index}'.encode()).digest()
    pair_seed = int.from_bytes(digest[:8], 'big')
    i, j = sample_site_pair(length, separation, pair_seed)

    cfg = deepcopy(cfg)
    design = cfg['design_config']
    design.pop('random_bond_sites')
    # A|A freezes all original (zero) peptide crosslinks. The positive pair then
    # overrides exactly one connection. Target supplies identity entries for
    # unlinked nodes and keeps the receptor's existing bond conditions intact.
    design['bond_condition'] = list(design.get('bond_condition') or []) + [
        'A|A', f'A/{i}-A/{i}|A/{j}-A/{j}:1:FIX',
    ]
    effective = source.parent / 'tasks' / source.stem / f'design_{design_index:03d}.yaml'
    effective.parent.mkdir(parents=True, exist_ok=True)
    effective.write_text(yaml.safe_dump(cfg, sort_keys=False))
    plan = {'version': 'uniform_unordered_body_pair_v1', 'target_id': source.stem,
            'design_index': design_index, 'sampling_seed': sampling_seed,
            'seed': seed, 'pair_seed': pair_seed, 'sequence_length': length,
            'min_sequence_separation': separation, 'peptide_chain': 'A',
            'index_base': 1, 'pairs': [[i, j]], 'conditioning': 'fixed_connectivity',
            'chemistry': 'model_generated', 'effective_config': str(effective.resolve())}
    effective.with_suffix('.sites.json').write_text(json.dumps(plan, indent=2) + '\n')
    return effective


def attach_site_plan(record, output_dir, design_index):
    """Keep intended sites separate from observed or validated chemical bonds."""
    config = site_config_path(output_dir, record['target_id'], design_index)
    path = config.with_suffix('.sites.json')
    if path.is_file():
        plan = json.loads(path.read_text())
        record['planned_site_pairs'] = plan['pairs']
        record['site_constraint_plan'] = str(path.resolve())
        record['site_constraint_config'] = str(config.resolve())
        record['site_constraint_min_separation'] = plan['min_sequence_separation']
    return record


def score_site_constraints(record):
    """Require the intended pair itself, rather than any successful cyclic bond."""
    pairs = record.get('planned_site_pairs')
    if not pairs:
        return record
    planned = {tuple(sorted(pair)) for pair in pairs}
    for label, key, status_key in (
        ('Declared', 'bonds', 'topology_status'),
        ('Realized', 'realized_bonds', 'realized_topology_status'),
    ):
        value = None
        if record.get('status') != 'ok':
            value = 0
        elif record.get(status_key) in {'known', 'known_empty'}:
            observed = {tuple(sorted((bond['res1'], bond['res2'])))
                        for bond in record.get(key, [])}
            value = int(planned <= observed)
        record[f'Site_Constraint_{label}_Success'] = value
    return record
