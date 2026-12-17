"""Shared topology allocation and deterministic peptide bond-site sampling."""
from hashlib import sha256
from itertools import combinations, permutations
import random

CONTROLLABLE_TOPOLOGIES = {
    'cp_composer': {'head_tail', 'disulfide'},
    'boltzgen': {'head_tail', 'disulfide', 'isopeptide', 'linear'},
}


def validate_model_topology_plan(model_id, config):
    if 'topology_plan' not in config:
        return
    if model_id not in CONTROLLABLE_TOPOLOGIES:
        raise ValueError(f'{model_id} adapter cannot force topology_plan quotas; its native topology selection is preserved')
    if model_id == 'boltzgen' and config.get('budget', config.get('num_designs', 8)) != config.get('num_designs', 8):
        raise ValueError('BoltzGen topology_plan requires budget == num_designs to preserve attempt quotas')
    resolve_topology_plan(config, CONTROLLABLE_TOPOLOGIES[model_id])


def resolve_topology_plan(config, supported_topologies, count_key='num_designs', default_topology=None):
    """Return validated per-topology quotas whose sum equals the requested count."""
    supported = set(supported_topologies)
    total = config.get(count_key, 8)
    if type(total) is not int or total < 1:
        raise ValueError(f'{count_key} must be a positive integer')
    requested = config.get('topology_plan')
    if requested is None:
        topology = config.get('topology', default_topology)
        if topology not in supported:
            raise ValueError(f'Unsupported topology {topology!r}; supported: {sorted(supported)}')
        return [{'topology': topology, 'num_designs': total}]
    if not isinstance(requested, list) or not requested:
        raise ValueError('topology_plan must be a nonempty list')
    plan, seen = [], set()
    for item in requested:
        if not isinstance(item, dict):
            raise ValueError('Each topology_plan entry must be a mapping')
        topology, count = item.get('topology'), item.get('num_designs')
        if topology not in supported:
            raise ValueError(f'Unsupported topology {topology!r}; supported: {sorted(supported)}')
        if topology in seen:
            raise ValueError(f'Duplicate topology_plan entry: {topology}')
        if type(count) is not int or count < 1:
            raise ValueError(f'{topology} num_designs must be a positive integer')
        resolved = {'topology': topology, 'num_designs': count}
        unknown = set(item) - {'topology', 'num_designs', 'bonds', 'residue_constraints'}
        if unknown:
            raise ValueError(f'Unknown topology_plan options: {sorted(unknown)}')
        for optional in ('bonds', 'residue_constraints'):
            if optional in item:
                resolved[optional] = item[optional]
        plan.append(resolved)
        seen.add(topology)
    planned = sum(item['num_designs'] for item in plan)
    if planned != total:
        raise ValueError(f'topology_plan counts sum to {planned}, expected {total} from {count_key}')
    return plan


def topology_seed(seed, target_id, topology, design_index):
    """Derive a stable 32-bit seed for one target/topology/design tuple."""
    value = f'{int(seed)}\0{target_id}\0{topology}\0{int(design_index)}'.encode()
    return int.from_bytes(sha256(value).digest()[:4], 'big')


def sample_topology_spec(topology, length, seed, min_sequence_separation=3):
    """Sample one covalent topology and any amino-acid constraints it needs."""
    if type(length) is not int or length < 1:
        raise ValueError('Peptide length must be a positive integer')
    rng = random.Random(int(seed))
    if topology == 'linear':
        return {'topology': topology, 'bonds': [], 'residue_constraints': []}
    if topology == 'head_tail':
        if length < 2:
            raise ValueError('Head-to-tail topology requires at least two residues')
        return {'topology': topology,
                'bonds': [{'res1': 1, 'atom1': 'N', 'res2': length, 'atom2': 'C', 'type': topology}],
                'residue_constraints': []}
    if topology == 'disulfide':
        pairs = [(a, b) for a, b in combinations(range(1, length + 1), 2)
                 if b - a >= min_sequence_separation]
        if not pairs:
            raise ValueError(f'No disulfide sites satisfy minimum separation {min_sequence_separation} for length {length}')
        first, second = rng.choice(pairs)
        bond = {'res1': first, 'atom1': 'SG', 'res2': second, 'atom2': 'SG', 'type': topology}
        constraints = [{'position': first, 'allowed': 'C'}, {'position': second, 'allowed': 'C'}]
        return {'topology': topology, 'bonds': [bond], 'residue_constraints': constraints}
    if topology == 'isopeptide':
        pairs = [(lys, acceptor) for lys, acceptor in permutations(range(1, length + 1), 2)
                 if abs(lys - acceptor) >= min_sequence_separation]
        if not pairs:
            raise ValueError(f'No isopeptide sites satisfy minimum separation {min_sequence_separation} for length {length}')
        lys, acceptor = rng.choice(pairs)
        acceptor_aa = rng.choice(('D', 'N'))
        bond = {'res1': lys, 'atom1': 'NZ', 'res2': acceptor, 'atom2': 'CG', 'type': topology}
        constraints = [{'position': lys, 'allowed': 'K'}, {'position': acceptor, 'allowed': acceptor_aa}]
        return {'topology': topology, 'bonds': [bond], 'residue_constraints': constraints}
    raise ValueError(f'Unsupported topology {topology!r}')
