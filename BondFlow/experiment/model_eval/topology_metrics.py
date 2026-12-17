"""Peptide-only topology distances and reference-set metrics.

The benchmark stores covalent bonds in peptide-local, one-based residue
positions.  CS-GED intentionally uses that representation instead of a
general-purpose graph library: peptide backbones are ordered, and the small
number of crosslinks makes an exact bitmask matching routine both clearer and
deterministic.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from statistics import mean

from .benchmark_structures import classify_bond, topology_type


DEFAULT_WEIGHTS = {
    'length': 0.20,
    'geometry': 0.45,
    'bond_type': 0.25,
    'bond_role': 0.10,
}
DISTANCE_VERSION = 'cs_ged_unified_edges_v2'


def deduplicate_topology_records(records: list[dict], mode: str = 'none') -> list[dict]:
    """Deduplicate reference/design records without changing their metadata."""
    if mode in (None, '', 'none'):
        return list(records)
    if mode != 'sequence_topology':
        raise ValueError('deduplicate must be none or sequence_topology')
    result, seen = [], set()
    for record in records:
        bonds, status = _topology_bonds(record)
        key = (record.get('sequence', ''), status,
               json.dumps(bonds, sort_keys=True, separators=(',', ':')))
        if key not in seen:
            seen.add(key)
            result.append(record)
    return result


def _threshold_key(value: float) -> str:
    return f'{float(value):g}'


def _role_signature(kind: str, atom1: str, atom2: str) -> tuple[str, str]:
    atom1, atom2 = atom1.upper(), atom2.upper()
    if kind in {'disulfide', 'head_tail'}:
        return tuple(sorted((atom1, atom2)))
    if kind == 'isopeptide':
        return ('NZ', 'CG') if 'NZ' in (atom1, atom2) and 'CG' in (atom1, atom2) else (atom1, atom2)
    if kind == 'lactone':
        hydroxyl = {'OG', 'OG1', 'OG2', 'OH'}
        carbonyl = {'CG', 'CD'}
        if atom1 in hydroxyl and atom2 in carbonyl:
            return atom1, atom2
        if atom2 in hydroxyl and atom1 in carbonyl:
            return atom2, atom1
    return tuple(sorted((atom1, atom2)))


def _bond_type(bond: dict, length: int) -> str:
    value = bond.get('type')
    if isinstance(value, str) and value:
        return value.lower()
    return classify_bond(int(bond['res1']), str(bond['atom1']).upper(),
                         int(bond['res2']), str(bond['atom2']).upper(), length)


def _spacing(position_a: int, position_b: int, length: int) -> tuple[float, float, float]:
    left, right = sorted((int(position_a), int(position_b)))
    denominator = max(length - 1, 1)
    return ((left - 1) / denominator, (right - left) / denominator,
            (length - right) / denominator)


def _make_bond(bond: dict, length: int, shift: int = 0) -> dict:
    first, second = int(bond['res1']), int(bond['res2'])
    atom1, atom2 = str(bond['atom1']).upper(), str(bond['atom2']).upper()
    kind = _bond_type(bond, length)
    if kind == 'head_tail':
        # A cyclic peptide's sequence origin is arbitrary.  Represent its
        # closure as the whole-backbone seam at the current origin, while
        # retaining it as an ordinary edge for substitution and edit costs.
        first, atom1, second, atom2 = 1, 'N', length, 'C'
    elif shift:
        first = ((first - 1 - shift) % length) + 1
        second = ((second - 1 - shift) % length) + 1
    return {
        'type': kind,
        'roles': _role_signature(kind, atom1, atom2),
        'spacing': _spacing(first, second, length),
        'positions': (first, second),
        'atoms': (atom1, atom2),
    }


def _topology_bonds(record: dict) -> tuple[list, str]:
    """Return the topology that was physically realized by the closure pass.

    Evaluated benchmark rows carry ``realized_bonds`` and an explicit status.
    Older manifests and reference records do not, so they retain the declared
    ``bonds`` behavior for backwards compatibility.
    """
    if 'realized_bonds' in record:
        bonds = record.get('realized_bonds')
        status = str(record.get('realized_topology_status', 'unavailable'))
        return (bonds if isinstance(bonds, list) else []), status
    bonds = record.get('bonds')
    status = 'known' if record.get('topology_status') == 'known' else 'unknown'
    return (bonds if isinstance(bonds, list) else []), status


def topology_descriptor(record: dict) -> dict | None:
    """Return a validated, peptide-local descriptor for the realized topology."""
    if record.get('status', 'ok') != 'ok':
        return None
    sequence = record.get('sequence', '')
    if not isinstance(sequence, str) or not sequence:
        return None
    bonds, topology_status = _topology_bonds(record)
    if topology_status not in {'known', 'known_empty'}:
        return None
    length = len(sequence)
    try:
        normalized = [_make_bond(bond, length) for bond in bonds]
    except (KeyError, TypeError, ValueError):
        return None
    ring = any(bond['type'] == 'head_tail' for bond in normalized)
    label = topology_type({**record, 'status': 'ok', 'sequence': sequence,
                           'bonds': bonds, 'topology_status': 'known'})
    return {
        'length': length,
        'topology_type': label,
        'realized_topology_status': topology_status,
        'ring': ring,
        'bonds': tuple(normalized),
        'ring_count': int(ring),
    }


def _normalized_weights(weights: dict | None) -> dict:
    values = dict(DEFAULT_WEIGHTS)
    if weights:
        for key, value in weights.items():
            if key in values:
                values[key] = float(value)
    if any(value < 0 for value in values.values()) or not any(values.values()):
        raise ValueError('topology weights must be nonnegative and not all zero')
    total = sum(values.values())
    return {key: value / total for key, value in values.items()}


def _bond_cost(left: dict, right: dict, weights: dict) -> float:
    geometry = sum(abs(a - b) for a, b in zip(left['spacing'], right['spacing'])) / 2.0
    type_cost = float(left['type'] != right['type'])
    role_cost = float(left['roles'] != right['roles'])
    return (weights['geometry'] * geometry + weights['bond_type'] * type_cost
            + weights['bond_role'] * role_cost)


def _minimum_bond_edit(left: tuple[dict, ...], right: tuple[dict, ...], weights: dict) -> float:
    """Minimum substitution/insertion/deletion cost for two small bond sets."""
    n_left, n_right = len(left), len(right)

    @lru_cache(maxsize=None)
    def solve(index: int, used: int) -> float:
        if index == n_left:
            return float(n_right - used.bit_count())
        best = 1.0 + solve(index + 1, used)
        for candidate in range(n_right):
            if not used & (1 << candidate):
                best = min(best, _bond_cost(left[index], right[candidate], weights)
                           + solve(index + 1, used | (1 << candidate)))
        return best

    return solve(0, 0)


def _rotate(descriptor: dict, shift: int) -> dict:
    length = descriptor['length']
    return {**descriptor, 'bonds': tuple(
        _make_bond({'res1': bond['positions'][0], 'atom1': bond['atoms'][0],
                    'res2': bond['positions'][1], 'atom2': bond['atoms'][1],
                    'type': bond['type']}, length, shift)
        for bond in descriptor['bonds'])}


@lru_cache(maxsize=2048)
def _cyclic_variants(length: int, edges: tuple) -> tuple[dict, ...]:
    descriptor = {'length': length, 'ring': True, 'bonds': tuple(
        _make_bond({'res1': first, 'atom1': atom1, 'res2': second,
                    'atom2': atom2, 'type': kind}, length)
        for first, atom1, second, atom2, kind in edges)}
    return tuple(_rotate(descriptor, shift) for shift in range(length))


def _rotation_variants(descriptor: dict) -> tuple[dict, ...]:
    if not descriptor['ring'] or all(edge['type'] == 'head_tail' for edge in descriptor['bonds']):
        return (descriptor,)
    edges = tuple((edge['positions'][0], edge['atoms'][0], edge['positions'][1],
                   edge['atoms'][1], edge['type']) for edge in descriptor['bonds'])
    return _cyclic_variants(descriptor['length'], edges)


def _directed_distance(left: dict, right: dict, weights: dict) -> float:
    length_diff = abs(left['length'] - right['length']) / max(left['length'], right['length'], 1)
    bond_cost = _minimum_bond_edit(left['bonds'], right['bonds'], weights)
    # Normalize by the larger edge count, including head-tail closure edges.
    # Length retains its configured contribution even for edgeless peptides.
    denominator = weights['length'] + max(len(left['bonds']), len(right['bonds']), 1)
    raw = weights['length'] * length_diff + bond_cost
    return min(1.0, raw / denominator)


def cs_ged(left: dict, right: dict, weights: dict | None = None) -> float:
    """Compute a symmetric normalized CS-GED distance in ``[0, 1]``."""
    if not left or not right:
        raise ValueError('both topology descriptors are required')
    normalized = _normalized_weights(weights)
    return min(_directed_distance(a, b, normalized)
               for a in _rotation_variants(left) for b in _rotation_variants(right))


def _nearest(values: list[dict], candidates: list[dict], weights: dict) -> list[float]:
    if not values or not candidates:
        return []
    return [min(cs_ged(value, candidate, weights) for candidate in candidates)
            for value in values]


def _aggregate(values: list[float], *, low_support: bool = False) -> dict:
    if not values:
        return {'status': 'unavailable', 'value': None, 'n': 0}
    return {'status': 'low_support' if low_support else 'ok',
            'value': float(mean(values)), 'n': len(values)}


def _complete_linkage_clusters(distances: list[list[float]], threshold: float) -> list[list[int]]:
    clusters = [[index] for index in range(len(distances))]
    while len(clusters) > 1:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                maximum = max(distances[a][b] for a in clusters[i] for b in clusters[j])
                candidate = (maximum, i, j)
                if maximum <= threshold and (best is None or candidate < best):
                    best = candidate
        if best is None:
            break
        _, i, j = best
        clusters[i] = sorted(clusters[i] + clusters[j])
        del clusters[j]
    return clusters


def _diversity(descriptors: list[dict], thresholds: list[float], weights: dict) -> dict:
    if not descriptors:
        return {'status': 'unavailable', 'mean_pair_cs_ged': None,
                'pair_n': 0, 'entropy': {}}
    matrix = [[0.0] * len(descriptors) for _ in descriptors]
    pairs = []
    for i in range(len(descriptors)):
        for j in range(i + 1, len(descriptors)):
            value = cs_ged(descriptors[i], descriptors[j], weights)
            matrix[i][j] = matrix[j][i] = value
            pairs.append(value)
    entropy, clusters_out = {}, {}
    if len(descriptors) >= 2:
        for threshold in thresholds:
            clusters = _complete_linkage_clusters(matrix, threshold)
            probabilities = [len(cluster) / len(descriptors) for cluster in clusters]
            entropy[_threshold_key(threshold)] = float(
                -sum(probability * math.log(probability) for probability in probabilities))
            clusters_out[_threshold_key(threshold)] = len(clusters)
    return {'status': 'ok' if len(descriptors) >= 2 else 'low_support',
            'mean_pair_cs_ged': float(mean(pairs)) if pairs else 0.0,
            'pair_n': len(pairs), 'entropy': entropy, 'cluster_n': clusters_out}


def topology_metrics(generated: list[dict], reference: list[dict], thresholds: list[float],
                     weights: dict | None = None) -> dict:
    """Calculate pooled, macro and per-topology CS-GED metrics."""
    if not thresholds:
        raise ValueError('at least one topology threshold is required')
    thresholds = sorted({float(value) for value in thresholds})
    if any(value < 0 for value in thresholds):
        raise ValueError('topology thresholds must be nonnegative')
    normalized = _normalized_weights(weights)
    gen = [descriptor for record in generated
           if (descriptor := topology_descriptor(record)) is not None]
    ref = [descriptor for record in reference
           if (descriptor := topology_descriptor(record)) is not None]
    gen_types = {}
    ref_types = {}
    for descriptor in gen:
        gen_types.setdefault(descriptor['topology_type'], []).append(descriptor)
    for descriptor in ref:
        ref_types.setdefault(descriptor['topology_type'], []).append(descriptor)
    all_types = sorted(set(gen_types) | set(ref_types))
    distance_matrix = [[cs_ged(gen_descriptor, ref_descriptor, normalized)
                        for ref_descriptor in ref] for gen_descriptor in gen]
    gen_indices = {}
    ref_indices = {}
    for index, descriptor in enumerate(gen):
        gen_indices.setdefault(descriptor['topology_type'], []).append(index)
    for index, descriptor in enumerate(ref):
        ref_indices.setdefault(descriptor['topology_type'], []).append(index)

    def row_nearest(index):
        return min(distance_matrix[index]) if distance_matrix[index] else None

    def column_nearest(index):
        return min((distance_matrix[row][index] for row in range(len(gen))), default=None)

    def values_for_rows(row_indices, columns=None):
        columns = list(range(len(ref))) if columns is None else list(columns)
        return [min((distance_matrix[row][column] for column in columns), default=None)
                for row in row_indices]

    def values_for_columns(column_indices, rows=None):
        rows = list(range(len(gen))) if rows is None else list(rows)
        return [min((distance_matrix[row][column] for row in rows), default=None)
                for column in column_indices]

    result = {
        'status': 'ok' if gen and ref else 'unavailable',
        'distance_version': DISTANCE_VERSION,
        'generated_n_valid': len(gen), 'reference_n_valid': len(ref),
        'generated_n_total': len(generated), 'reference_n_total': len(reference),
        'weights': normalized, 'thresholds': thresholds,
    }
    novelty_values = [value for index in range(len(gen))
                      if (value := row_nearest(index)) is not None]
    novelty_by_type = {}
    for typ in all_types:
        values = [value for value in values_for_rows(gen_indices.get(typ, [])) if value is not None]
        same_values = [value for value in values_for_rows(gen_indices.get(typ, []), ref_indices.get(typ, []))
                       if value is not None]
        novelty_by_type[typ] = {
            **_aggregate(values), 'reference_n': len(ref_types.get(typ, [])),
            'within_type': _aggregate(same_values, low_support=len(ref_types.get(typ, [])) < 2),
        }
    novelty_macro_values = [item['value'] for item in novelty_by_type.values()
                            if item['value'] is not None]
    result['novelty'] = {
        'micro': _aggregate(novelty_values),
        'macro': {**_aggregate(novelty_macro_values), 'n_types': len(novelty_macro_values)},
        'by_type': novelty_by_type,
    }

    matching_values = [value for index in range(len(ref))
                       if (value := column_nearest(index)) is not None]
    matching_by_type = {}
    coverage_by_type = {}
    for typ in all_types:
        values = [value for value in values_for_columns(ref_indices.get(typ, [])) if value is not None]
        matching_by_type[typ] = {**_aggregate(values), 'generated_n': len(gen_types.get(typ, []))}
        threshold_values = {}
        for threshold in thresholds:
            key = _threshold_key(threshold)
            if not ref_types.get(typ) or not gen:
                threshold_values[key] = {'status': 'unavailable', 'value': None,
                                         'n': len(ref_types.get(typ, []))}
            else:
                threshold_values[key] = {
                    'status': 'ok' if len(ref_types.get(typ, [])) >= 2 else 'low_support',
                    'value': sum(value <= threshold for value in values) / len(values),
                    'n': len(values),
                }
        coverage_by_type[typ] = threshold_values
    result['matching'] = {
        'micro': _aggregate(matching_values),
        'macro': {**_aggregate([item['value'] for item in matching_by_type.values()
                                if item['value'] is not None]),
                  'n_types': sum(item['value'] is not None for item in matching_by_type.values())},
        'by_type': matching_by_type,
    }
    coverage_micro, coverage_macro = {}, {}
    for threshold in thresholds:
        key = _threshold_key(threshold)
        covered = sum(value <= threshold for value in matching_values)
        coverage_micro[key] = ({'status': 'ok', 'value': covered / len(matching_values),
                                'n': len(matching_values)} if matching_values else
                               {'status': 'unavailable', 'value': None, 'n': 0})
        by_type_values = [coverage_by_type[typ][key]['value'] for typ in ref_types
                          if coverage_by_type[typ][key]['value'] is not None]
        coverage_macro[key] = ({'status': 'ok', 'value': sum(by_type_values) / len(by_type_values),
                                'n_types': len(by_type_values)} if by_type_values else
                               {'status': 'unavailable', 'value': None, 'n_types': 0})
    result['coverage'] = {'micro': coverage_micro, 'macro': coverage_macro,
                          'by_type': coverage_by_type}
    result['diversity'] = _diversity(gen, thresholds, normalized)
    return result

