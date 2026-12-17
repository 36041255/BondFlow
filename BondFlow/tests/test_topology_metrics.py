import math

import pytest


def mod():
    from BondFlow.experiment.model_eval import topology_metrics
    return topology_metrics


def record(length=10, bonds=None, topology_status='known', status='ok'):
    return {
        'status': status,
        'sequence': 'A' * length,
        'bonds': [] if bonds is None else bonds,
        'topology_status': topology_status,
    }


def bond(res1, atom1, res2, atom2, typ):
    return {'res1': res1, 'atom1': atom1, 'res2': res2, 'atom2': atom2, 'type': typ}


def test_identical_topology_has_zero_symmetric_cs_ged():
    m = mod()
    left = m.topology_descriptor(record(bonds=[bond(2, 'SG', 9, 'SG', 'disulfide')]))
    right = m.topology_descriptor(record(bonds=[bond(2, 'SG', 9, 'SG', 'disulfide')]))
    assert left is not None
    assert m.cs_ged(left, right) == pytest.approx(0.0)
    assert m.cs_ged(right, left) == pytest.approx(0.0)


def test_disulfide_endpoint_order_is_ignored_but_type_change_costs_more_than_shift():
    m = mod()
    first = m.topology_descriptor(record(bonds=[bond(2, 'SG', 9, 'SG', 'disulfide')]))
    reversed_endpoints = m.topology_descriptor(record(bonds=[bond(9, 'SG', 2, 'SG', 'disulfide')]))
    shifted = m.topology_descriptor(record(bonds=[bond(3, 'SG', 8, 'SG', 'disulfide')]))
    isopeptide = m.topology_descriptor(record(bonds=[bond(2, 'NZ', 9, 'CG', 'isopeptide')]))
    assert m.cs_ged(first, reversed_endpoints) == pytest.approx(0.0)
    assert 0 < m.cs_ged(first, shifted) < m.cs_ged(first, isopeptide)


def test_head_tail_rotation_is_invariant():
    m = mod()
    first = m.topology_descriptor(record(10, [bond(1, 'N', 10, 'C', 'head_tail')]))
    rotated = m.topology_descriptor(record(10, [bond(4, 'N', 3, 'C', 'head_tail')]))
    assert m.cs_ged(first, rotated) == pytest.approx(0.0)


def test_head_tail_is_kept_as_a_positioned_chemical_edge():
    m = mod()
    descriptor = m.topology_descriptor(record(14, [bond(1, 'N', 14, 'C', 'head_tail')]))
    assert len(descriptor['bonds']) == 1
    assert descriptor['bonds'][0]['type'] == 'head_tail'
    assert descriptor['bonds'][0]['positions'] == (1, 14)
    assert descriptor['bonds'][0]['spacing'] == (0.0, 1.0, 0.0)


@pytest.mark.parametrize('sites, geometry', [((1, 14), 0.0), ((2, 9), 6 / 13)])
def test_disulfide_to_head_tail_uses_one_chemical_edge_substitution(sites, geometry):
    m = mod()
    disulfide = m.topology_descriptor(record(14, [bond(sites[0], 'SG', sites[1], 'SG', 'disulfide')]))
    head_tail = m.topology_descriptor(record(14, [bond(1, 'N', 14, 'C', 'head_tail')]))
    expected = (0.45 * geometry + 0.25 + 0.10) / 1.20
    assert m.cs_ged(disulfide, head_tail) == pytest.approx(expected)
    assert m.cs_ged(head_tail, disulfide) == pytest.approx(expected)


def test_linear_to_head_tail_and_linear_to_disulfide_share_edge_insertion_cost():
    m = mod()
    linear = m.topology_descriptor(record(14))
    head_tail = m.topology_descriptor(record(14, [bond(1, 'N', 14, 'C', 'head_tail')]))
    disulfide = m.topology_descriptor(record(14, [bond(2, 'SG', 9, 'SG', 'disulfide')]))
    assert m.cs_ged(linear, head_tail) == pytest.approx(1 / 1.20)
    assert m.cs_ged(linear, disulfide) == pytest.approx(1 / 1.20)


def test_adding_disulfide_to_head_tail_counts_both_edges_in_normalization():
    m = mod()
    head_tail = bond(1, 'N', 14, 'C', 'head_tail')
    single = m.topology_descriptor(record(14, [head_tail]))
    double = m.topology_descriptor(record(14, [head_tail, bond(2, 'SG', 9, 'SG', 'disulfide')]))
    assert m.cs_ged(single, double) == pytest.approx(1 / 2.20)
    assert m.cs_ged(double, single) == pytest.approx(1 / 2.20)


def test_cyclic_sidechain_positions_are_invariant_to_the_sequence_origin():
    m = mod()
    head_tail = bond(1, 'N', 12, 'C', 'head_tail')
    first = m.topology_descriptor(record(12, [head_tail, bond(2, 'SG', 7, 'SG', 'disulfide')]))
    shifted = m.topology_descriptor(record(12, [head_tail, bond(5, 'SG', 10, 'SG', 'disulfide')]))
    assert m.cs_ged(first, shifted) == pytest.approx(0.0)


def test_cyclic_origin_invariance_also_holds_for_different_lengths():
    m = mod()
    left = m.topology_descriptor(record(10, [bond(1, 'N', 10, 'C', 'head_tail'),
                                             bond(2, 'SG', 6, 'SG', 'disulfide')]))
    right = m.topology_descriptor(record(11, [bond(1, 'N', 11, 'C', 'head_tail'),
                                              bond(2, 'SG', 6, 'SG', 'disulfide')]))
    shifted = m.topology_descriptor(record(11, [bond(1, 'N', 11, 'C', 'head_tail'),
                                                bond(5, 'SG', 9, 'SG', 'disulfide')]))
    expected = m.cs_ged(left, right)
    assert m.cs_ged(left, shifted) == pytest.approx(expected)
    assert m.cs_ged(shifted, left) == pytest.approx(expected)


def test_rotation_preserves_atom_to_residue_association():
    m = mod()
    descriptor = m.topology_descriptor(record(12, [bond(1, 'N', 12, 'C', 'head_tail'),
                                                   bond(8, 'CG', 3, 'NZ', 'isopeptide')]))
    rotated = m._rotate(descriptor, 2)
    edge = next(edge for edge in rotated['bonds'] if edge['type'] == 'isopeptide')
    assert set(zip(edge['positions'], edge['atoms'])) == {(6, 'CG'), (1, 'NZ')}


def test_topology_metrics_reports_micro_macro_and_per_type_coverage():
    m = mod()
    refs = [
        record(10),
        record(10, [bond(2, 'SG', 9, 'SG', 'disulfide')]),
    ]
    generated = [
        record(10),
        record(10, [bond(3, 'SG', 8, 'SG', 'disulfide')]),
        record(10, [bond(2, 'NZ', 9, 'CG', 'isopeptide')]),
    ]
    result = m.topology_metrics(generated, refs, thresholds=[0.1, 0.5])
    assert result['status'] == 'ok'
    assert result['distance_version'] == 'cs_ged_unified_edges_v2'
    assert result['generated_n_valid'] == 3
    assert result['reference_n_valid'] == 2
    assert result['novelty']['micro']['n'] == 3
    assert result['novelty']['macro']['n_types'] == 3
    assert result['coverage']['micro']['0.1']['n'] == 2
    assert result['coverage']['by_type']['linear']['0.1']['status'] == 'low_support'
    assert result['coverage']['by_type']['isopeptide']['0.1']['status'] == 'unavailable'
    assert math.isfinite(result['diversity']['mean_pair_cs_ged'])


def test_topology_descriptor_uses_only_realized_closure_edges():
    m = mod()
    declared = [bond(2, 'SG', 9, 'SG', 'disulfide')]
    failed = record(10, declared)
    failed.update(realized_bonds=[], realized_topology_status='known_empty')
    descriptor = m.topology_descriptor(failed)
    assert descriptor is not None
    assert descriptor['topology_type'] == 'linear'
    assert descriptor['bonds'] == ()


def test_unavailable_closure_does_not_silently_become_linear():
    m = mod()
    row = record(10, [bond(2, 'SG', 9, 'SG', 'disulfide')])
    row.update(realized_bonds=[], realized_topology_status='unavailable')
    assert m.topology_descriptor(row) is None


def test_unknown_and_empty_reference_are_explicitly_unavailable():
    m = mod()
    generated = [record(10, topology_status='unknown'), record(10, status='failed')]
    result = m.topology_metrics(generated, [], thresholds=[0.2])
    assert result['status'] == 'unavailable'
    assert result['generated_n_valid'] == 0
    assert result['reference_n_valid'] == 0
    assert result['novelty']['micro']['status'] == 'unavailable'
    assert result['coverage']['micro']['0.2']['status'] == 'unavailable'
    assert result['diversity']['status'] == 'unavailable'
