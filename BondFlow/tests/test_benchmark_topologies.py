import pytest


def topology_module():
    from BondFlow.experiment.model_eval import benchmark_topologies
    return benchmark_topologies


def test_topology_plan_allocates_exactly_the_requested_design_count():
    mod = topology_module()
    plan = mod.resolve_topology_plan(
        {'num_designs': 8, 'topology_plan': [
            {'topology': 'head_tail', 'num_designs': 3},
            {'topology': 'disulfide', 'num_designs': 5},
        ]}, {'head_tail', 'disulfide'})
    assert plan == [
        {'topology': 'head_tail', 'num_designs': 3},
        {'topology': 'disulfide', 'num_designs': 5},
    ]


def test_topology_plan_rejects_incomplete_or_unsupported_allocations():
    mod = topology_module()
    with pytest.raises(ValueError, match='sum'):
        mod.resolve_topology_plan(
            {'num_designs': 8, 'topology_plan': [{'topology': 'head_tail', 'num_designs': 7}]},
            {'head_tail', 'disulfide'})
    with pytest.raises(ValueError, match='Unsupported'):
        mod.resolve_topology_plan(
            {'num_designs': 1, 'topology_plan': [{'topology': 'isopeptide', 'num_designs': 1}]},
            {'head_tail', 'disulfide'})


@pytest.mark.parametrize('topology', ['disulfide', 'isopeptide'])
def test_sidechain_bond_sites_are_seeded_and_respect_minimum_sequence_separation(topology):
    mod = topology_module()
    first = mod.sample_topology_spec(topology, 12, seed=41)
    second = mod.sample_topology_spec(topology, 12, seed=41)
    assert first == second
    bond = first['bonds'][0]
    assert abs(bond['res1'] - bond['res2']) >= 3
    if topology == 'disulfide':
        assert bond['atom1'] == bond['atom2'] == 'SG'
        assert first['residue_constraints'] == [
            {'position': bond['res1'], 'allowed': 'C'},
            {'position': bond['res2'], 'allowed': 'C'},
        ]
    else:
        assert (bond['atom1'], bond['atom2'], bond['type']) == ('NZ', 'CG', 'isopeptide')
        assert first['residue_constraints'][0] == {'position': bond['res1'], 'allowed': 'K'}
        assert first['residue_constraints'][1]['position'] == bond['res2']
        assert first['residue_constraints'][1]['allowed'] in {'D', 'N'}


def test_topology_seeds_are_stable_per_target_and_design():
    mod = topology_module()
    assert mod.topology_seed(2021, 'target-a', 'disulfide', 0) == mod.topology_seed(2021, 'target-a', 'disulfide', 0)
    assert mod.topology_seed(2021, 'target-a', 'disulfide', 0) != mod.topology_seed(2021, 'target-a', 'disulfide', 1)


@pytest.mark.parametrize('model', ['apcyc', 'bondflow', 'diffpepbuilder'])
def test_uncontrollable_models_reject_forced_topology_plans(model):
    mod = topology_module()
    with pytest.raises(ValueError, match='topology_plan'):
        mod.validate_model_topology_plan(model, {'num_designs': 1, 'topology_plan': [
            {'topology': 'disulfide', 'num_designs': 1}]})


def test_model_plan_validation_happens_when_loading_yaml(tmp_path):
    import yaml
    from BondFlow.experiment.model_eval.benchmark_config import load_config
    path = tmp_path / 'benchmark.yaml'
    data = {'schema_version': 1, 'run': {'datasets': ['toy'], 'models': ['cp_composer']},
            'datasets': {'toy': {'benchmark_dir': str(tmp_path)}},
            'models': {'cp_composer': {'num_designs': 2, 'topology_plan': [
                {'topology': 'head_tail', 'num_designs': 1}]}}}
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='sum'):
        load_config(path)
