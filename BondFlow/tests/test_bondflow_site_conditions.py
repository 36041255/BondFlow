import json
from pathlib import Path

import pytest
import yaml


def _config(tmp_path, *, guided=False):
    path = tmp_path / 'configs' / '6d3x.yaml'
    path.parent.mkdir(parents=True)
    data = {
        'inference': {'num_cycle': 10, 'num_designs': 1, 'seed': None},
        'design_config': {
            'contigs': [['New_14-14'], ['Chain_R:seq_FIX:str_FIX']],
            'bond_condition': ['B|B', 'A|B', 'B|A'],
            'random_bond_sites': {'count': 1, 'min_sequence_separation': 4, 'seed': 20261205},
        },
    }
    if guided:
        data['guidance'] = {'list': [{'name': 'soft_bond_count'}]}
    path.write_text(yaml.safe_dump(data))
    return path


def test_random_pairs_are_reproducible_separated_and_do_not_reset_global_rng():
    import random
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import sample_site_pair

    state = random.getstate()
    pairs = [sample_site_pair(14, 4, seed) for seed in range(100)]
    assert random.getstate() == state
    assert pairs == [sample_site_pair(14, 4, seed) for seed in range(100)]
    assert len(set(pairs)) > 10
    assert all(1 <= i < j <= 14 and j - i >= 4 for i, j in pairs)


def test_default_separation_supports_five_residue_target(tmp_path):
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import materialize_site_conditions

    source = _config(tmp_path)
    cfg = yaml.safe_load(source.read_text())
    cfg['design_config']['contigs'][0] = ['New_5-5']
    cfg['design_config']['random_bond_sites'].pop('min_sequence_separation')
    source.write_text(yaml.safe_dump(cfg))
    effective = materialize_site_conditions(source, 0, 123)
    plan = json.loads(effective.with_suffix('.sites.json').read_text())
    assert plan['pairs'] == [[1, 5]]
    assert plan['min_sequence_separation'] == 4


def test_impossible_site_separation_is_an_error():
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import sample_site_pair

    with pytest.raises(ValueError, match='separation'):
        sample_site_pair(5, 5, 0)


def test_each_design_gets_an_untyped_fixed_pair_and_a_separate_reproducible_plan(tmp_path):
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import materialize_site_conditions

    source = _config(tmp_path)
    original = source.read_text()
    effective = materialize_site_conditions(source, 3, 12345)
    cfg = yaml.safe_load(effective.read_text())
    plan = json.loads(effective.with_suffix('.sites.json').read_text())
    first_config_text = effective.read_text()
    first_plan_text = effective.with_suffix('.sites.json').read_text()
    i, j = plan['pairs'][0]
    assert j - i >= 4
    assert cfg['design_config']['bond_condition'] == [
        'B|B', 'A|B', 'B|A', 'A|A', f'A/{i}-A/{i}|A/{j}-A/{j}:1:FIX',
    ]
    assert cfg['design_config']['contigs'] == yaml.safe_load(original)['design_config']['contigs']
    assert 'random_bond_sites' not in cfg['design_config']
    assert not cfg.get('guidance', {}).get('list')
    assert plan['sampling_seed'] == 12345
    assert plan['target_id'] == '6d3x'
    assert plan['design_index'] == 3
    assert 'type' not in plan and 'atom1' not in plan
    assert source.read_text() == original
    assert materialize_site_conditions(source, 3, 12345).read_text() == first_config_text
    assert effective.with_suffix('.sites.json').read_text() == first_plan_text
    assert materialize_site_conditions(source, 4, 67890) != effective


def test_site_conditioning_leaves_regular_jobs_unchanged(tmp_path):
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import materialize_site_conditions

    path = tmp_path / 'target.yaml'
    path.write_text('inference: {num_cycle: 10}\ndesign_config: {}\n')
    assert materialize_site_conditions(path, 0, 99) == path


def test_fixed_site_experiment_rejects_extra_guidance(tmp_path):
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import materialize_site_conditions

    with pytest.raises(ValueError, match='guidance'):
        materialize_site_conditions(_config(tmp_path, guided=True), 0, 99)


def test_benchmark_forwards_site_policy_as_json(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_models import build_command

    policy = {'count': 1, 'min_sequence_separation': 4, 'seed': 20261205}
    command = build_command('bondflow', {'benchmark_dir': str(tmp_path)},
                            {'num_designs': 1, 'guidance_mode': 'none',
                             'random_bond_sites': policy}, tmp_path / 'out', ['0'])
    assert json.loads(command[command.index('--random-bond-sites') + 1]) == policy


def test_config_builder_keeps_policy_and_removes_template_guidance(tmp_path):
    from BondFlow.experiment.model_eval.bondflow_cyc.build_cycpep_benchmark_configs import _build_config

    policy = {'count': 1, 'min_sequence_separation': 4, 'seed': 20261205}
    result = _build_config(
        template_cfg={'guidance': {'list': [{'name': 'soft_bond_count'}]}},
        pdb_path=tmp_path / 'ref.pdb', output_prefix=str(tmp_path / 'designs'),
        target_chains=['R'], new_length_range='14-14', hotspots=[],
        guidance_cfg=None, num_designs=1, num_cycle=10, inference_step=200,
        sidechain_refine_steps=50, random_bond_sites=policy,
    )
    assert 'guidance' not in result
    assert result['design_config']['random_bond_sites'] == policy


def test_site_plan_is_retained_separately_from_observed_chemistry(tmp_path):
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import attach_site_plan

    out = tmp_path
    _config(tmp_path)
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import materialize_site_conditions
    effective = materialize_site_conditions(out / 'configs/6d3x.yaml', 0, 123)
    record = {'target_id': '6d3x', 'bonds': [], 'topology_status': 'known'}
    attach_site_plan(record, out, 0)
    assert record['planned_site_pairs'] == json.loads(effective.with_suffix('.sites.json').read_text())['pairs']
    assert record['bonds'] == []
    assert record['topology_status'] == 'known'


def test_site_satisfaction_requires_the_planned_pair_to_pass_closure():
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import score_site_constraints

    record = {'status': 'ok', 'planned_site_pairs': [[2, 10]],
              'topology_status': 'known', 'bonds': [{'res1': 10, 'res2': 2}],
              'realized_topology_status': 'known_empty', 'realized_bonds': []}
    score_site_constraints(record)
    assert record['Site_Constraint_Declared_Success'] == 1
    assert record['Site_Constraint_Realized_Success'] == 0
    record['realized_topology_status'] = 'known'
    record['realized_bonds'] = [{'res1': 10, 'res2': 2}]
    score_site_constraints(record)
    assert record['Site_Constraint_Realized_Success'] == 1


def test_other_successful_edges_do_not_satisfy_the_planned_sites():
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import score_site_constraints

    record = {'status': 'ok', 'planned_site_pairs': [[2, 10]],
              'topology_status': 'known', 'bonds': [{'res1': 3, 'res2': 11}],
              'realized_topology_status': 'known', 'realized_bonds': [{'res1': 3, 'res2': 11}]}
    score_site_constraints(record)
    assert record['Site_Constraint_Declared_Success'] == 0
    assert record['Site_Constraint_Realized_Success'] == 0


def test_unavailable_closure_is_missing_and_generation_failure_is_zero():
    from BondFlow.experiment.model_eval.bondflow_cyc.site_conditions import score_site_constraints

    record = {'status': 'ok', 'planned_site_pairs': [[2, 10]],
              'topology_status': 'known', 'bonds': [],
              'realized_topology_status': 'unavailable', 'realized_bonds': []}
    score_site_constraints(record)
    assert record['Site_Constraint_Realized_Success'] is None
    record['status'] = 'failed'
    score_site_constraints(record)
    assert record['Site_Constraint_Realized_Success'] == 0


def test_legacy_bondflow_generation_keeps_task_metadata_and_failed_attempts(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import run_benchmark
    from BondFlow.experiment.model_eval.benchmark_config import load_config
    from BondFlow.tests.test_benchmark_workflow import example_config, write_complex

    path, data = example_config(tmp_path)
    (tmp_path / 'inputs').mkdir()
    write_complex(tmp_path / 'inputs/target.pdb')
    candidate = write_complex(tmp_path / 'candidate.pdb')
    data['run']['stages'] = ['generate', 'aggregate']
    path.write_text(yaml.safe_dump(data))
    cfg = load_config(path, repo_root=tmp_path)
    records = [
        {'target_id': 'target', 'design_id': 'first', 'structure_path': str(candidate),
         'peptide_chain': 'B', 'status': 'ok', 'generation_task_seconds': 2.5,
         'planned_site_pairs': [[1, 4]]},
        {'target_id': 'target', 'design_id': 'failed', 'structure_path': '',
         'status': 'failed', 'error': 'sampling failed', 'generation_task_seconds': 1.0,
         'planned_site_pairs': [[1, 4]]},
    ]
    monkeypatch.setattr(run_benchmark, 'run_model', lambda *a, **k: None)
    monkeypatch.setattr(run_benchmark, 'normalize_legacy', lambda *a, **k: records)
    assert run_benchmark.run(cfg) == 1
    root = Path(cfg['run']['output_root']) / 'toy/bondflow'
    manifest = [json.loads(line) for line in (root / 'manifest.jsonl').read_text().splitlines()]
    assert len(manifest) == 2
    assert manifest[0]['planned_site_pairs'] == [[1, 4]]
    timing = json.loads((root / 'generation_timing.json').read_text())
    assert timing['generation_task_seconds_n'] == 2
