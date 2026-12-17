import json
from pathlib import Path

import yaml


def test_config_accepts_peptide_reference_metric(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_config import load_config

    config_path = tmp_path / 'benchmark.yaml'
    config_path.write_text(yaml.safe_dump({
        'schema_version': 1,
        'run': {'datasets': ['toy'], 'models': ['bondflow'], 'stages': ['evaluate']},
        'datasets': {'toy': {'benchmark_dir': str(tmp_path)}},
        'models': {'bondflow': {'num_designs': 1}},
        'metrics': {'existing': [], 'novelty': False, 'complex_novelty': False,
                    'self_consistency': False, 'energy': False,
                    'peptide_reference': {'manifest': str(tmp_path / 'refs.jsonl'),
                                          'topology_thresholds': [0.1]}},
    }))
    config = load_config(config_path)
    assert config['metrics']['peptide_reference']['manifest'] == str((tmp_path / 'refs.jsonl').resolve())


def test_reference_metrics_are_saved_and_flattenable(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import run_benchmark

    refs = tmp_path / 'refs.jsonl'
    refs.write_text(json.dumps({
        'id': 'ref:A', 'structure_path': 'ref.pdb', 'chain_id': 'A', 'sequence': 'AAAA',
        'bonds': [], 'topology_status': 'known', 'topology_type': 'linear',
    }) + '\n')
    (tmp_path / 'ref.pdb').write_text(
        'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 80.00           N\n'
        'ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00 80.00           C\n'
        'ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00 80.00           C\n'
        'END\n'
    )
    monkeypatch.setattr(run_benchmark, 'structural_coverage', lambda *args, **kwargs: {
        'status': 'ok', 'coverage': {'0.5': {'status': 'ok', 'value': 0.5, 'n': 2}},
        'matching_qtm': 0.55, 'reference_n_valid': 2, 'generated_n_valid': 2,
    })
    rows = [{
        'status': 'ok', 'sequence': 'AAAA', 'bonds': [], 'topology_status': 'known',
        'topology_type': 'linear', 'target_id': 'toy', 'design_id': 'd0',
    }]
    config = {'metrics': {'peptide_reference': {
        'manifest': str(refs), 'topology_thresholds': [0.1], 'coverage_thresholds': [0.5],
    }}}
    result = run_benchmark.evaluate_reference_metrics(rows, {}, config, tmp_path / 'out')
    assert result['topology']['status'] == 'ok'
    assert result['topology']['distance_version'] == 'cs_ged_unified_edges_v2'
    assert result['structural']['matching_qtm'] == 0.55
    assert (tmp_path / 'out' / 'reference_metrics.json').is_file()
    flat = run_benchmark.flatten_reference_metrics(result)
    assert flat['ShortPeptide_PDB_Coverage_at_0.5'] == 0.5
    assert flat['Topology_Novelty_CS_GED_n_valid'] == 1
    assert flat['Topology_Distance_Version'] == 'cs_ged_unified_edges_v2'


def test_aggregate_reuses_saved_reference_metrics(tmp_path):
    from BondFlow.experiment.model_eval.run_benchmark import aggregate

    model_dir = tmp_path / 'toy' / 'bondflow'
    model_dir.mkdir(parents=True)
    (model_dir / 'design_metrics.jsonl').write_text(json.dumps({
        'status': 'ok', 'topology_status': 'known', 'sequence': 'AAAA', 'bonds': [],
        'topology_type': 'linear', 'target_id': 'toy', 'design_id': 'd0',
    }) + '\n')
    (model_dir / 'reference_metrics.json').write_text(json.dumps({
        'status': 'ok',
        'structural': {'status': 'ok', 'matching_qtm': 0.8,
                       'coverage': {'0.5': {'status': 'ok', 'value': 1.0, 'n': 2}}},
        'topology': {'status': 'ok',
                     'novelty': {'micro': {'status': 'ok', 'value': 0.2, 'n': 1}, 'macro': {'status': 'ok', 'value': 0.2, 'n': 1}},
                     'matching': {'micro': {'status': 'ok', 'value': 0.1, 'n': 1}, 'macro': {'status': 'ok', 'value': 0.1, 'n': 1}},
                     'coverage': {'micro': {'0.1': {'status': 'ok', 'value': 1.0, 'n': 1}}, 'macro': {'0.1': {'status': 'ok', 'value': 1.0, 'n_types': 1}}},
                     'diversity': {'status': 'low_support', 'mean_pair_cs_ged': 0.0, 'pair_n': 0, 'entropy': {}}},
    }))
    summaries = aggregate(tmp_path, {'run': {'datasets': ['toy'], 'models': ['bondflow']}})
    assert summaries[0]['ShortPeptide_PDB_Coverage_at_0.5'] == 1.0
    assert summaries[0]['Topology_Novelty_CS_GED'] == 0.2
    assert summaries[0]['Topology_Distance_Version'] == 'cs_ged_separate_ring_v1'

