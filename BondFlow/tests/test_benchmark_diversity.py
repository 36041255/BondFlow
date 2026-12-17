"""Structural diversity has the same positive direction in fresh and reused scores."""
import csv
import json
import math
import sys

import pandas as pd
import pytest


def run_evaluator(tmp_path, monkeypatch, pair_scores, previous=None):
    from BondFlow.experiment.analysis import evaluate_benchmark_designs as evaluator

    references = tmp_path / 'references'
    references.mkdir()
    reference = references / 'target.pdb'
    reference.write_text(
        'ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C\n'
        'END\n'
    )
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(dict(
        target_id='target', structure_path=str(tmp_path / f'd{i}.pdb'), peptide_chain='A',
        bonds=[], status='ok',
    )) + '\n' for i in range(3)))
    output = tmp_path / 'scores'
    output.mkdir()
    if previous is not None:
        pd.DataFrame([{'Benchmark': 'target', **previous}]).to_csv(
            output / 'benchmark_level_summary.csv', index=False,
        )

    def fake_score(tasks_to_run, *args, **kwargs):
        rows = [dict(Benchmark='target', Design_Path=t['design_path'], Error=None)
                for t in tasks_to_run]
        pairs = [dict(Benchmark='target', Ligand_A=f'd{i}', Ligand_B=f'd{i+1}',
                      TMscore_Mean=score) for i, score in enumerate(pair_scores)]
        return rows, {'target': pairs}

    monkeypatch.setattr(evaluator, '_score_pooled', fake_score)
    monkeypatch.setattr(sys, 'argv', [
        'evaluate', '--benchmark_dir', str(references), '--design_dir', str(tmp_path),
        '--design_manifest', str(manifest), '--output_dir', str(output), '--task_types', 'tm',
        *(['--skip_pairwise_tm'] if previous is not None else []),
    ])
    evaluator.main()
    return (pd.read_csv(output / 'benchmark_level_summary.csv').iloc[0],
            pd.read_csv(output / 'global_summary.csv').iloc[0])


@pytest.mark.parametrize('pairs, expected', [([0.2, 0.4, 0.6], 0.6), ([1.0]*3, 0.0), ([], None)])
def test_diversity_is_one_minus_pairwise_tm_not_negative_or_missing_zero(tmp_path, monkeypatch, pairs, expected):
    target, overall = run_evaluator(tmp_path, monkeypatch, pairs)
    actual = target['Ligand_Diversity_MeanPairTM']
    if expected is None:
        assert math.isnan(actual)
        assert math.isnan(overall['Benchmark_Average_of_Ligand_Diversity'])
    else:
        assert actual == pytest.approx(expected)
        assert overall['Benchmark_Average_of_Ligand_Diversity'] == pytest.approx(expected)


@pytest.mark.parametrize('previous', [
    {'Ligand_Diversity_MeanPairTM_minus1': -0.6},
    {'Ligand_Diversity_MeanPairTM': 0.6},
    {'Ligand_Diversity_MeanPairTM': 0.6, 'Ligand_Diversity_MeanPairTM_minus1': -0.2},
])
def test_non_tm_rerun_preserves_positive_diversity_from_old_and_new_summaries(tmp_path, monkeypatch, previous):
    target, overall = run_evaluator(tmp_path, monkeypatch, [], previous)
    assert target['Ligand_Diversity_MeanPairTM'] == pytest.approx(0.6)
    assert overall['Benchmark_Average_of_Ligand_Diversity'] == pytest.approx(0.6)


@pytest.mark.parametrize('previous', [
    {'Ligand_Diversity_MeanPairTM_minus1': -0.6},
    {'Ligand_Diversity_MeanPairTM': 0.6},
    {'Ligand_Diversity_MeanPairTM': 0.6, 'Ligand_Diversity_MeanPairTM_minus1': -0.2},
])
def test_one_click_aggregate_uses_positive_target_diversity(tmp_path, previous):
    from BondFlow.experiment.model_eval.run_benchmark import aggregate

    existing = tmp_path / 'toy/bondflow/existing'
    existing.mkdir(parents=True)
    pd.DataFrame([dict(Benchmark='target', **previous)]).to_csv(
        existing / 'benchmark_level_summary.csv', index=False,
    )
    summary = aggregate(tmp_path, {'run': {'datasets': ['toy'], 'models': ['bondflow']}})[0]
    assert summary['Ligand_Diversity_MeanPairTM_target_mean'] == pytest.approx(0.6)
    assert 'Ligand_Diversity_MeanPairTM_minus1_target_mean' not in summary
    with (tmp_path / 'run_summary.csv').open() as handle:
        saved = next(csv.DictReader(handle))
    assert float(saved['Ligand_Diversity_MeanPairTM_target_mean']) == pytest.approx(0.6)
