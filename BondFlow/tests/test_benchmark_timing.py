"""Timing boundaries and persistence through the actual benchmark workflow."""
import csv
import json
from pathlib import Path
import time

import pytest
import yaml

from BondFlow.experiment.model_eval import run_benchmark
from BondFlow.experiment.model_eval.benchmark_config import load_config
from BondFlow.tests.test_benchmark_workflow import example_config, write_complex


def _setup(tmp_path, monkeypatch, model_id='bondflow', outcomes=('ok', 'ok')):
    path, data = example_config(tmp_path)
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    write_complex(inputs / 'target.pdb')
    data['run']['models'] = [model_id]
    data['models'] = {model_id: {'num_designs': len(outcomes), 'seed': 1}}
    data['resources'] = {'gpus': [2, 4], 'cpu_workers': 1}
    path.write_text(yaml.safe_dump(data))
    config = load_config(path, repo_root=tmp_path)
    clock = {'now': 100.0, 'calls': 0}
    monkeypatch.setattr(time, 'perf_counter', lambda: clock['now'])

    def generate(model, dataset, options, out, gpus, **kwargs):
        clock['calls'] += 1
        rows = []
        for i, outcome in enumerate(outcomes):
            row = {'target_id': 'target', 'design_id': f'd{i}', 'status': outcome,
                   'structure_path': '', 'peptide_chain': 'B', 'sequence': 'AAAA', 'bonds': []}
            if outcome == 'ok':
                design = write_complex(Path(out) / f'candidate_{i}.pdb')
                row.update(structure_path=str(design), closure_status='failed',
                           chemical_closure_validated=False)
            else:
                row['error'] = 'no structure was generated'
            rows.append(row)
        clock['now'] += 12.0
        return rows

    def evaluate(records, *args):
        clock['now'] += 1000.0
        return records, []

    monkeypatch.setattr(run_benchmark, 'run_model', generate)
    monkeypatch.setattr(run_benchmark, 'evaluate', evaluate)
    return config, clock


def _summary(config):
    with Path(config['run']['output_root'], 'run_summary.csv').open() as handle:
        return next(csv.DictReader(handle))


def _out(config):
    return Path(config['run']['output_root']) / 'toy' / config['run']['models'][0]


@pytest.mark.parametrize('model_id', ['bondflow', 'apcyc', 'cp_composer', 'afcycdesign',
                                     'rfdiffusion_mpnn', 'diffpepbuilder'])
def test_generation_speed_excludes_evaluation_and_includes_failed_closure(tmp_path, monkeypatch, model_id):
    config, clock = _setup(tmp_path, monkeypatch, model_id)
    assert run_benchmark.run(config) == 0
    row = _summary(config)
    assert row['generation_timing_status'] == 'measured'
    assert float(row['generation_wall_seconds']) == 12.0
    assert float(row['generation_seconds_per_design']) == 6.0
    assert float(row['generation_designs_per_hour']) == 600.0
    assert int(row['generation_n_generated']) == 2
    assert int(row['generation_n_records']) == 2
    assert row['closure_n_not_run'] == '2'
    assert row['model_closure_n_failed'] == '2'
    expected_gpus = ['2', '4']
    assert json.loads(row['generation_gpu_ids']) == expected_gpus
    assert int(row['generation_configured_gpu_count']) == len(expected_gpus)
    timing = json.loads((_out(config) / 'generation_timing.json').read_text())
    assert timing['wall_seconds'] == 12.0
    assert timing['scope'] == 'model_pipeline_wall'
    assert timing['manifest_sha256']
    status = json.loads(Path(config['run']['output_root'], 'run_status.json').read_text())[0]
    assert status['generation_execution'] == 'executed'


def test_cached_generation_preserves_original_speed(tmp_path, monkeypatch):
    config, clock = _setup(tmp_path, monkeypatch)
    assert run_benchmark.run(config) == 0
    timing_path = _out(config) / 'generation_timing.json'
    original = timing_path.read_bytes()
    original_mtime = timing_path.stat().st_mtime_ns
    assert run_benchmark.run(config) == 0
    assert clock['calls'] == 1
    assert timing_path.read_bytes() == original
    assert timing_path.stat().st_mtime_ns == original_mtime
    assert float(_summary(config)['generation_wall_seconds']) == 12.0
    status = json.loads(Path(config['run']['output_root'], 'run_status.json').read_text())[0]
    assert status['generation_execution'] == 'cached'


@pytest.mark.parametrize('outcomes, generated, per_design, throughput', [
    (('ok', 'failed'), 1, 12.0, 300.0),
    (('failed', 'failed'), 0, None, 0.0),
])
def test_partial_generation_counts_failure_time_without_division_by_zero(
        tmp_path, monkeypatch, outcomes, generated, per_design, throughput):
    config, clock = _setup(tmp_path, monkeypatch, outcomes=outcomes)
    assert run_benchmark.run(config) == 1
    row = _summary(config)
    assert row['generation_timing_status'] == 'partial'
    assert float(row['generation_wall_seconds']) == 12.0
    assert int(row['generation_n_generated']) == generated
    assert int(row['generation_n_records']) == 2
    assert row['generation_seconds_per_design'] == '' if per_design is None else (
        float(row['generation_seconds_per_design']) == per_design)
    assert float(row['generation_designs_per_hour']) == throughput


def test_imported_results_have_no_generation_speed_even_with_old_timing(tmp_path, monkeypatch):
    config, clock = _setup(tmp_path, monkeypatch)
    assert run_benchmark.run(config) == 0
    manifest = _out(config) / 'manifest.jsonl'
    config['datasets']['toy']['design_roots'] = {'bondflow': {'manifest': str(manifest)}}
    config['run']['stages'] = ['evaluate', 'aggregate']
    assert run_benchmark.run(config) == 0
    row = _summary(config)
    assert row['generation_timing_status'] == 'imported'
    assert row['generation_wall_seconds'] == row['generation_seconds_per_design'] == ''
    assert row['generation_designs_per_hour'] == ''
    assert clock['calls'] == 1


def test_failed_regeneration_retains_elapsed_diagnostic_and_discards_old_speed(tmp_path, monkeypatch):
    config, clock = _setup(tmp_path, monkeypatch)
    assert run_benchmark.run(config) == 0
    config['models']['bondflow']['seed'] = 2

    def fail(*args, **kwargs):
        clock['now'] += 4.0
        raise RuntimeError('sampling failed')

    monkeypatch.setattr(run_benchmark, 'run_model', fail)
    assert run_benchmark.run(config) == 1
    row = _summary(config)
    assert row['generation_timing_status'] == 'failed'
    assert float(row['generation_wall_seconds']) == 4.0
    assert row['generation_seconds_per_design'] == row['generation_designs_per_hour'] == ''
    archived = list((_out(config) / 'history').glob('*/generation_timing.json'))
    assert len(archived) == 1
    assert json.loads(archived[0].read_text())['wall_seconds'] == 12.0


def test_aggregate_without_timing_reports_unavailable_not_zero(tmp_path, monkeypatch):
    config, clock = _setup(tmp_path, monkeypatch)
    assert run_benchmark.run(config) == 0
    (_out(config) / 'generation_timing.json').unlink()
    config['run']['stages'] = ['aggregate']
    assert run_benchmark.run(config) == 0
    row = _summary(config)
    assert row['generation_timing_status'] == 'unavailable'
    assert row['generation_wall_seconds'] == row['generation_seconds_per_design'] == ''
    assert row['generation_designs_per_hour'] == ''


def test_summary_uses_single_design_task_latency_when_available(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_timing import (
        TIMING_FILE, SCOPE, bind_generation_timing, generation_timing_summary,
    )

    output = tmp_path / 'model'
    output.mkdir()
    manifest = output / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps({'status': 'ok', 'generation_task_seconds': value}) + '\n'
                               for value in (2.0, 6.0)))
    (output / TIMING_FILE).write_text(json.dumps({
        'schema_version': 1, 'status': 'running', 'scope': SCOPE, 'gpu_ids': ['5', '6'],
        'wall_seconds': 5.0,
    }))

    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    bind_generation_timing(output, manifest, records)
    result = generation_timing_summary(output)

    assert result['generation_seconds_per_design'] == 2.5
    assert result['generation_task_seconds_mean'] == 4.0
    assert result['generation_designs_per_hour'] == 1440.0


def test_manifest_change_prevents_stale_speed_in_aggregation(tmp_path, monkeypatch):
    config, clock = _setup(tmp_path, monkeypatch)
    assert run_benchmark.run(config) == 0
    manifest = _out(config) / 'manifest.jsonl'
    manifest.write_text(manifest.read_text().splitlines()[0] + '\n')
    (_out(config) / 'design_metrics.jsonl').unlink()
    config['run']['stages'] = ['aggregate']
    assert run_benchmark.run(config) == 0
    row = _summary(config)
    assert row['generation_timing_status'] == 'unavailable'
    assert row['generation_designs_per_hour'] == ''
