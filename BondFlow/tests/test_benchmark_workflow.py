import json
from pathlib import Path

import pytest
import yaml


def write_complex(path):
    lines = []
    serial = 0
    for chain, n in [('A', 2), ('B', 4)]:
        for i in range(1, n + 1):
            for atom, offset in [('N', 0), ('CA', 1), ('C', 2), ('O', 3)]:
                serial += 1
                lines.append(f'ATOM  {serial:5d} {atom:^4s} ALA {chain}{i:4d}    {i*3.8+offset:8.3f}{0.:8.3f}{0.:8.3f}  1.00 80.00           {atom[0]:>2s}\n')
        lines.append('TER\n')
    path.write_text(''.join(lines) + 'END\n')
    return path


def write_close_terminal_cysteine_peptide(path):
    """Write a deliberately geometry-invalid close-contact cyclic candidate."""
    lines = []
    serial = 0
    for index in range(1, 5):
        x = float(index * 5)
        coords = {
            'N': (x, 0.0, 0.0),
            'CA': (x, 1.0, 0.0),
            'C': (x, 2.0, 0.0),
            'O': (x, 3.0, 0.0),
            'CB': (x, -1.0, 0.0),
            'SG': (x, -2.0, 0.0),
        }
        if index == 1:
            coords['N'] = (0.0, 0.0, 0.0)
        if index == 4:
            coords['C'] = (1.33, 0.0, 0.0)
        if index == 2:
            coords['SG'] = (5.0, -2.0, 0.0)
        if index == 3:
            coords['SG'] = (7.05, -2.0, 0.0)
        for atom, (px, py, pz) in coords.items():
            serial += 1
            element = atom[0]
            lines.append(
                f'ATOM  {serial:5d} {atom:^4s} CYS A{index:4d}    '
                f'{px:8.3f}{py:8.3f}{pz:8.3f}  1.00 80.00           {element:>2s}\n'
            )
    path.write_text(''.join(lines) + 'TER\nEND\n')
    return path


def example_config(tmp_path):
    data = {'schema_version': 1, 'run': {'datasets': ['toy'], 'models': ['bondflow'], 'output_root': 'result'},
            'datasets': {'toy': {'benchmark_dir': 'inputs'}}, 'models': {'bondflow': {}},
            'metrics': {'existing': [], 'novelty': False, 'self_consistency': False}}
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(data))
    return path, data


def test_config_paths_and_model_validation(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_config import load_config
    path, data = example_config(tmp_path)
    config = load_config(path, repo_root=tmp_path)
    assert config['datasets']['toy']['benchmark_dir'] == str(tmp_path / 'inputs')
    assert config['run']['output_root'] == str(tmp_path / 'result')
    data['run']['models'] = ['funcbind']
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='model'):
        load_config(path, repo_root=tmp_path)


def test_config_registers_boltzgen(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_config import load_config
    path, data = example_config(tmp_path)
    data['run']['models'] = ['boltzgen']
    data['models'] = {'boltzgen': {'env': 'BoltzGen', 'cache_dir': 'external/boltzgen-cache'}}
    path.write_text(yaml.safe_dump(data))

    config = load_config(path, repo_root=tmp_path)

    assert config['models']['boltzgen']['cache_dir'] == str(tmp_path / 'external/boltzgen-cache')


def test_config_expands_shared_resource_and_conda_roots(monkeypatch, tmp_path):
    from BondFlow.experiment.model_eval.benchmark_config import load_config

    shared = tmp_path / 'public' / 'BondFlow'
    conda = tmp_path / 'conda' / 'envs'
    monkeypatch.setenv('BONDFLOW_SHARED_ROOT', str(shared))
    monkeypatch.setenv('BONDFLOW_CONDA_ROOT', str(conda))
    path, data = example_config(tmp_path)
    data['run']['models'] = ['cp_composer']
    data['models'] = {'cp_composer': {
        'root': '${BONDFLOW_SHARED_ROOT}/external/CP-Composer',
        'python': '${BONDFLOW_CONDA_ROOT}/CPComposer/bin/python',
    }}
    path.write_text(yaml.safe_dump(data))

    config = load_config(path, repo_root=tmp_path)

    assert config['models']['cp_composer']['root'] == str(shared / 'external/CP-Composer')
    assert config['models']['cp_composer']['python'] == str(conda / 'CPComposer/bin/python')


def test_default_benchmark_includes_boltzgen():
    from BondFlow.experiment.model_eval.benchmark_config import load_config

    config = load_config(Path(__file__).parents[1] / 'config/benchmark/cyclic_peptide.yaml')

    assert 'boltzgen' in config['run']['models']


def test_default_benchmark_enables_both_peptide_novelty_metrics():
    from BondFlow.experiment.model_eval.benchmark_config import load_config

    config = load_config(Path(__file__).parents[1] / 'config/benchmark/cyclic_peptide.yaml')

    assert config['metrics']['novelty']
    assert config['metrics']['complex_novelty']


def test_manifest_classifies_autonomous_topologies_and_aggregates_plan_counts(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_structures import import_designs, write_jsonl
    from BondFlow.experiment.model_eval.run_benchmark import aggregate
    write_complex(tmp_path / 'target.pdb')
    out = tmp_path / 'results/toy/apcyc'; out.mkdir(parents=True)
    write_jsonl(out / 'generated.jsonl', [
        {'target_id': 'target', 'design_id': 'autonomous', 'structure_path': str(tmp_path / 'target.pdb'),
         'peptide_chain': 'B', 'bonds': [{'res1': 1, 'atom1': 'N', 'res2': 4, 'atom2': 'C', 'type': 'head_tail'}],
         'topology_status': 'known', 'planned_topology': 'head_tail', 'closure_status': 'failed'},
        {'target_id': 'target', 'design_id': 'no_structure', 'structure_path': '', 'status': 'failed',
         'planned_topology': 'disulfide', 'bonds': [], 'topology_status': 'unknown'},
    ])
    dataset = {'benchmark_dir': str(tmp_path), 'design_roots': {'apcyc': {'manifest': str(out / 'generated.jsonl')}}}
    rows = import_designs('toy', 'apcyc', dataset, {}, out)
    assert [row['topology_type'] for row in rows] == ['head_tail', 'unknown']
    write_jsonl(out / 'manifest.jsonl', rows)
    summary = aggregate(tmp_path / 'results', {'run': {'datasets': ['toy'], 'models': ['apcyc']}})[0]
    assert summary['planned_topology_n_head_tail'] == 1
    assert summary['planned_topology_n_disulfide'] == 1
    assert summary['topology_type_n_head_tail'] == 1
    assert summary['closure_n_not_run'] == 2
    assert summary['model_closure_n_failed'] == 1


def test_boltzgen_preflight_checks_cli_in_configured_environment(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import setup_benchmark

    calls = []
    class Result:
        returncode = 0

    monkeypatch.setattr(setup_benchmark.subprocess, 'run',
                        lambda command, **kwargs: calls.append((command, kwargs)) or Result())
    (tmp_path / 'inputs').mkdir()
    config = {
        'run': {'datasets': ['toy'], 'models': ['boltzgen'], 'stages': ['generate']},
        'datasets': {'toy': {'benchmark_dir': str(tmp_path / 'inputs')}},
        'models': {'boltzgen': {'env': 'BoltzGen', 'binary': 'boltzgen'}},
        'resources': {'gpus': ['cpu']},
    }

    result = setup_benchmark.preflight(config)

    assert result['ready'] is False
    assert calls[0][0] == ['conda', 'run', '-n', 'BoltzGen', 'boltzgen', '--help']
    assert any(check['component'] == 'model/boltzgen/cli' and check['status'] == 'ok'
               for check in result['checks'])
    assert all(any(check['component'] == 'model/boltzgen/weight/' + filename
                   and check['status'] == 'missing' for check in result['checks'])
               for filename in ('boltzgen1_diverse.ckpt', 'boltzgen1_adherence.ckpt',
                                'boltzgen1_ifold.ckpt', 'boltz2_conf_final.ckpt'))
    assert any(check['component'] == 'model/boltzgen/gpu' and check['status'] == 'missing'
               for check in result['checks'])


def test_energy_preflight_checks_pyrosetta_in_configured_python(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import setup_benchmark

    python = tmp_path / 'analysis/bin/python'
    python.parent.mkdir(parents=True)
    python.touch()
    (tmp_path / 'inputs').mkdir()
    calls = []

    class Result:
        returncode = 0

    monkeypatch.setattr(setup_benchmark.subprocess, 'run',
                        lambda command, **kwargs: calls.append(command) or Result())
    config = {
        'run': {'datasets': ['toy'], 'models': [], 'stages': ['evaluate']},
        'datasets': {'toy': {'benchmark_dir': str(tmp_path / 'inputs')}},
        'models': {},
        'metrics': {'energy': {'relax': False}, 'novelty': False, 'self_consistency': False},
        'evaluation': {'python': str(python)},
    }

    result = setup_benchmark.preflight(config)

    assert calls == [[str(python), '-c', 'import pyrosetta']]
    assert any(check['component'] == 'evaluation/pyrosetta' and check['status'] == 'ok'
               for check in result['checks'])


def test_boltzgen_setup_creates_isolated_env_and_installs_package(monkeypatch):
    from BondFlow.experiment.model_eval import setup_boltzgen

    calls = []
    class Result:
        returncode = 0
        stdout = '{"envs": []}'

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[-2:] == ['boltzgen', '--help'] and calls.count(command) == 1:
            raise setup_boltzgen.subprocess.CalledProcessError(1, command)
        return Result()

    monkeypatch.setattr(setup_boltzgen.subprocess, 'run', fake_run)
    result = setup_boltzgen.setup({'env': 'BG-test', 'python_version': '3.12'})

    assert result['status'] == 'installed'
    assert calls[0] == ['conda', 'env', 'list', '--json']
    assert calls[1] == ['conda', 'create', '-y', '-n', 'BG-test', 'python=3.12']
    assert calls[2] == ['conda', 'run', '-n', 'BG-test', 'boltzgen', '--help']
    assert calls[3][:7] == ['conda', 'run', '--no-capture-output', '-n', 'BG-test', 'python', '-m']
    assert calls[3][-2:] == ['install', 'boltzgen']
    assert calls[4] == ['conda', 'run', '-n', 'BG-test', 'boltzgen', '--help']


def test_boltzgen_setup_downloads_required_model_checkpoints(monkeypatch, tmp_path):
    from BondFlow.experiment.model_eval import setup_boltzgen

    calls = []
    class Result:
        returncode = 0
        stdout = '{"envs": ["/envs/BG-test"]}'

    monkeypatch.setattr(setup_boltzgen.subprocess, 'run',
                        lambda command, **kwargs: calls.append(command) or Result())
    result = setup_boltzgen.setup({'env': 'BG-test', 'cache_dir': str(tmp_path / 'cache'),
                                   'download_models': True, 'prewarm_esmfold2': False,
                                   'hf_endpoint': 'https://hf-mirror.com',
                                   'hf_xet_high_performance': True})

    assert result['status'] == 'ready'
    assert calls[1] == ['conda', 'run', '-n', 'BG-test', 'boltzgen', '--help']
    downloads = [call for call in calls if 'download' in call]
    assert [call[call.index('download') + 1] for call in downloads] == [
        'design-diverse', 'design-adherence', 'folding', 'inverse-fold']
    assert all(call[-2:] == ['--cache', str(tmp_path / 'cache')] for call in downloads)
    assert result['weights']['cache_dir'] == str(tmp_path / 'cache')
    assert (tmp_path / 'cache/hf').is_dir()
    assert (tmp_path / 'cache/uv').is_dir()
    assert result['weights']['boltzgen'] == 'downloaded'


def test_boltzgen_downloads_groups_independently_after_one_network_failure(monkeypatch, tmp_path):
    from BondFlow.experiment.model_eval import setup_boltzgen

    calls = []
    class Result:
        returncode = 0
        stdout = '{"envs": ["/envs/BG-test"]}'

    def fake_run(command, **kwargs):
        calls.append(command)
        if 'download' in command and command[command.index('download') + 1] == 'design-diverse':
            raise setup_boltzgen.subprocess.CalledProcessError(1, command)
        return Result()

    monkeypatch.setattr(setup_boltzgen.subprocess, 'run', fake_run)
    result = setup_boltzgen.setup({'env': 'BG-test', 'cache_dir': str(tmp_path / 'cache'),
                                   'download_models': True, 'prewarm_esmfold2': False,
                                   'download_groups': ['design-diverse', 'folding', 'inverse-fold']})

    downloads = [call for call in calls if 'download' in call]
    assert [call[call.index('download') + 1] for call in downloads] == [
        'design-diverse', 'folding', 'inverse-fold']
    assert result['status'] == 'partial'
    assert result['weights']['downloaded_groups'] == ['folding', 'inverse-fold']
    assert result['weights']['failed_groups'] == ['design-diverse']


def test_manifest_explicit_chain_and_topology_win_over_shortest_chain(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_structures import import_designs
    pdb = write_complex(tmp_path / 'design.pdb')
    manifest = tmp_path / 'input.jsonl'
    manifest.write_text(json.dumps({'target_id': 'target', 'design_id': 'one', 'structure_path': str(pdb),
                                   'peptide_chain': 'B', 'bonds': []}) + '\n')
    records = import_designs('toy', 'bondflow', {'benchmark_dir': str(tmp_path),
                             'design_roots': {'bondflow': {'manifest': str(manifest)}}}, {}, tmp_path / 'out')
    assert records[0]['sequence'] == 'AAAA'
    assert records[0]['peptide_chain'] == 'B'
    assert records[0]['topology_status'] == 'known'


def test_duplicate_manifest_ids_rejected(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_structures import import_designs
    pdb = write_complex(tmp_path / 'design.pdb')
    manifest = tmp_path / 'input.jsonl'
    row = {'target_id': 'target', 'design_id': 'same', 'structure_path': str(pdb)}
    manifest.write_text((json.dumps(row) + '\n') * 2)
    with pytest.raises(ValueError, match='Duplicate'):
        import_designs('toy', 'bondflow', {'benchmark_dir': str(tmp_path),
                       'design_roots': {'bondflow': {'manifest': str(manifest)}}}, {}, tmp_path / 'out')


def test_unknown_topology_is_not_assumed_linear(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_structures import read_peptide
    info = read_peptide(write_complex(tmp_path / 'design.pdb'), 'B')
    assert info['topology_status'] == 'unknown'
    assert info['bonds'] == []


def test_geometry_inference_requires_angles_and_dihedrals(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_structures import read_peptide

    pdb = write_close_terminal_cysteine_peptide(tmp_path / 'design.pdb')
    info = read_peptide(pdb, 'A')

    # Both N1-C4 and SG2-SG3 are in distance range, but their local geometry
    # is collinear and must not be inferred as covalent bonds.
    assert info['bonds'] == []


def test_explicit_topology_sidecar_is_authoritative(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_structures import read_peptide

    pdb = write_close_terminal_cysteine_peptide(tmp_path / 'design.pdb')
    pdb.with_suffix('.topology.json').write_text(json.dumps({'bonds': [
        {'res1': 2, 'atom1': 'SG', 'res2': 3, 'atom2': 'SG', 'type': 'disulfide'},
    ]}))
    info = read_peptide(pdb, 'A')

    # A declared disulfide remains the only declared edge even when terminal
    # atoms happen to be close in the coordinates.
    assert info['bonds'] == [
        {'res1': 2, 'atom1': 'SG', 'res2': 3, 'atom2': 'SG', 'type': 'disulfide'},
    ]


def test_cache_requires_outputs_and_invalidates_on_input_change(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_state import fingerprint, cache_valid, save_state
    src, out, state = tmp_path / 'source', tmp_path / 'out', tmp_path / 'state.json'
    src.write_text('first')
    out.write_text('metric')
    key = fingerprint({'metric': 1}, [src])
    save_state(state, key, [out])
    assert cache_valid(state, key)
    src.write_text('second')
    assert not cache_valid(state, fingerprint({'metric': 1}, [src]))
    out.unlink()
    assert not cache_valid(state, key)


def test_evaluation_only_one_command_and_resume(tmp_path):
    from BondFlow.experiment.model_eval.run_benchmark import run
    path, data = example_config(tmp_path)
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    write_complex(inputs / 'target.pdb')
    design = write_complex(tmp_path / 'design.pdb')
    manifest = tmp_path / 'input.jsonl'
    manifest.write_text(json.dumps({'target_id': 'target', 'design_id': 'd0', 'structure_path': str(design),
                                   'peptide_chain': 'B', 'bonds': []}) + '\n')
    data['run']['stages'] = ['evaluate', 'aggregate']
    data['datasets']['toy']['design_roots'] = {'bondflow': {'manifest': str(manifest)}}
    path.write_text(yaml.safe_dump(data))
    from BondFlow.experiment.model_eval.benchmark_config import load_config
    cfg = load_config(path, repo_root=tmp_path)
    assert run(cfg) == 0
    metrics = tmp_path / 'result/toy/bondflow/design_metrics.csv'
    assert metrics.is_file()
    before = metrics.stat().st_mtime_ns
    assert run(cfg) == 0
    assert metrics.stat().st_mtime_ns == before
    assert (tmp_path / 'result/run_summary.csv').is_file()


def test_failed_generation_sets_failure_exit_and_still_summarizes(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import run_benchmark
    from BondFlow.experiment.model_eval.benchmark_config import load_config
    path, data = example_config(tmp_path)
    (tmp_path / 'inputs').mkdir()
    write_complex(tmp_path / 'inputs/target.pdb')
    def fail(*a, **kw):
        raise RuntimeError('generation exploded')
    monkeypatch.setattr(run_benchmark, 'run_model', fail)
    assert run_benchmark.run(load_config(path, repo_root=tmp_path)) == 1
    assert 'generation exploded' in (tmp_path / 'result/run_status.json').read_text()


def test_model_commands_use_dataset_and_requested_output(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_models import build_command
    cfg = {'env': 'BondFlow', 'num_designs': 3, 'template_cfg': '/repo/template.yaml'}
    cmd = build_command('bondflow', {'benchmark_dir': '/dataset/two'}, cfg, tmp_path, ['2'])
    assert cmd[cmd.index('--input-dir') + 1] == '/dataset/two'
    assert cmd[cmd.index('--output-design-root') + 1] == str(tmp_path / 'designs')
    assert cmd[cmd.index('--gpus') + 1] == 'cuda:2'
    assert cmd[cmd.index('--num-designs') + 1] == '3'


def test_legacy_model_runner_can_leave_manifest_normalization_outside_timing(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import benchmark_models
    benchmark = tmp_path / 'inputs'
    benchmark.mkdir()
    write_complex(benchmark / 'target.pdb')
    monkeypatch.setattr(benchmark_models, 'build_command', lambda *args: ['fake-runner'])
    monkeypatch.setattr(benchmark_models.subprocess, 'run', lambda *args, **kwargs: None)
    monkeypatch.setattr(benchmark_models, 'normalize_legacy',
                        lambda *args: (_ for _ in ()).throw(AssertionError('normalization ran in timed scope')))

    result = benchmark_models.run_model('bondflow', {'benchmark_dir': str(benchmark)},
                                        {'num_designs': 1}, tmp_path / 'output', ['5'],
                                        normalize=False)

    assert result is None


def test_topology_sidecar_rejects_out_of_range_endpoints(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_structures import read_peptide
    pdb = write_complex(tmp_path / 'design.pdb')
    pdb.with_suffix('.topology.json').write_text(json.dumps({'bonds': [
        {'res1': 1, 'atom1': 'N', 'res2': 99, 'atom2': 'C', 'type': 'head_tail'}]}))
    with pytest.raises(ValueError, match='range'):
        read_peptide(pdb, 'B')


def test_relative_tool_and_inference_paths(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_config import load_config
    path, data = example_config(tmp_path)
    data['models']['bondflow'].update(config='inference.yaml', rf_ckpt_override='models/rf.pt')
    data['evaluation'] = {'usalign_path': 'tools/USalign'}
    path.write_text(yaml.safe_dump(data))
    cfg = load_config(path, repo_root=tmp_path)
    assert cfg['evaluation']['usalign_path'] == str(tmp_path / 'tools/USalign')
    assert cfg['models']['bondflow']['config'] == str(tmp_path / 'inference.yaml')
    assert cfg['models']['bondflow']['rf_ckpt_override'] == str(tmp_path / 'models/rf.pt')


def test_scientific_settings_files_invalidate_provenance(tmp_path):
    from BondFlow.experiment.model_eval.run_benchmark import _provenance
    rules = tmp_path / 'link.csv'
    rules.write_text('old')
    cfg = {'evaluation': {'link_csv': str(rules)}}
    old = _provenance(cfg)
    rules.write_text('new')
    assert _provenance(cfg) != old


def test_failed_current_run_does_not_publish_old_metrics(tmp_path):
    from BondFlow.experiment.model_eval import run_benchmark
    from BondFlow.experiment.model_eval.benchmark_config import load_config
    path, data = example_config(tmp_path)
    data['run']['stages'] = ['evaluate', 'aggregate']
    path.write_text(yaml.safe_dump(data))
    old = tmp_path / 'result/toy/bondflow'
    old.mkdir(parents=True)
    (old / 'design_metrics.jsonl').write_text(json.dumps({'status':'ok','novelty_novelty':0.87})+'\n')
    assert run_benchmark.run(load_config(path, repo_root=tmp_path)) == 1
    import csv
    with (tmp_path / 'result/run_summary.csv').open() as f:
        summary = next(csv.DictReader(f))
    assert summary['n_generated'] == '0'
    assert summary['Novelty'] == ''


def test_partial_legacy_generation_emits_failed_records(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_models import normalize_legacy
    refs = tmp_path / 'refs'
    refs.mkdir()
    write_complex(refs / 'target.pdb')
    designs = tmp_path / 'designs/target'
    designs.mkdir(parents=True)
    write_complex(designs / 'design_000_seed2021.pdb')
    records = normalize_legacy('afcycdesign', {'benchmark_dir':str(refs)}, {'num_designs':2}, tmp_path)
    assert len(records) == 2
    assert sum(r['status']=='failed' for r in records) == 1


def test_rfdiffusion_legacy_manifest_selects_generated_binder_chain(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_models import normalize_legacy

    refs = tmp_path / 'refs'
    refs.mkdir()
    write_complex(refs / 'target.pdb')
    design = tmp_path / 'designs/target/design_000_seed1.pdb'
    design.parent.mkdir(parents=True)
    write_complex(design)

    records = normalize_legacy('rfdiffusion_mpnn', {'benchmark_dir': str(refs)},
                               {'num_designs': 1}, tmp_path)

    assert len(records) == 1
    assert records[0]['peptide_chain'] == 'A'
    assert records[0]['sequence'] == 'AA'


def test_highfold_setup_forwards_environment_and_reuses_verified_smoke(tmp_path):
    from BondFlow.experiment.model_eval.setup_benchmark import highfold_command
    root = tmp_path / 'HighFold4'
    root.mkdir()
    (root / 'highfold4_provenance.json').write_text(json.dumps({'supported_topologies':['linear','head_to_tail','disulfide']}))
    cfg = {'metrics':{'self_consistency':{'root':str(root),'python':str(tmp_path/'env/bin/python'),
                                         'model_dir':str(tmp_path/'models')}},
           'resources':{'gpus':[4]},'setup':{'highfold4':{'clone_env':'/base/env','base_source':'/base/af3'}}}
    cmd = highfold_command(cfg)
    assert cmd[cmd.index('--clone-env')+1] == '/base/env'
    assert cmd[cmd.index('--model-dir')+1] == str(tmp_path/'models')
    assert '--smoke' not in cmd
    assert '--skip-assemble' in cmd


def test_database_sidecar_change_invalidates_provenance(tmp_path):
    from BondFlow.experiment.model_eval.run_benchmark import _provenance
    db = tmp_path / 'pdb'
    db.write_bytes(b'data')
    ca = tmp_path / 'pdb_ca'
    ca.write_bytes(b'old')
    cfg = {'metrics': {'novelty': {'pdb_db':str(db), 'binary':'missing_foldseek_for_test'}}}
    before = _provenance(cfg)
    ca.write_bytes(b'different')
    assert _provenance(cfg) != before


def test_peptide_and_complex_novelty_run_and_aggregate_independently(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import run_benchmark
    from BondFlow.experiment.model_eval.benchmark_structures import write_jsonl

    db = tmp_path / 'pdb'
    Path(str(db) + '.dbtype').touch()
    design = write_complex(tmp_path / 'design.pdb')
    record = {'target_id': '6d3x', 'design_id': 'd0', 'model_id': 'bondflow',
              'structure_path': str(design), 'benchmark_path': str(tmp_path / '6d3x.pdb'),
              'peptide_chain': 'B', 'sequence': 'AAAA', 'bonds': [],
              'topology_status': 'known', 'status': 'ok'}
    calls = []

    def fake_search(row, options, output):
        calls.append(options['mode'])
        score = 0.2 if options['mode'] == 'peptide_only' else 0.6
        return {'status': 'ok', 'max_qtm': score, 'novelty': 1 - score,
                'error': '', 'n_hits': 1, 'excluded_hits': 0}

    monkeypatch.setattr(run_benchmark, 'search_novelty', fake_search)
    config = {'metrics': {'existing': [], 'energy': False,
                          'novelty': {'pdb_db': str(db)},
                          'complex_novelty': True, 'self_consistency': False},
              'resources': {'gpus': [0], 'cpu_workers': 2}}
    out = tmp_path / 'results/toy/bondflow'
    out.mkdir(parents=True)
    rows, errors = run_benchmark.evaluate([record], {'cases': {}}, 'bondflow', config, out, {})

    assert not errors
    assert set(calls) == {'peptide_only', 'complex_context'}
    assert rows[0]['novelty_novelty'] == pytest.approx(0.8)
    assert rows[0]['complex_novelty_novelty'] == pytest.approx(0.4)
    write_jsonl(out / 'design_metrics.jsonl', rows)
    write_jsonl(out / 'manifest.jsonl', [record])
    summary = run_benchmark.aggregate(
        tmp_path / 'results', {'run': {'datasets': ['toy'], 'models': ['bondflow']}},
    )[0]

    assert summary['Peptide_Novelty'] == pytest.approx(0.8)
    assert summary['Complex_Peptide_Novelty'] == pytest.approx(0.4)
    assert summary['Peptide_Novelty_n_valid'] == 1
    assert summary['Complex_Peptide_Novelty_n_valid'] == 1


def test_legacy_complex_novelty_is_not_mislabeled_as_peptide_only(tmp_path):
    from BondFlow.experiment.model_eval.run_benchmark import aggregate

    model_out = tmp_path / 'toy' / 'bondflow'
    model_out.mkdir(parents=True)
    (model_out / 'design_metrics.jsonl').write_text(
        json.dumps({'status': 'ok', 'novelty_novelty': 0.87, 'novelty_status': 'ok'}) + '\n'
    )

    summary = aggregate(tmp_path, {'run': {'datasets': ['toy'], 'models': ['bondflow']}})[0]

    assert summary['Novelty'] == pytest.approx(0.87)
    assert summary['Complex_Peptide_Novelty'] == pytest.approx(0.87)
    assert summary['Complex_Peptide_Novelty_n_valid'] == 1
    assert summary['Peptide_Novelty'] is None
    assert summary['Peptide_Novelty_n_valid'] == 0


@pytest.mark.parametrize(('geometry', 'expected_closure'), [('0', 'failed'), ('1', 'passed')])
def test_generated_design_uses_shared_geometry_despite_model_closure_failure(
    tmp_path, monkeypatch, geometry, expected_closure,
):
    import csv
    from BondFlow.experiment.model_eval import highfold4, run_benchmark
    from BondFlow.experiment.model_eval.run_benchmark import aggregate, evaluate
    reference_dir = tmp_path / 'references'
    reference_dir.mkdir()
    write_complex(reference_dir / 'target.pdb')
    design = write_complex(tmp_path / 'design.pdb')
    record = {'target_id': 'target', 'design_id': 'd0', 'structure_path': str(design),
              'peptide_chain': 'B', 'sequence': 'AAAA', 'bonds': [], 'topology_status': 'known',
              'status': 'ok', 'closure_status': 'failed', 'closure_error': 'model-specific failure',
              'closure_distances': [1.39], 'chemical_closure_validated': False,
              'error': 'closure_bond_out_of_range'}
    db = tmp_path / 'pdb'
    db.with_suffix('.dbtype').touch()
    config = {'metrics': {'existing': ['tm', 'bond', 'composition'], 'energy': False,
                          'novelty': {'pdb_db': str(db)}, 'self_consistency': {'root': '/unused'}},
              'resources': {'gpus': [0], 'cpu_workers': 1}}
    out = tmp_path / 'result'
    out.mkdir()
    existing = out / 'existing.csv'
    with existing.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['Design_Path', 'TMscore_DesignNorm',
                                  'TMscore_RefNorm', 'TMscore_Mean', 'Bond_Eval_Error', 'Cyclization_Success'])
        writer.writeheader()
        writer.writerow({'Design_Path': str(design), 'TMscore_DesignNorm': 0.8,
                         'TMscore_RefNorm': 0.7, 'TMscore_Mean': 0.75, 'Bond_Eval_Error': '',
                         'Cyclization_Success': geometry})
    monkeypatch.setattr(run_benchmark, 'run_existing', lambda *args: existing)
    novelty_calls, refold_calls = [], []
    monkeypatch.setattr(run_benchmark, 'search_novelty', lambda row, *args: (
        novelty_calls.append(row['model_chemical_closure_validated']) or
        {'status': 'ok', 'novelty': 0.6, 'max_qtm': 0.4, 'error': ''}))
    monkeypatch.setattr(highfold4, 'refold_design', lambda row, *args, **kwargs: (
        refold_calls.append(row['model_chemical_closure_validated']) or
        {'refold_status': 'ok', 'scRMSD': 1.2, 'PLDDT': 90.0, 'refold_error': ''}))
    rows, errors = evaluate([record], {'benchmark_dir': str(reference_dir)}, 'apcyc', config, out, {})
    assert errors == []
    assert rows[0]['status'] == 'ok'
    assert rows[0]['closure_status'] == expected_closure
    assert rows[0]['model_closure_status'] == 'failed'
    assert rows[0]['model_closure_error'] == 'model-specific failure'
    assert rows[0]['model_closure_distances'] == [1.39]
    assert float(rows[0]['TMscore_Mean']) == 0.75
    assert rows[0]['novelty_novelty'] == 0.6
    assert rows[0]['scRMSD'] == 1.2
    assert novelty_calls == refold_calls == [False]

    model_out = out / 'toy' / 'apcyc'
    model_out.mkdir(parents=True)
    (model_out / 'design_metrics.jsonl').write_text(json.dumps(rows[0]) + '\n')
    summary = aggregate(out, {'run': {'datasets': ['toy'], 'models': ['apcyc']}})[0]
    assert summary['n_generated'] == 1
    assert summary['n_generation_failed'] == 0
    assert summary['closure_n_' + expected_closure] == 1
    assert summary['model_closure_n_failed'] == 1
    assert summary['Cyclization_Success'] == float(geometry)


def test_complex_refold_metrics_are_dispatched_and_aggregated_separately(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import highfold4
    from BondFlow.experiment.model_eval.run_benchmark import aggregate, evaluate
    reference_dir = tmp_path / 'references'
    reference_dir.mkdir()
    design = write_complex(tmp_path / 'complex_design.pdb')
    record = {'target_id':'target', 'design_id':'complex_design', 'structure_path':str(design),
              'peptide_chain':'B', 'sequence':'AAAA', 'bonds':[], 'topology_status':'known',
              'status':'ok'}
    config = {'metrics': {'existing': [], 'energy': False, 'novelty': False,
                          'self_consistency': False, 'complex_self_consistency': {'num_recycles':1}},
              'resources': {'gpus':[0], 'cpu_workers':1}}
    monkeypatch.setattr(highfold4, 'complex_refold_design', lambda row, options, out, gpu: {
        'complex_scRMSD':2.5, 'complex_PLDDT':81.0, 'complex_refold_status':'ok',
        'complex_refold_error':'', 'complex_refolded_path':None})
    out = tmp_path / 'result'
    rows, errors = evaluate([record], {'benchmark_dir':str(reference_dir)}, 'bondflow',
                            config, out, {})
    assert errors == []
    assert rows[0]['complex_scRMSD'] == 2.5
    assert rows[0]['complex_PLDDT'] == 81.0
    assert rows[0]['complex_refold_status'] == 'ok'

    model_out = out / 'toy' / 'bondflow'
    model_out.mkdir(parents=True)
    (model_out / 'design_metrics.jsonl').write_text(json.dumps(rows[0]) + '\n')
    summary = aggregate(out, {'run': {'datasets':['toy'], 'models':['bondflow']}})[0]
    assert summary['complex_scRMSD'] == 2.5
    assert summary['complex_scRMSD_n_valid'] == 1
    assert summary['complex_PLDDT'] == 81.0
    assert summary['complex_refold_n_ok'] == 1


def test_aggregate_reports_topology_specific_highfold_rmsd_pass_rates(tmp_path):
    from BondFlow.experiment.model_eval.run_benchmark import aggregate

    out = tmp_path / 'result' / 'toy' / 'bondflow'
    out.mkdir(parents=True)
    records = [
        # Linear uses the requested 3 A threshold.
        {'status': 'ok', 'topology_type': 'linear', 'declared_topology_type': 'linear',
         'bonds': [], 'scRMSD': 2.9},
        # Head-to-tail uses the stricter 1 A threshold.
        {'status': 'ok', 'topology_type': 'head_tail', 'declared_topology_type': 'head_tail',
         'bonds': [{'type': 'head_tail', 'atom1': 'N', 'atom2': 'C'}], 'scRMSD': 0.9},
        # Disulfide uses the 2 A threshold: one pass and one fail.
        {'status': 'ok', 'topology_type': 'disulfide', 'declared_topology_type': 'disulfide',
         'bonds': [{'type': 'disulfide', 'atom1': 'SG', 'atom2': 'SG'}], 'scRMSD': 1.9},
        {'status': 'ok', 'topology_type': 'disulfide', 'declared_topology_type': 'disulfide',
         'bonds': [{'type': 'disulfide', 'atom1': 'SG', 'atom2': 'SG'}], 'scRMSD': 2.1},
        # An unsupported declared bond must not be reclassified as linear.
        {'status': 'ok', 'topology_type': 'linear', 'declared_topology_type': 'isopeptide',
         'bonds': [{'type': 'isopeptide', 'atom1': 'NZ', 'atom2': 'CD'}], 'scRMSD': 0.1},
    ]
    (out / 'design_metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))

    summary = aggregate(tmp_path / 'result', {'run': {'datasets': ['toy'], 'models': ['bondflow']}})[0]

    assert summary['HF4_scRMSD_Passed_n'] == 3
    assert summary['HF4_scRMSD_Supported_n'] == 4
    assert summary['HF4_scRMSD_Valid_n'] == 4
    assert summary['HF4_scRMSD_Pass_Rate_Micro'] == pytest.approx(0.75)
    assert summary['HF4_scRMSD_Pass_Rate_Macro'] == pytest.approx((1 + 1 + 0.5) / 3)
    assert summary['HF4_scRMSD_Pass_Rate_linear'] == pytest.approx(1.0)
    assert summary['HF4_scRMSD_Pass_Rate_head_tail'] == pytest.approx(1.0)
    assert summary['HF4_scRMSD_Pass_Rate_disulfide'] == pytest.approx(0.5)
    assert summary['HF4_scRMSD_Supported_n_isopeptide'] == 0


def test_independent_metrics_run_concurrently_with_one_highfold_worker_per_gpu(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from BondFlow.experiment.model_eval import benchmark_cpu_pool, highfold4, run_benchmark
    from BondFlow.experiment.model_eval.benchmark_state import atomic_json

    records = []
    for i in range(4):
        structure = tmp_path / f'design_{i}.pdb'
        structure.write_text(f'design {i}')
        records.append({'target_id': 'target', 'design_id': f'd{i}', 'structure_path': str(structure),
                        'peptide_chain': 'B', 'sequence': 'AAAA', 'bonds': [],
                        'topology_status': 'known', 'status': 'ok'})

    cross_metric_barrier = threading.Barrier(3)
    novelty_barrier = threading.Barrier(2)
    next_gpu_job_started = threading.Event()
    counter_lock = threading.Lock()
    active = {'novelty': 0, 'refold': 0, 'max_novelty': 0, 'max_refold': 0}
    active_by_gpu = {}
    max_by_gpu = {}
    assigned_gpus = []
    existing_workers = []

    def enter(name):
        with counter_lock:
            active[name] += 1
            active[f'max_{name}'] = max(active[f'max_{name}'], active[name])

    def leave(name):
        with counter_lock:
            active[name] -= 1

    def novelty(row, options, output_dir):
        enter('novelty')
        try:
            if row['design_id'] in {'d0', 'd1'}:
                novelty_barrier.wait(timeout=5)
            if row['design_id'] == 'd0':
                cross_metric_barrier.wait(timeout=5)
            return {'status': 'ok', 'novelty': 0.5, 'max_qtm': 0.5, 'error': ''}
        finally:
            leave('novelty')

    def existing(manifest, dataset, model_id, config, output):
        workers = config['resources']['cpu_workers']
        existing_workers.append(workers)
        jobs = {'geometry': [benchmark_cpu_pool.CPUJob('score', cross_metric_barrier.wait, (5,))],
                'novelty': [
                    benchmark_cpu_pool.CPUJob(item['receipt'], novelty,
                                             (item['record'], item['options'], item['directory']),
                                             slots=item['options']['threads'])
                    for item in config['_benchmark_novelty_jobs']
                ]}

        def completed(kind, key, future):
            result = future.result()
            if kind == 'novelty':
                atomic_json(key, result)

        benchmark_cpu_pool.run_cpu_pool(jobs, workers, workers, completed)

    def refold(row, options, output_dir, gpu):
        enter('refold')
        with counter_lock:
            assigned_gpus.append(gpu)
            active_by_gpu[gpu] = active_by_gpu.get(gpu, 0) + 1
            max_by_gpu[gpu] = max(max_by_gpu.get(gpu, 0), active_by_gpu[gpu])
        try:
            if row['design_id'] == 'd0':
                cross_metric_barrier.wait(timeout=5)
                if not next_gpu_job_started.wait(timeout=5):
                    raise RuntimeError('Idle GPU did not take the next job')
            elif row['design_id'] == 'd2':
                next_gpu_job_started.set()
            return {'refold_status': 'ok', 'scRMSD': 1.0, 'PLDDT': 90.0,
                    'refold_error': '', 'refolded_path': None}
        finally:
            with counter_lock:
                active_by_gpu[gpu] -= 1
            leave('refold')

    monkeypatch.setattr(run_benchmark, 'run_existing', existing)
    monkeypatch.setattr(run_benchmark, 'search_novelty', novelty)
    monkeypatch.setattr(highfold4, 'refold_design', refold)
    monkeypatch.setattr(benchmark_cpu_pool, 'ProcessPoolExecutor', ThreadPoolExecutor)
    config = {'metrics': {'existing': ['bond'], 'energy': False,
                          'novelty': {'threads': 1}, 'self_consistency': {},
                          'complex_self_consistency': False},
              'resources': {'gpus': [5, 'cuda:5', 6], 'cpu_workers': 8}}

    rows, errors = run_benchmark.evaluate(records, {'benchmark_dir': str(tmp_path)},
                                          'bondflow', config, tmp_path / 'out', {})

    assert errors == []
    assert cross_metric_barrier.broken is False
    assert active['max_novelty'] >= 2
    assert existing_workers == [config['resources']['cpu_workers']]
    assert active['max_refold'] == 2
    assert set(assigned_gpus) == {'5', '6'}
    assert max_by_gpu == {'5': 1, '6': 1}
    assert all(row['novelty_novelty'] == 0.5 and row['PLDDT'] == 90.0 for row in rows)


def test_metric_failures_do_not_cancel_other_evaluation_jobs(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import highfold4, run_benchmark

    structure = tmp_path / 'design.pdb'
    structure.write_text('design')
    record = {'target_id': 'target', 'design_id': 'd0', 'structure_path': str(structure),
              'peptide_chain': 'B', 'sequence': 'AAAA', 'bonds': [],
              'topology_status': 'known', 'status': 'ok'}

    def fail_existing(*args):
        raise RuntimeError('CPU evaluator failed')

    def fail_novelty(*args):
        raise RuntimeError('Foldseek failed')

    monkeypatch.setattr(run_benchmark, 'run_existing', fail_existing)
    monkeypatch.setattr(run_benchmark, 'search_novelty', fail_novelty)
    monkeypatch.setattr(highfold4, 'refold_design', lambda *args, **kwargs: {
        'refold_status': 'ok', 'scRMSD': 1.0, 'PLDDT': 90.0,
        'refold_error': '', 'refolded_path': None,
    })
    config = {'metrics': {'existing': ['bond'], 'energy': False, 'novelty': {},
                          'self_consistency': {}, 'complex_self_consistency': False},
              'resources': {'gpus': [5], 'cpu_workers': 1}}

    rows, errors = run_benchmark.evaluate([record], {'benchmark_dir': str(tmp_path)},
                                          'bondflow', config, tmp_path / 'out', {})

    assert rows[0]['existing_status'] == 'error'
    assert rows[0]['novelty_status'] == 'error'
    assert rows[0]['refold_status'] == 'ok'
    assert rows[0]['PLDDT'] == 90.0
    assert any('CPU evaluator failed' in error for error in errors)
    assert any('d0/novelty' in error and 'Foldseek failed' in error for error in errors)


def test_run_keeps_closure_failure_as_generated_result(tmp_path, monkeypatch):
    import csv
    from BondFlow.experiment.model_eval import run_benchmark
    from BondFlow.experiment.model_eval.benchmark_config import load_config
    path, data = example_config(tmp_path)
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    write_complex(inputs / 'target.pdb')
    design = write_complex(tmp_path / 'failed_closure_design.pdb')
    data['run'].update(models=['apcyc'], stages=['generate', 'aggregate'])
    data['models'] = {'apcyc': {'mode': 'bundle'}}
    path.write_text(yaml.safe_dump(data))
    row = {'target_id': 'target', 'design_id': 'd0', 'structure_path': str(design),
           'peptide_chain': 'B', 'sequence': 'AAAA', 'bonds': [], 'topology_status': 'known',
           'status': 'ok', 'closure_status': 'failed', 'closure_error': 'closure_bond_out_of_range',
           'chemical_closure_validated': False}
    monkeypatch.setattr(run_benchmark, 'run_model', lambda *args, **kwargs: [row])
    config = load_config(path, repo_root=tmp_path)
    assert run_benchmark.run(config) == 0
    statuses = json.loads((tmp_path / 'result/run_status.json').read_text())
    assert statuses[0]['status'] == 'ok'
    with (tmp_path / 'result/run_summary.csv').open() as handle:
        summary = next(csv.DictReader(handle))
    assert summary['n_generated'] == '1'
    assert summary['n_generation_failed'] == '0'
    assert summary['closure_n_not_run'] == '1'
    assert summary['model_closure_n_failed'] == '1'
