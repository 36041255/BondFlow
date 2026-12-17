from pathlib import Path
import sys


def _atom_line(serial, atom, resname, chain, resseq, x, y, z):
    element = atom.strip()[0]
    return (
        f"ATOM  {serial:5d} {atom:^4s} {resname:>3s} {chain}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {element:>2s}\n"
    )


def _write_two_chain_fixture(path: Path) -> None:
    lines = [
        _atom_line(1, "CA", "ALA", "A", 1, 0.0, 0.0, 0.0),
        _atom_line(2, "CA", "ALA", "A", 2, 3.0, 0.0, 0.0),
        _atom_line(3, "CA", "ALA", "A", 3, 30.0, 0.0, 0.0),
        "TER\n",
        _atom_line(4, "CA", "GLY", "B", 1, 0.5, 0.0, 0.0),
        _atom_line(5, "CA", "GLY", "B", 2, 3.5, 0.0, 0.0),
        "TER\n",
        "END\n",
    ]
    path.write_text("".join(lines), encoding="utf-8")


def test_extract_case_info_uses_shortest_chain_and_contact_hotspots(tmp_path):
    from BondFlow.experiment.model_eval.apcyc.design_cyclic_peptides_apcyc import (
        _extract_case_info,
    )

    pdb_path = tmp_path / "toy_complex.pdb"
    _write_two_chain_fixture(pdb_path)

    case = _extract_case_info(
        pdb_path,
        chain_select_ratio=0.25,
        hotspot_max_total=2,
        contact_dist=1.0,
        min_chain_contacts=1.0,
    )

    assert case.pdb_id == "toy_complex"
    assert case.ligand_chain == "B"
    assert case.ligand_length == 2
    assert case.target_chains == ("A",)
    assert case.hotspot_tokens == ("A1", "A2")


def test_build_apcyc_commands_pin_ligand_length_and_pocket_inputs():
    from BondFlow.experiment.model_eval.apcyc.design_cyclic_peptides_apcyc import (
        CaseInfo,
        _build_apcyc_commands,
    )

    case = CaseInfo(
        pdb_id="toy_complex",
        pdb_path="/bench/toy_complex.pdb",
        ligand_chain="B",
        ligand_length=2,
        target_chains=("A",),
        hotspot_tokens=("A1", "A2"),
    )

    detect_cmd, run_cmd = _build_apcyc_commands(
        case=case,
        apcyc_root=Path("/opt/APCyc"),
        ckpt=Path("/opt/APCyc/checkpoints/codesign.ckpt"),
        pocket_json=Path("/tmp/pocket.json"),
        raw_out_dir=Path("/tmp/raw"),
        gpu_id="2",
        num_designs=8,
        conda_env="APCyc",
    )

    assert detect_cmd[:5] == ["conda", "run", "--no-capture-output", "-n", "APCyc"]
    assert detect_cmd[5:9] == ["python", "-m", "api.detect_pocket", "--pdb"]
    assert "--target_chains" in detect_cmd
    assert detect_cmd[detect_cmd.index("--target_chains") + 1] == "A"
    assert "--ligand_chains" in detect_cmd
    assert detect_cmd[detect_cmd.index("--ligand_chains") + 1] == "B"

    assert run_cmd[:5] == ["conda", "run", "--no-capture-output", "-n", "APCyc"]
    assert run_cmd[5:9] == ["python", "-m", "api.run", "--mode"]
    assert run_cmd[run_cmd.index("--length_min") + 1] == "2"
    assert run_cmd[run_cmd.index("--length_max") + 1] == "3"
    assert run_cmd[run_cmd.index("--n_samples") + 1] == "8"
    assert run_cmd[run_cmd.index("--ckpt") + 1] == "/opt/APCyc/checkpoints/codesign.ckpt"


def test_copy_apcyc_designs_normalizes_output_names(tmp_path):
    from BondFlow.experiment.model_eval.apcyc.design_cyclic_peptides_apcyc import (
        _copy_apcyc_designs,
    )

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "toy_complex_0.pdb").write_text("MODEL 0\nEND\n", encoding="utf-8")
    (raw_dir / "toy_complex_1.pdb").write_text("MODEL 1\nEND\n", encoding="utf-8")
    (raw_dir / "summary.jsonl").write_text("{}\n", encoding="utf-8")

    case_dir = tmp_path / "normalized" / "toy_complex"
    rows = _copy_apcyc_designs(raw_dir, case_dir, seed_base=10, max_designs=2)

    output_names = [Path(row["output_pdb"]).name for row in rows]
    assert output_names == ["design_000_seed10.pdb", "design_001_seed11.pdb"]
    assert (case_dir / "design_000_seed10.pdb").read_text(encoding="utf-8") == "MODEL 0\nEND\n"
    assert (case_dir / "design_001_seed11.pdb").read_text(encoding="utf-8") == "MODEL 1\nEND\n"
    assert all(row["status"] == "ok" for row in rows)


def test_evaluator_accepts_apcyc_eval_source_and_uses_shortest_chain(tmp_path):
    analysis_dir = Path(__file__).resolve().parents[1] / "experiment" / "analysis"
    sys.path.insert(0, str(analysis_dir))
    from BondFlow.experiment.analysis import evaluate_benchmark_designs as eval_mod

    pdb_path = tmp_path / "apcyc_design.pdb"
    _write_two_chain_fixture(pdb_path)

    assert "apcyc" in eval_mod.EVAL_SOURCES
    assert eval_mod._pick_ligand_chain(str(pdb_path), eval_source="apcyc") == ("B", 2)


def _modern_fixture(path):
    serial, lines = 0, []
    for chain, count, start in [('A', 5, 40), ('C', 3, 7), ('B', 4, 101)]:
        for k in range(count):
            for atom, dx in [('N', -1.0), ('CA', 0), ('C', 1.0), ('O', 1.5)]:
                serial += 1
                lines.append(_atom_line(serial, atom, 'ALA', chain, start + k,
                                        k * 2.0 + dx, 0 if chain != 'C' else 1, (k % 2) * 1.0))
        lines.append('TER\n')
    path.write_text(''.join(lines) + 'END\n')
    return path


def test_bundle_manifest_maps_author_numbering_and_multiple_receptor_chains(tmp_path):
    import json
    from BondFlow.experiment.model_eval.apcyc import adapter
    bench = tmp_path / 'bench'
    bench.mkdir()
    pdb = _modern_fixture(bench / 'toy.pdb')
    dataset = {'benchmark_dir': str(bench), 'cases': {'toy': {
        'peptide_chain': 'B', 'receptor_chains': ['A', 'C']}}}
    records = adapter.prepare_inputs(dataset, tmp_path / 'prepared', pocket_distance=10)
    assert len(records) == 1
    row = records[0]
    assert row['peptide_length'] == 4
    assert row['receptor_chain'] == 'R'
    pocket = json.loads(Path(row['pocket_json']).read_text())
    assert pocket == [['R', [i, ' ']] for i in range(1, 9)]
    mapping = json.loads(Path(row['mapping_json']).read_text())
    assert mapping['receptor_residues'][0]['source_residue_number'] == 40
    assert mapping['receptor_residues'][5]['source_chain'] == 'C'
    assert mapping['reference_sha256']
    assert mapping['reference_pdb'] == str(pdb)


def test_bundle_omits_incomplete_receptor_residue_outside_pocket(tmp_path):
    import json
    from BondFlow.experiment.model_eval.apcyc import adapter

    pdb = _modern_fixture(tmp_path / 'toy.pdb')
    lines = pdb.read_text().splitlines(keepends=True)
    atom = next(line for line in lines if line.startswith('ATOM') and line[21] == 'A')
    distant = atom[:22] + '  99' + atom[26:30] + '  50.000' + atom[38:]
    lines.insert(next(i for i, line in enumerate(lines) if line.startswith('TER')), distant)
    pdb.write_text(''.join(lines))
    dataset = {'benchmark_dir': str(tmp_path),
               'cases': {'toy': {'peptide_chain': 'B', 'receptor_chains': ['A', 'C']}}}
    row, = adapter.prepare_inputs(dataset, tmp_path / 'prepared', pocket_distance=10)
    mapping = json.loads(Path(row['mapping_json']).read_text())
    assert [r['source_residue_number'] for r in mapping['omitted_receptor_residues']] == [99]
    assert len(mapping['receptor_residues']) == 8


def test_bundle_topology_uses_peptide_local_one_based_atom_endpoints():
    import pytest
    from BondFlow.experiment.model_eval.apcyc.adapter import canonical_bonds
    assert canonical_bonds({'sequence': 'AAAA', 'type_hat': 'HT', 'pair_hat': [0, 3],
                            'pair_index_base': 0}) == [
        {'res1': 1, 'atom1': 'N', 'res2': 4, 'atom2': 'C', 'type': 'head_tail'}]
    assert canonical_bonds({'sequence': 'CAAC', 'type_hat': 'SS', 'pair_hat': [0, 3],
                            'pair_index_base': 0})[0]['type'] == 'disulfide'
    assert canonical_bonds({'sequence': 'DAAK', 'type_hat': 'ISO', 'pair_hat': [0, 3],
                            'pair_index_base': 0}) == [
        {'res1': 4, 'atom1': 'NZ', 'res2': 1, 'atom2': 'CG', 'type': 'isopeptide'}]
    with pytest.raises(ValueError, match='Cys'):
        canonical_bonds({'sequence': 'AAAA', 'type_hat': 'SS', 'pair_hat': [0, 3], 'pair_index_base': 0})
    with pytest.raises(ValueError, match='zero'):
        canonical_bonds({'sequence': 'AAAA', 'type_hat': 'HT', 'pair_hat': [1, 4], 'pair_index_base': 1})


def test_bundle_missing_weight_returns_explicit_gated_failure_and_manifest(tmp_path):
    import json
    from BondFlow.experiment.model_eval.apcyc.adapter import run
    bench = tmp_path / 'bench'
    bench.mkdir()
    _modern_fixture(bench / 'toy.pdb')
    out = tmp_path / 'out'
    rows = run({'bundle': str(tmp_path / 'missing.pt'), 'num_designs': 2},
               {'benchmark_dir': str(bench), 'peptide_chain': 'B'}, out, gpu='cpu')
    assert len(rows) == 2
    assert all(r['status'] == 'failed' and r['availability_status'] == 'gated_weights_missing' for r in rows)
    assert all('huggingface.co/qiaoqian0214/APCyc' in r['error'] for r in rows)
    assert len([json.loads(s) for s in (out / 'manifest.jsonl').read_text().splitlines()]) == 2


def test_bundle_command_controls_count_seed_config_and_device(tmp_path):
    from BondFlow.experiment.model_eval.apcyc.adapter import build_sample_command
    command, env = build_sample_command(
        {'root': str(tmp_path), 'bundle': '/assets/model.pt', 'env': 'APCyc',
         'num_designs': 8, 'seed': 321}, Path('/inputs/manifest.jsonl'), Path('/out/raw'), '4')
    assert command[:5] == ['conda', 'run', '--no-capture-output', '-n', 'APCyc']
    assert command[5:8] == ['python', '-m', 'apcyc.sample']
    assert command[command.index('--num-samples') + 1] == '8'
    assert command[command.index('--seed') + 1] == '321'
    assert command[command.index('--device') + 1] == 'cuda:0'
    assert env['CUDA_VISIBLE_DEVICES'] == '4'
    assert env['PYTHONNOUSERSITE'] == '1'
    assert '--config' in command


def test_raw_prediction_cannot_be_reported_as_validated_cycle(tmp_path):
    from BondFlow.experiment.model_eval.apcyc.adapter import canonical_record
    pdb = _modern_fixture(tmp_path / 'raw.pdb')
    row = {'sample_id': 'toy', 'sample_idx': 1, 'seed': 42, 'sequence': 'AAAA',
           'pdb': str(pdb), 'peptide_chain': 'B', 'pair_index_base': 0,
           'pair_hat': [0, 3], 'type_hat': 'HT', 'structure_status': 'raw_prediction_not_relaxed'}
    record = canonical_record(row, {'reference_pdb': str(pdb)}, tmp_path / 'out')
    assert record['status'] == 'ok'
    assert record['structure_status'] == 'raw_prediction_not_relaxed'
    assert record['chemical_closure_validated'] is False
    assert record['closure_status'] == 'not_run'
    assert record['topology_status'] == 'known'
    assert 'closure' in record['error'].lower()
    assert 'configure CPSea' not in record['error']


def test_invalid_predicted_topology_keeps_generated_structure_as_result(tmp_path):
    from BondFlow.experiment.model_eval.apcyc.adapter import canonical_record
    pdb = _modern_fixture(tmp_path / 'raw.pdb')
    row = {'sample_id': 'toy', 'sample_idx': 1, 'seed': 42, 'sequence': 'AAAA',
           'pdb': str(pdb), 'peptide_chain': 'B', 'pair_index_base': 0,
           'pair_hat': [0, 3], 'type_hat': 'SS', 'structure_status': 'raw_prediction_not_relaxed'}
    record = canonical_record(row, {'reference_pdb': str(pdb)}, tmp_path / 'out')
    assert record['status'] == 'ok'
    assert record['structure_path'] == str(pdb.resolve())
    assert record['sequence'] == 'AAAA'
    assert record['bonds'] == []
    assert record['topology_status'] == 'invalid'
    assert record['closure_status'] == 'not_run'
    assert record['chemical_closure_validated'] is False
    assert 'Cys' in record['error']


def test_setup_missing_bundle_reports_known_gate_without_network(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval.apcyc import setup as setup_mod
    def forbidden(*args, **kwargs):
        raise AssertionError('preflight must not download weights or invoke login')
    monkeypatch.setattr(setup_mod.subprocess, 'run', forbidden)
    status = setup_mod.preflight({'root': str(tmp_path), 'env': 'missing-env',
                                  'bundle': str(tmp_path / 'missing.pt')})
    assert status['weights']['status'] == 'gated_weights_missing'
    assert status['weights']['revision'] == 'df2e74adadd171cb9a751d021e8b958ea6538c77'
    assert 'HF_TOKEN' in status['weights']['action']


def _preflight_fixture(tmp_path):
    import json
    from BondFlow.experiment.model_eval.apcyc import setup as setup_mod
    root = tmp_path / 'APCyc'
    (root / 'apcyc').mkdir(parents=True)
    source = root / 'apcyc/sample.py'
    source.write_text('# pinned source\n')
    (root / 'source_provenance.json').write_text(json.dumps({
        'repo': setup_mod.SOURCE_REPO, 'revision': setup_mod.SOURCE_REVISION,
        'files': {'apcyc/sample.py': setup_mod.sha256(source)}}))
    bundle = root / 'bundle.pt'
    bundle.write_bytes(b'authorized-local-bundle')
    closure = tmp_path / 'Relax'
    closure.mkdir()
    (closure / 'base_model.py').write_text('# closure source\n')
    (closure / 'residue.xml').write_text('<ForceField/>\n')
    return {'root': str(root), 'bundle': str(bundle), 'python': sys.executable,
            'cpsea_relax_dir': str(closure)}


def test_preflight_recognizes_complete_local_runtime_without_network(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval.apcyc import setup as setup_mod
    config = _preflight_fixture(tmp_path)
    calls = []
    def verify(config, root):
        calls.append((config, root))
        return {'status': 'verified', 'versions': {'python': '3.12'}}, {'status': 'verified'}
    monkeypatch.setattr(setup_mod, 'verify_runtime', verify)
    monkeypatch.setattr(setup_mod.urllib.request, 'urlopen', lambda *a, **k: (_ for _ in ()).throw(AssertionError('no network')))
    status = setup_mod.preflight(config)
    assert status['ready'] is True
    assert status['environment']['status'] == status['closure']['status'] == 'verified'
    assert status['environment']['python'] == str(Path(sys.executable).resolve())
    assert status['weights']['filename'] == 'bundle.pt'
    assert len(calls) == 1
    assert not (Path(config['root']) / 'deployment.json').exists()


def test_existing_local_base_bundle_is_reused_without_gated_download(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval.apcyc import setup as setup_mod
    root = tmp_path / 'APCyc'
    bundle = root / 'weights/apcyc-base.pt'
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b'validated local bundle')
    monkeypatch.setattr(setup_mod.subprocess, 'run', lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('an existing local bundle must not trigger an HF request')))
    result = setup_mod.download_bundle({'root': str(root), 'bundle': str(bundle)}, root)
    assert result['status'] == 'already_present'
    assert result['filename'] == 'weights/apcyc-base.pt'
    assert result['sha256'] == setup_mod.sha256(bundle)


def test_preflight_rechecks_runtime_instead_of_trusting_deployment_marker(tmp_path, monkeypatch):
    import json
    from BondFlow.experiment.model_eval.apcyc import setup as setup_mod
    config = _preflight_fixture(tmp_path)
    (Path(config['root']) / 'deployment.json').write_text(json.dumps({'ready': True}))
    monkeypatch.setattr(setup_mod, 'verify_runtime', lambda *a: (
        {'status': 'failed', 'error_class': 'CalledProcessError'}, {'status': 'verified'}))
    status = setup_mod.preflight(config)
    assert status['ready'] is False
    assert status['environment']['status'] == 'failed'


def test_preflight_rejects_modified_source_or_missing_forcefield_before_runtime(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval.apcyc import setup as setup_mod
    config = _preflight_fixture(tmp_path)
    def forbidden(*args):
        raise AssertionError('incomplete local assets must not trigger runtime verification')
    monkeypatch.setattr(setup_mod, 'verify_runtime', forbidden)
    (Path(config['root']) / 'apcyc/sample.py').write_text('# changed\n')
    assert setup_mod.preflight(config)['ready'] is False
    config = _preflight_fixture(tmp_path / 'missing-xml')
    (Path(config['cpsea_relax_dir']) / 'residue.xml').unlink()
    assert setup_mod.preflight(config)['ready'] is False


def test_cpsea_compatibility_patch_keeps_requested_peptide_chain_mobile(tmp_path):
    from BondFlow.experiment.model_eval.apcyc.setup import patch_cpsea_chain
    path = tmp_path / 'base_model.py'
    upstream = """class ForceFieldMinimizer:
    def __init__(self, tolerance=2.39*unit.kilocalories_per_mole, platform='CPU'):
        self.platform = platform
    def minimize(self, chain):
        if chain.id == 'L': continue
"""
    path.write_text(upstream)
    patch = patch_cpsea_chain(path)
    result = path.read_text()
    assert "ligand_chain='L'" in result
    assert 'self.ligand_chain = ligand_chain' in result
    assert 'chain.id == self.ligand_chain' in result
    assert patch['upstream_sha256'] != patch['patched_sha256']
    assert path.with_suffix('.py.upstream').read_text() == upstream
    assert patch_cpsea_chain(path)['patched_sha256'] == patch['patched_sha256']


def test_bundle_runner_executes_sampling_and_validated_postprocess(tmp_path, monkeypatch):
    import json
    import shutil
    from BondFlow.experiment.model_eval.apcyc import adapter
    bench = tmp_path / 'bench'
    bench.mkdir()
    _modern_fixture(bench / 'toy.pdb')
    bundle = tmp_path / 'generator.pt'
    bundle.write_bytes(b'tensor-checkpoint-fixture')
    seen = []
    def external(command, root, env, logfile, timeout):
        seen.append(command)
        output = Path(command[command.index('--out-dir') + 1])
        output.mkdir(parents=True)
        if 'apcyc.sample' in command:
            fixture = _modern_fixture(tmp_path / 'generated.pdb')
            # Model output uses R/L; restore-original-chain code must reverse it.
            text = fixture.read_text().replace(' A ', ' R ').replace(' B ', ' L ')
            (output / 'toy_gen_01.pdb').write_text(text)
            row = {'sample_id': 'toy', 'sample_idx': 1, 'seed': 99, 'sequence': 'AAAA',
                   'pdb': 'toy_gen_01.pdb', 'peptide_chain': 'L', 'receptor_chain': 'R',
                   'pair_hat': [0, 3], 'pair_index_base': 0, 'type_hat': 'HT',
                   'structure_status': 'raw_prediction_not_relaxed'}
            (output / 'predictions.jsonl').write_text(json.dumps(row) + '\n')
            (output / 'run.json').write_text('{}')
        else:
            manifest = Path(command[command.index('--predictions') + 1])
            row = json.loads(manifest.read_text())
            shutil.copy2(manifest.parent / row['pdb'], output / row['pdb'])
            row.update(structure_status='relaxed_and_validated', chemical_closure_validated=True)
            (output / 'predictions.jsonl').write_text(json.dumps(row) + '\n')
            (output / 'status.json').write_text(json.dumps({'records': [{'pdb': row['pdb'], 'status': 'relaxed_and_validated'}]}))
    monkeypatch.setattr(adapter, '_run_command', external)
    out = tmp_path / 'out'
    rows = adapter.run({'bundle': str(bundle), 'num_designs': 1, 'root': str(tmp_path),
                        'relax_python': '/env/python', 'cpsea_root': '/cpsea'},
                       {'benchmark_dir': str(bench), 'peptide_chain': 'B'}, out, gpu='cpu')
    assert len(rows) == 1 and rows[0]['status'] == 'ok', rows
    assert rows[0]['peptide_chain'] == 'B'
    assert rows[0]['seed'] == 99
    assert rows[0]['chemical_closure_validated'] is True
    assert Path(rows[0]['structure_path']).parent == out / 'designs' / 'toy'
    assert Path(rows[0]['structure_path']).with_suffix('.topology.json').is_file()
    assert rows[0]['bonds'][0]['res2'] == 4
    assert len(seen) == 2
    assert '--relax-python' in seen[1]
    provenance = json.loads((out / 'provenance.json').read_text())
    assert provenance['bundle_sha256'] and provenance['reference_sha256']['toy']
    repeated = adapter.run({'bundle': str(bundle), 'num_designs': 1, 'root': str(tmp_path),
                             'relax_python': '/env/python', 'cpsea_root': '/cpsea'},
                            {'benchmark_dir': str(bench), 'peptide_chain': 'B'}, out, gpu='cpu')
    assert repeated[0]['status'] == 'ok', repeated
    assert seen[0][seen[0].index('--out-dir') + 1] != seen[2][seen[2].index('--out-dir') + 1]
    assert Path(seen[0][seen[0].index('--out-dir') + 1]).is_dir()
    previous_design = Path(repeated[0]['structure_path'])
    bundle.unlink()
    failed = adapter.run({'bundle': str(bundle), 'num_designs': 1},
                         {'benchmark_dir': str(bench), 'peptide_chain': 'B'}, out, gpu='cpu')
    assert failed[0]['status'] == 'failed'
    assert not previous_design.exists()
    assert list((out / 'attempts').glob('*/previous_designs/toy/*.pdb'))


def test_bundle_runner_keeps_structure_when_closure_is_rejected(tmp_path, monkeypatch):
    import json
    from BondFlow.experiment.model_eval.apcyc import adapter
    bench = tmp_path / 'bench'
    bench.mkdir()
    _modern_fixture(bench / 'toy.pdb')
    bundle = tmp_path / 'generator.pt'
    bundle.write_bytes(b'tensor-checkpoint-fixture')

    def external(command, root, env, logfile, timeout):
        output = Path(command[command.index('--out-dir') + 1])
        output.mkdir(parents=True)
        if 'apcyc.sample' in command:
            fixture = _modern_fixture(tmp_path / 'generated.pdb')
            text = fixture.read_text().replace(' A ', ' R ').replace(' B ', ' L ')
            (output / 'toy_gen_01.pdb').write_text(text)
            row = {'sample_id': 'toy', 'sample_idx': 1, 'seed': 99, 'sequence': 'AAAA',
                   'pdb': 'toy_gen_01.pdb', 'peptide_chain': 'L', 'receptor_chain': 'R',
                   'pair_hat': [0, 3], 'pair_index_base': 0, 'type_hat': 'HT',
                   'structure_status': 'raw_prediction_not_relaxed'}
            (output / 'predictions.jsonl').write_text(json.dumps(row) + '\n')
        else:
            predictions = Path(command[command.index('--predictions') + 1])
            row = json.loads(predictions.read_text())
            (output / 'predictions.jsonl').write_text('')
            (output / 'status.json').write_text(json.dumps({'records': [{
                'pdb': row['pdb'], 'status': 'failed',
                'reason': 'ValueError: closure_bond_out_of_range:1.8800'}]}))

    monkeypatch.setattr(adapter, '_run_command', external)
    out = tmp_path / 'out'
    rows = adapter.run({'bundle': str(bundle), 'num_designs': 1, 'root': str(tmp_path),
                        'relax_python': '/env/python', 'cpsea_root': '/cpsea'},
                       {'benchmark_dir': str(bench), 'peptide_chain': 'B'}, out, gpu='cpu')
    assert len(rows) == 1
    assert rows[0]['status'] == 'ok'
    assert rows[0]['closure_status'] == 'failed'
    assert rows[0]['chemical_closure_validated'] is False
    assert 'closure_bond_out_of_range:1.8800' in rows[0]['error']
    assert Path(rows[0]['structure_path']).is_file()
    manifest_row = json.loads((out / 'manifest.jsonl').read_text())
    assert manifest_row['status'] == 'ok'
    assert manifest_row['closure_status'] == 'failed'


def test_bundle_failure_keeps_exact_count_when_last_prediction_is_invalid(tmp_path, monkeypatch):
    import json
    from BondFlow.experiment.model_eval.apcyc import adapter
    bench = tmp_path / 'bench'
    bench.mkdir()
    _modern_fixture(bench / 'toy.pdb')
    bundle = tmp_path / 'bundle.pt'
    bundle.write_bytes(b'fixture')
    def command(cmd, root, env, log, timeout):
        out = Path(cmd[cmd.index('--out-dir') + 1]);out.mkdir(parents=True)
        if 'apcyc.sample' in cmd:
            text = _modern_fixture(tmp_path / 'generated.pdb').read_text().replace(' A ', ' R ').replace(' B ', ' L ')
            rows=[]
            for i in range(2):
                filename=f'toy_gen_{i+1:02d}.pdb';(out/filename).write_text(text)
                rows.append(dict(sample_id='toy',sample_idx=i+1,seed=i,pdb=filename,peptide_chain='L',
                                 sequence='AAAA',pair_hat=[0,3],pair_index_base=0,type_hat='HT' if i==0 else 'SS'))
            (out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        else:
            (out/'predictions.jsonl').write_text('')
            (out/'status.json').write_text(json.dumps({'records':[]}))
    monkeypatch.setattr(adapter,'_run_command',command)
    rows=adapter.run({'root':str(tmp_path),'bundle':str(bundle),'num_designs':2},
                     {'benchmark_dir':str(bench),'peptide_chain':'B'},tmp_path/'out',gpu='cpu')
    assert len(rows)==2
    assert len({r['design_id'] for r in rows})==2


def test_bundle_cli_propagates_missing_weight_failure(tmp_path):
    from BondFlow.experiment.model_eval.apcyc.adapter import main
    bench=tmp_path/'bench';bench.mkdir();_modern_fixture(bench/'toy.pdb')
    result=main(['--input-dir',str(bench),'--out-dir',str(tmp_path/'out'),
                 '--bundle',str(tmp_path/'missing.pt'),'--peptide-chain','B',
                 '--num-designs','1','--gpu','cpu'])
    assert result==1


def test_bundle_adapter_dispatches_each_design_to_shared_gpu_pool(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from BondFlow.experiment.model_eval.apcyc import adapter

    benchmark = tmp_path / 'benchmark'
    benchmark.mkdir()
    _modern_fixture(benchmark / 'target-a.pdb')
    _modern_fixture(benchmark / 'target-b.pdb')
    bundle = tmp_path / 'bundle.pt'
    bundle.write_bytes(b'fixture')
    observed = {}

    def dispatch(jobs, devices, _run):
        jobs, devices = list(jobs), list(devices)
        observed.update(jobs=jobs, devices=devices)
        return [SimpleNamespace(job=job, error=None,
                                result={'target_id': job.path.stem,
                                        'design_id': f'design_{job.design_index:03d}_seed{job.seed}',
                                        'status': 'ok'})
                for job in jobs]

    monkeypatch.setattr(adapter, 'run_gpu_pool', dispatch)
    records = adapter.run({'root': str(tmp_path), 'bundle': str(bundle), 'num_designs': 2},
                          {'benchmark_dir': str(benchmark), 'cases': {
                              'target-a': {'peptide_chain': 'B', 'receptor_chains': ['A']},
                              'target-b': {'peptide_chain': 'B', 'receptor_chains': ['A']},
                          }}, tmp_path / 'out',
                          gpus=['cuda:5', 'cuda:6'])

    assert observed['jobs'], [row['error'] for row in records]
    assert [(job.path.stem, job.design_index) for job in observed['jobs']] == [
        ('target-a', 0), ('target-a', 1), ('target-b', 0), ('target-b', 1),
    ]
    assert observed['devices'] == ['5', '6']
    assert [row['target_id'] for row in records] == [
        'target-a', 'target-a', 'target-b', 'target-b',
    ]
