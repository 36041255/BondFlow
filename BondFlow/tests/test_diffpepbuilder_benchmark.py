import csv
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from BondFlow.experiment.model_eval import benchmark_models, highfold4
from BondFlow.experiment.model_eval.benchmark_structures import read_peptide
from BondFlow.experiment.model_eval.diffpepbuilder import design_de_novo_diffpepbuilder as dpb
from BondFlow.experiment.analysis import evaluate_benchmark_designs


def write_structure(path, peptide='AAAA', chain='A'):
    lines = []
    serial = 0
    for chain_id, sequence in [(chain, peptide), ('B', 'AAAA')]:
        for index, aa in enumerate(sequence, 1):
            residue = {'A': 'ALA', 'C': 'CYS'}[aa]
            for atom, dx in [('N', -1.0), ('CA', 0.0), ('C', 1.0), ('O', 1.5)]:
                serial += 1
                x = index * 3.8 + dx
                lines.append(
                    f'ATOM  {serial:5d} {atom:^4s} {residue:>3s} {chain_id}{index:4d}    '
                    f'{x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{80.0:6.2f}          {atom[0]:>2s}\n'
                )
            if aa == 'C':
                serial += 1
                # Put neighboring cysteine SG atoms at a disulfide-like distance.
                sg_x = 1.0 if index == 2 else 3.03
                lines.append(
                    f'ATOM  {serial:5d}  SG  CYS {chain_id}{index:4d}    '
                    f'{sg_x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{80.0:6.2f}           S\n'
                )
        lines.append('TER\n')
    path.write_text(''.join(lines) + 'END\n')
    return path


def test_diffpepbuilder_checks_all_samples_and_selects_a_cyclized_candidate(tmp_path, monkeypatch):
    source = write_structure(tmp_path / 'reference.pdb', peptide='AAAA', chain='D')
    task = dpb.DesignTask('toy', str(source), 'D', 4, ('B',), ('B1',), 4, 0, 17)
    root = tmp_path / 'DiffPepBuilder'
    root.mkdir()
    output = tmp_path / 'outputs'
    inference_commands = []

    def fake_run(command, *, cwd, env, log_prefix):
        if any('process_receptor.py' in arg for arg in command):
            write_dir = Path(command[command.index('--write_dir') + 1])
            (write_dir / 'metadata_test.csv').write_text('pdb\ncase\n')
        elif any('run_inference.py' in arg for arg in command):
            inference_commands.append(command)
            run_dir = Path(next(arg.split('=', 1)[1] for arg in command
                                if arg.startswith('experiment.eval_dir=')))
            length_dir = run_dir / 'case'
            length_dir.mkdir(parents=True)
            (length_dir / 'casetoy_length_4_sample_0.pdb').write_text('END\n')
            (length_dir / 'casetoy_length_4_sample_1.pdb').write_text('END\n')
        else:
            length_dir = Path(command[command.index('--in_pdbs') + 1])
            write_structure(length_dir / 'casetoy_length_4_sample_0_final.pdb', 'AAAA')
            write_structure(length_dir / 'casetoy_length_4_sample_1_ss_final.pdb', 'ACCA')

    monkeypatch.setattr(dpb, '_run_cmd_stream', fake_run)
    result = dpb._run_single_design(
        task, gpu_id='0', out_root=output, diffpepbuilder_root=root,
        enable_ss_bond=True, max_ss_bond=2, entropy_threshold=0.01,
        samples_per_design=2,
    )

    assert result['ss_bond_built'] == 'true'
    assert 'sample_1_ss_final' in result['final_source_name']
    assert any('inference.sampling.samples_per_length=2' == arg for arg in inference_commands[0])
    topology = read_peptide(result['output_pdb'], 'A')
    assert topology['topology_status'] == 'known'
    assert topology['bonds'] == [
        {'res1': 2, 'atom1': 'SG', 'res2': 3, 'atom2': 'SG', 'type': 'disulfide'}
    ]


def test_diffpepbuilder_linear_result_is_explicit_and_refoldable(tmp_path):
    references = tmp_path / 'references'
    references.mkdir()
    write_structure(references / 'toy.pdb', peptide='AAAA', chain='D')
    output = tmp_path / 'run'
    designs = output / 'designs' / 'toy'
    designs.mkdir(parents=True)
    design = write_structure(designs / 'design_000_seed0.pdb', peptide='ACAA')
    summary = output / 'designs' / '_design_summary.csv'
    with summary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'pdb_id', 'status', 'output_pdb', 'design_index', 'seed', 'ss_bond_built', 'binder_seq',
        ])
        writer.writeheader()
        writer.writerow({'pdb_id': 'toy', 'status': 'ok', 'output_pdb': str(design),
                         'design_index': 0, 'seed': 0, 'ss_bond_built': 'false', 'binder_seq': 'ACAA'})

    records = benchmark_models.normalize_legacy(
        'diffpepbuilder', {'benchmark_dir': str(references)}, {'num_designs': 1}, output,
    )

    assert len(records) == 1
    assert records[0]['topology_status'] == 'known'
    assert records[0]['bonds'] == []
    assert records[0]['ss_bond_built'] is False
    assert highfold4.make_input(records[0])['bondedAtomPairs'] == []


def test_diffpepbuilder_keeps_successes_and_failure_timing_from_gpu_pool(tmp_path):
    tasks = [
        dpb.DesignTask('toy', '/ref/toy.pdb', 'D', 4, ('B',), ('B1',), 4, index, 100 + index)
        for index in range(2)
    ]
    outcomes = [
        SimpleNamespace(job=tasks[0], error=None,
                        result=[{'pdb_id': 'toy', 'design_index': '0', 'seed': '100',
                                 'status': 'ok', 'runtime_sec': '1.25'}], elapsed_seconds=1.25),
        SimpleNamespace(job=tasks[1], error=RuntimeError('inference failed'),
                        result=None, elapsed_seconds=2.5),
    ]

    rows = dpb.collect_design_outcomes(outcomes)

    assert [(row['design_index'], row['status']) for row in rows] == [('0', 'ok'), ('1', 'failed')]
    assert [row['runtime_sec'] for row in rows] == ['1.25', '2.5000']
    assert rows[1]['error'] == 'RuntimeError: inference failed'


def test_evaluate_stage_refreshes_old_diffpepbuilder_linear_topology(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import run_benchmark
    from BondFlow.experiment.model_eval.benchmark_config import load_config

    references = tmp_path / 'references'
    references.mkdir()
    write_structure(references / 'toy.pdb', peptide='AAAA', chain='D')
    output = tmp_path / 'result' / 'toy' / 'diffpepbuilder'
    designs = output / 'designs' / 'toy'
    designs.mkdir(parents=True)
    design = write_structure(designs / 'design_000_seed0.pdb', peptide='AAAA')
    with (output / 'designs' / '_design_summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'pdb_id', 'status', 'output_pdb', 'design_index', 'seed', 'ss_bond_built',
        ])
        writer.writeheader()
        writer.writerow({'pdb_id': 'toy', 'status': 'ok', 'output_pdb': str(design),
                         'design_index': 0, 'seed': 0, 'ss_bond_built': 'false'})
    old_manifest = {
        'target_id': 'toy', 'design_id': 'design_000_seed0', 'structure_path': str(design),
        'peptide_chain': 'A', 'sequence': 'AAAA', 'bonds': [], 'topology_status': 'unknown',
        'status': 'ok', 'error': '',
    }
    (output / 'manifest.jsonl').write_text(json.dumps(old_manifest) + '\n')
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump({
        'schema_version': 1,
        'run': {'datasets': ['toy'], 'models': ['diffpepbuilder'], 'stages': ['evaluate'],
                'output_root': str(tmp_path / 'result')},
        'datasets': {'toy': {'benchmark_dir': str(references)}},
        'models': {'diffpepbuilder': {'num_designs': 1}},
        'metrics': {'existing': [], 'novelty': False, 'self_consistency': False},
        'resources': {'gpus': [0], 'cpu_workers': 1},
    }))
    seen = []
    def evaluate(records, *args):
        seen.extend(records)
        return records, []
    monkeypatch.setattr(run_benchmark, 'evaluate', evaluate)

    assert run_benchmark.run(load_config(config_path)) == 0
    assert seen[0]['topology_status'] == 'known'
    assert highfold4.make_input(seen[0])['bondedAtomPairs'] == []


def test_unknown_other_bond_true_positive_is_not_cyclization_success(monkeypatch):
    monkeypatch.setattr(evaluate_benchmark_designs, '_pick_ligand_chain', lambda *args, **kwargs: ('A', 4))
    monkeypatch.setattr(evaluate_benchmark_designs, '_extract_chain_to_pdb', lambda *args, **kwargs: True)
    monkeypatch.setattr(
        evaluate_benchmark_designs, '_eval_bonds_scoped',
        lambda **kwargs: ({'TP': 1, 'FP': 0, 'FN': 0, 'TN': 0},
                          {'other': (1.0, 1.0, 1.0, 1, 0, 0, 0)},
                          [{'type': 'other', 'closure_pass': True}]),
    )
    row = evaluate_benchmark_designs._evaluate_design_task({
        'benchmark_name': 'toy', 'benchmark_ligand_pdb': 'reference.pdb',
        'design_path': 'linear.pdb', 'tmp_dir': 'tmp', 'usalign_path': 'USalign',
        'link_csv': 'links.csv', 'prefer_dssp': False, 'compute_energy': False,
        'energy_relax': False, 'bond_scope': 'ligand_internal', 'eval_source': 'diffpepbuilder',
        'task_types': {'bond'}, 'bonds_path': 'bonds.csv',
    })

    assert row['BondType_other_TP'] == 1
    assert row['Cyclization_Success'] == 0


def test_cyclization_success_requires_all_declared_edges(monkeypatch):
    monkeypatch.setattr(evaluate_benchmark_designs, '_pick_ligand_chain',
                        lambda *args, **kwargs: ('A', 4))
    monkeypatch.setattr(evaluate_benchmark_designs, '_extract_chain_to_pdb',
                        lambda *args, **kwargs: True)
    monkeypatch.setattr(
        evaluate_benchmark_designs, '_eval_bonds_scoped',
        lambda **kwargs: (
            {'TP': 1, 'FP': 0, 'FN': 1, 'TN': 0},
            {'all': (0.5, 0.5, 0.5, 1, 0, 1, 0)},
            [
                {'res1': 1, 'atom1': 'N', 'res2': 4, 'atom2': 'C',
                 'type': 'head_tail', 'closure_pass': True},
                {'res1': 2, 'atom1': 'SG', 'res2': 3, 'atom2': 'SG',
                 'type': 'disulfide', 'closure_pass': False},
            ],
        ),
    )
    row = evaluate_benchmark_designs._evaluate_design_task({
        'benchmark_name': 'toy', 'benchmark_ligand_pdb': 'reference.pdb',
        'design_path': 'design.pdb', 'tmp_dir': 'tmp', 'usalign_path': 'USalign',
        'link_csv': 'links.csv', 'prefer_dssp': False, 'compute_energy': False,
        'energy_relax': False, 'bond_scope': 'ligand_internal',
        'eval_source': 'bondflow', 'task_types': {'bond'}, 'bonds_path': 'bonds.csv',
    })

    assert row['Closure_Edge_Passed'] == 1
    assert row['Closure_Edge_Total'] == 2
    assert row['Closure_Edge_Pass_Rate'] == 0.5
    assert row['Cyclization_Success'] == 0
    assert evaluate_benchmark_designs._all_declared_cyclization_edges_pass([
        {'type': 'head_tail', 'closure_pass': True},
        {'type': 'disulfide', 'closure_pass': True},
    ]) is True

