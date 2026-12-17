from pathlib import Path

import pytest


def test_only_peptide_qtm_is_used(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_metrics import parse_foldseek
    output = tmp_path / 'hits.tsv'
    output.write_text('query_A\ttarget_R\t1.0\t200\nquery_B\ttarget_L\t0.2\t10\nquery_B\tother_L\t0.6\t10\n')
    result = parse_foldseek(output, 'query_B', 10)
    assert result['max_qtm'] == 0.6
    assert result['novelty'] == pytest.approx(0.4)
    assert result['status'] == 'ok', result


def test_peptide_only_search_extracts_chain_and_uses_easy_search(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import benchmark_metrics
    from BondFlow.tests.test_benchmark_workflow import write_complex
    import subprocess

    source = write_complex(tmp_path / 'design.pdb')
    database = tmp_path / 'toy_db'
    Path(str(database) + '.dbtype').write_text('db')
    calls = []

    def fake_foldseek(args, **kwargs):
        calls.append(args)
        query = Path(args[2])
        atom_lines = [line for line in query.read_text().splitlines() if line.startswith('ATOM')]
        assert atom_lines and all(line[21] == 'L' for line in atom_lines)
        Path(args[4]).write_text('query_L\t2xyz_B\t0.2\t4\nquery_L\t3abc_A\t0.8\t4\n')
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(benchmark_metrics.subprocess, 'run', fake_foldseek)
    result = benchmark_metrics.search_novelty(
        {'structure_path': str(source), 'peptide_chain': 'B', 'target_id': 'design'},
        {'binary': 'foldseek', 'pdb_db': str(database), 'mode': 'peptide_only'},
        tmp_path / 'search',
    )

    assert result['status'] == 'ok', result
    assert result['max_qtm'] == pytest.approx(0.8)
    assert result['novelty'] == pytest.approx(0.2)
    assert calls[0][1] == 'easy-search'
    assert calls[0][calls[0].index('--alignment-type') + 1] == '2'
    assert calls[0][calls[0].index('--format-output') + 1] == 'query,target,qtmscore,qlen'


def test_parse_foldseek_excludes_same_reference_id(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_metrics import parse_foldseek

    output = tmp_path / 'hits.tsv'
    output.write_text('query_L\t1abc_A\t0.99\t4\nquery_L\tABCD_A\t0.98\t4\n'
                      'query_L\t2xyz_B\t0.4\t4\nquery_L\tunknown_target\t0.3\t4\n')
    result = parse_foldseek(output, 'query_L', 4, excluded_target_ids={'1abc', 'abcd'})

    assert result['status'] == 'ok', result
    assert result['max_qtm'] == pytest.approx(0.4)
    assert result['excluded_hits'] == 2
    assert result['unresolved_target_ids'] == ['unknown_target']


def test_excluding_all_same_id_hits_remains_no_hit(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_metrics import parse_foldseek

    output = tmp_path / 'self.tsv'
    output.write_text('query_L\t1abc_A\t0.99\t4\n')
    result = parse_foldseek(output, 'query_L', 4, excluded_target_ids={'1abc'})

    assert result['status'] == 'no_hit'
    assert result['novelty'] is None
    assert result['excluded_hits'] == 1


def test_reference_id_extraction_ignores_directory_name_tokens():
    from BondFlow.experiment.model_eval.benchmark_metrics import _reference_pdb_ids

    record = {'benchmark_path': '/home/user/PDB1/structures/2xyz.cif',
              'target_id': 'target_case'}

    assert _reference_pdb_ids(record) == {'2xyz'}


def test_no_hit_is_missing_not_maximal_novelty(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_metrics import parse_foldseek
    output = tmp_path / 'empty.tsv'
    output.write_text('')
    result = parse_foldseek(output, 'query_B', 10)
    assert result['status'] == 'no_hit'
    assert result['novelty'] is None


def test_chain_mapping_mismatch_is_error(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_metrics import parse_foldseek
    output = tmp_path / 'hits.tsv'
    output.write_text('unknown_A\ttarget_R\t0.8\t100\n')
    result = parse_foldseek(output, 'query_B', 10)
    assert result['status'] == 'error'
    assert result['max_qtm'] is None


def test_qtm_score_and_length_validation(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_metrics import parse_foldseek
    output = tmp_path / 'hits.tsv'
    output.write_text('query_B\ttarget_L\t1.5\t10\n')
    assert parse_foldseek(output, 'query_B', 10)['status'] == 'error'


def test_eval_source_funcbind_removed():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiment' / 'analysis'))
    from BondFlow.experiment.analysis import evaluate_benchmark_designs as mod
    assert 'funcbind' not in mod.EVAL_SOURCES
    assert 'cp_composer' in mod.EVAL_SOURCES


def test_eval_source_accepts_boltzgen():
    from BondFlow.experiment.analysis.evaluate_benchmark_designs import EVAL_SOURCES
    assert 'boltzgen' in EVAL_SOURCES


def test_existing_evaluator_honors_explicit_nonshortest_chain(tmp_path):
    from BondFlow.tests.test_benchmark_workflow import write_complex
    from BondFlow.experiment.analysis.evaluate_benchmark_designs import _pick_ligand_chain
    path = write_complex(tmp_path / 'complex.pdb')
    assert _pick_ligand_chain(str(path), 'cp_composer', 'B') == ('B', 4)
    with pytest.raises(ValueError, match='chain'):
        _pick_ligand_chain(str(path), 'cp_composer', 'Z')


def test_known_receptor_only_hits_are_no_peptide_hit(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_metrics import parse_foldseek
    hits = tmp_path / 'hits.tsv'
    hits.write_text('query_A\ttarget_R\t1.0\t200\n')
    result = parse_foldseek(hits, 'query_B', 10, known_queries={'query_A', 'query_B'})
    assert result['status'] == 'no_hit'
    assert result['novelty'] is None


def test_multimodel_foldseek_search_maps_only_the_requested_peptide_chain(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import benchmark_metrics
    from BondFlow.tests.test_benchmark_workflow import write_complex
    import subprocess

    source = write_complex(tmp_path / 'single.pdb')
    atoms = [line for line in source.read_text().splitlines() if line.startswith('ATOM') or line.startswith('TER')]
    complex_path = tmp_path / 'multimodel.pdb'
    complex_path.write_text(''.join(
        f'MODEL     {model:4d}\n' + '\n'.join(atoms) + '\nENDMDL\n'
        for model in (1, 2)
    ) + 'END\n')
    database = tmp_path / 'toy_db'
    Path(str(database) + '.dbtype').write_text('db')

    def fake_foldseek(args, **kwargs):
        query = Path(args[2])
        model_ids = [line[10:14].strip() for line in query.read_text().splitlines()
                     if line.startswith('MODEL ')]
        assert model_ids == ['1', '2']
        hits = Path(args[4])
        hits.write_text(''.join(
            f'query_MODEL_{model}_A\treceptor\t0.99\t2\n'
            f'query_MODEL_{model}_B\tpeptide\t{score}\t4\n'
            for model, score in ((1, '0.4'), (2, '0.7'))
        ))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(benchmark_metrics.subprocess, 'run', fake_foldseek)
    result = benchmark_metrics.search_novelty(
        {'structure_path': str(complex_path), 'peptide_chain': 'B'},
        {'binary': 'foldseek', 'pdb_db': str(database)}, tmp_path / 'search')

    assert result['status'] == 'ok'
    assert result['max_qtm'] == pytest.approx(0.7)
    assert result['novelty'] == pytest.approx(0.3)


def test_each_chain_has_its_own_terminal_masks():
    from BondFlow.experiment.analysis.evaluate_benchmark_designs import _chain_terminal_masks
    head, tail = _chain_terminal_masks([('A','1'), ('A','2'), ('B','7'), ('B','8'), ('B','9')])
    assert head.tolist() == [True, False, True, False, False]
    assert tail.tolist() == [False, True, False, False, True]


def test_terminal_cysteine_disulfide_is_not_reclassified_as_head_tail():
    import math
    import torch
    from rfdiff.chemical import aa2long, aa2num
    from BondFlow.data.link_utils import get_valid_links
    from BondFlow.experiment.analysis.eval_bonds import compute_prf_per_type
    from BondFlow.experiment.analysis.evaluate_benchmark_designs import _has_cyclization_true_positive

    cys = aa2num['CYS']
    coords = torch.full((2, len(aa2long[cys]), 3), float('nan'))

    def put(residue, atom, xyz):
        atom_idx = aa2long[cys].index(' ' + atom.ljust(3))
        coords[residue, atom_idx] = torch.tensor(xyz, dtype=torch.float32)

    put(0, 'N', (100.0, 0.0, 0.0))
    put(1, 'C', (-100.0, 0.0, 0.0))
    put(0, 'SG', (0.0, 0.0, 0.0))
    put(1, 'SG', (2.05, 0.0, 0.0))
    put(0, 'CB', (-0.25, 0.968, 0.0))
    put(1, 'CB', (2.30, 0.0, 0.968))
    bonds = torch.tensor([[0.0, 1.0], [0.0, 0.0]])

    reports = get_valid_links(
        torch.tensor([cys, cys]), coords, bonds,
        str(Path(__file__).parents[1] / 'config/link.csv'),
        head_mask=torch.tensor([True, False]),
        tail_mask=torch.tensor([False, True]),
        include_invalid=True,
    )
    prf = compute_prf_per_type(reports, {(0, 1)}, {0, 1}, [('D', '1'), ('D', '14')])

    assert prf['disulfide'][3] == 1
    assert prf['head_tail'][3] == 0
    assert _has_cyclization_true_positive(prf)


def test_bondflow_import_ignores_unrecognized_bonds(tmp_path):
    import json
    from BondFlow.experiment.model_eval.benchmark_structures import import_designs
    from BondFlow.tests.test_benchmark_workflow import write_complex

    references = tmp_path / 'references'
    references.mkdir()
    write_complex(references / 'target.pdb')
    design_root = tmp_path / 'designs'
    design_dir = design_root / 'target'
    design_dir.mkdir(parents=True)
    design = write_complex(design_dir / 'candidate.pdb')
    design.with_suffix('.topology.json').write_text(json.dumps({'bonds': [
        {'res1': 2, 'atom1': 'SG', 'res2': 4, 'atom2': 'C', 'type': 'other'},
    ]}))
    mixed = write_complex(design_dir / 'mixed.pdb')
    mixed.with_suffix('.topology.json').write_text(json.dumps({'bonds': [
        {'res1': 2, 'atom1': 'SG', 'res2': 4, 'atom2': 'C', 'type': 'other'},
        {'res1': 1, 'atom1': 'N', 'res2': 4, 'atom2': 'C', 'type': 'head_tail'},
    ]}))

    rows = import_designs(
        'toy', 'bondflow',
        {'benchmark_dir': str(references),
         'design_roots': {'bondflow': {'root': str(design_root)}}},
        {'peptide_chain': 'B'}, tmp_path / 'out',
    )

    assert len(rows) == 2
    by_name = {row['design_id']: row for row in rows}
    assert by_name['candidate']['bonds'] == []
    assert by_name['candidate']['topology_status'] == 'known'
    assert by_name['candidate']['topology_type'] == 'linear'
    assert by_name['mixed']['bonds'] == [
        {'res1': 1, 'atom1': 'N', 'res2': 4, 'atom2': 'C', 'type': 'head_tail'},
    ]
    assert by_name['mixed']['topology_type'] == 'head_tail'


def test_padded_complex_indices_map_bonds_to_the_correct_chain_residues(tmp_path):
    import sys
    pytest.importorskip('networkit')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiment' / 'analysis'))
    from eval_bonds import read_bonds_txt, _compute_chain_terminals
    from BondFlow.experiment.analysis.evaluate_benchmark_designs import _chain_terminal_masks

    bonds = tmp_path / 'bonds.csv'
    bonds.write_text('res1_chain,res1_idx,res1_type,atom1_name,res2_chain,res2_idx,res2_type,atom2_name\n'
                     'D,1,HIS,N,D,2,SER,C\n')
    pdb_idx = [('B', '546'), ('B', '546'), ('B', '547'),
               ('D', '1'), ('D', '2'), ('D', '2')]

    assert read_bonds_txt(str(bonds), pdb_idx) == {(3, 4)}


def test_padded_complex_terminal_masks_exclude_outer_sentinels():
    import sys
    pytest.importorskip('networkit')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiment' / 'analysis'))
    from eval_bonds import _compute_chain_terminals
    from BondFlow.experiment.analysis.evaluate_benchmark_designs import _chain_terminal_masks

    pdb_idx = [('B', '546'), ('B', '546'), ('B', '547'),
               ('D', '1'), ('D', '2'), ('D', '2')]

    head, tail = _chain_terminal_masks(pdb_idx)
    assert head.nonzero().flatten().tolist() == [1, 3]
    assert tail.nonzero().flatten().tolist() == [2, 4]
    assert _compute_chain_terminals(pdb_idx) == {1, 2, 3, 4}


def test_manifest_bonds_convert_local_positions_to_author_ids(tmp_path):
    from BondFlow.tests.test_benchmark_workflow import write_complex
    from BondFlow.experiment.analysis.evaluate_benchmark_designs import _manifest_bonds_csv
    import csv
    path = write_complex(tmp_path / 'complex.pdb')
    row = {'structure_path': str(path), 'peptide_chain': 'B', 'topology_status': 'known',
           'bonds': [{'res1':1,'atom1':'N','res2':4,'atom2':'C','type':'head_tail'}]}
    converted = _manifest_bonds_csv(row, tmp_path / 'bonds.csv')
    with open(converted) as f:
        bond = list(csv.DictReader(f))[0]
    assert (bond['res1_chain'], bond['res1_idx'], bond['res2_idx']) == ('B', '1', '4')


def test_existing_metrics_use_selected_targets_and_configured_evaluator_python(tmp_path, monkeypatch):
    import csv
    import json
    import subprocess
    from BondFlow.experiment.model_eval import benchmark_metrics
    from BondFlow.tests.test_benchmark_workflow import write_complex

    benchmark_dir = tmp_path / 'benchmarks'
    benchmark_dir.mkdir()
    write_complex(benchmark_dir / 'target.pdb')
    write_complex(benchmark_dir / 'other.pdb')
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text('{}\n')
    output_dir = tmp_path / 'metrics'
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        result_dir = Path(command[command.index('--output_dir') + 1])
        result_dir.mkdir(parents=True, exist_ok=True)
        with (result_dir / 'design_level_metrics.csv').open('w', newline='') as handle:
            csv.writer(handle).writerow(['Design_Path'])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(benchmark_metrics.subprocess, 'run', fake_run)
    result = benchmark_metrics.run_existing(
        manifest,
        {'benchmark_dir': str(benchmark_dir), 'targets': ['target'],
         'cases': {'target': {'peptide_chain': 'B'}}},
        'bondflow',
        {'metrics': {'existing': ['tm'], 'energy': {'relax': False}},
         'evaluation': {'python': '/analysis/bin/python', 'usalign_path': '/tools/USalign'},
         'resources': {'cpu_workers': 1}},
        output_dir,
    )

    command = calls[0]
    selected_dir = Path(command[command.index('--benchmark_dir') + 1])
    assert command[0] == '/analysis/bin/python'
    assert [path.name for path in selected_dir.iterdir()] == ['target.pdb']
    assert json.loads((output_dir / 'reference_chains.json').read_text()) == {'target': 'B'}
    assert command[command.index('--task_types') + 1] == 'tm,energy'
    assert '--prefer_dssp' in command
    assert '--compute_energy' in command
    assert '--no-energy_relax' in command
    assert result == output_dir / 'design_level_metrics.csv'
