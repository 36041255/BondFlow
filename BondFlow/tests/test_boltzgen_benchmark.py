import json
from pathlib import Path

import pytest
import yaml


def write_complex(path, chains=(('A', 'AAAA'), ('B', 'AAAA'))):
    lines = []
    serial = 0
    for chain, sequence in chains:
        for i, aa in enumerate(sequence, 1):
            residue = {'A': 'ALA', 'C': 'CYS', 'K': 'LYS', 'D': 'ASP', 'N': 'ASN'}[aa]
            for atom, dx in [('N', -1.0), ('CA', 0.0), ('C', 1.0), ('O', 1.5)]:
                serial += 1
                x, y = i * 3.8 + dx, 0.0 if chain == 'A' else 1.0
                lines.append(
                    f'ATOM  {serial:5d} {atom:^4s} {residue:>3s} {chain}{i:4d}    '
                    f'{x:8.3f}{y:8.3f}{0.0:8.3f}{1.0:6.2f}{80.0:6.2f}          {atom[0]:>2s}\n'
                )
        lines.append('TER\n')
    path.write_text(''.join(lines) + 'END\n')
    return path


def to_mmcif(pdb_path, cif_path):
    from Bio.PDB import MMCIFIO, PDBParser
    structure = PDBParser(QUIET=True).get_structure('fixture', str(pdb_path))
    writer = MMCIFIO()
    writer.set_structure(structure)
    writer.save(str(cif_path))
    return cif_path


def test_head_tail_spec_uses_reference_chains_length_and_binding_site(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import prepare_case
    reference = write_complex(tmp_path / 'target.pdb')

    prepared = prepare_case(reference, 'target', {'peptide_chain': 'B', 'receptor_chains': ['A']},
                            {'topology': 'head_tail', 'binding_distance': 10})

    assert prepared['binder_chain'] == 'C'
    assert prepared['design_spec']['entities'][0]['protein'] == {
        'id': 'C', 'sequence': '4', 'cyclic': True,
    }
    target = prepared['design_spec']['entities'][1]['file']
    assert target['include'] == [{'chain': {'id': 'A'}}]
    assert target['binding_types'][0]['chain']['binding']
    assert prepared['bonds'] == [
        {'res1': 1, 'atom1': 'N', 'res2': 4, 'atom2': 'C', 'type': 'head_tail'}
    ]


def test_mmcif_spec_maps_author_chains_and_residues_to_label_ids(tmp_path):
    from Bio.PDB import MMCIFIO
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from BondFlow.experiment.model_eval.boltzgen import prepare_case

    reference = to_mmcif(write_complex(tmp_path / 'target.pdb'), tmp_path / 'target.cif')
    cif = MMCIF2Dict(str(reference))
    auth_chains = cif['_atom_site.auth_asym_id']
    auth_seqs = cif['_atom_site.auth_seq_id']
    receptor_label_seq = {1: 1, 2: 2, 3: 4, 4: 5}
    cif['_atom_site.label_asym_id'] = ['R' if chain == 'A' else 'Q' for chain in auth_chains]
    cif['_atom_site.label_seq_id'] = [str(receptor_label_seq[int(seq)] if chain == 'A' else int(seq))
                                      for chain, seq in zip(auth_chains, auth_seqs)]
    writer = MMCIFIO()
    writer.set_dict(cif)
    writer.save(str(reference))

    prepared = prepare_case(reference, 'target', {'peptide_chain': 'B', 'receptor_chains': ['A']},
                            {'topology': 'linear', 'binding_distance': 10})

    target = prepared['design_spec']['entities'][1]['file']
    assert target['include'] == [{'chain': {'id': 'R'}}]
    assert target['binding_types'] == [{'chain': {'id': 'R', 'binding': '1,2,4,5'}}]


def test_disulfide_spec_fixes_cysteines_and_adds_native_bond_constraints(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import prepare_case
    reference = write_complex(tmp_path / 'target.pdb')
    bonds = [{'res1': 1, 'atom1': 'SG', 'res2': 4, 'atom2': 'SG', 'type': 'disulfide'}]

    prepared = prepare_case(reference, 'target', {'peptide_chain': 'B', 'receptor_chains': ['A']},
                            {'topology': 'disulfide', 'bonds': bonds})

    protein = prepared['design_spec']['entities'][0]['protein']
    assert protein['sequence'] == 'C2C'
    assert 'cyclic' not in protein
    assert prepared['design_spec']['constraints'] == [
        {'bond': {'atom1': ['C', 1, 'SG'], 'atom2': ['C', 4, 'SG']}}
    ]
    assert prepared['bonds'] == bonds


def test_isopeptide_spec_fixes_lysine_and_acceptor_and_adds_atom_bond(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_topologies import sample_topology_spec
    from BondFlow.experiment.model_eval.boltzgen import prepare_case

    reference = write_complex(tmp_path / 'target.pdb')
    sampled = sample_topology_spec('isopeptide', 4, seed=9)
    case = {'peptide_chain': 'B', 'receptor_chains': ['A'], 'topology': 'isopeptide', **sampled}

    prepared = prepare_case(reference, 'target', case, {})

    protein = prepared['design_spec']['entities'][0]['protein']
    bond = sampled['bonds'][0]
    assert protein['residue_constraints'] == sampled['residue_constraints']
    from BondFlow.experiment.model_eval.boltzgen import _design_sequence
    fixed = {item['position']: item['allowed'] for item in sampled['residue_constraints']}
    assert protein['sequence'] == _design_sequence(4, fixed_residues=fixed)
    assert prepared['design_spec']['constraints'] == [
        {'bond': {'atom1': ['C', bond['res1'], 'NZ'], 'atom2': ['C', bond['res2'], 'CG']}}
    ]
    assert prepared['topology'] == 'isopeptide'
    assert prepared['bonds'] == sampled['bonds']


def test_boltzgen_runs_every_topology_quota_as_a_single_design(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import boltzgen
    import re

    reference_dir = tmp_path / 'references'
    reference_dir.mkdir()
    write_complex(reference_dir / 'target.pdb', chains=(('A', 'AAAA'), ('B', 'A' * 12)))
    specs = {}
    commands = []
    used_gpus = []

    def fake_command(command, env, *_args):
        commands.append(command)
        assert not re.search(r'_\d+\.yaml$', Path(command[2]).name)
        spec = yaml.safe_load(Path(command[2]).read_text())
        specs[Path(command[command.index('--output') + 1]).name] = spec
        used_gpus.append(env['CUDA_VISIBLE_DEVICES'])
        count = int(command[command.index('--budget') + 1])
        final = Path(command[command.index('--output') + 1]) / 'final_ranked_designs' / f'final_{count}_designs'
        final.mkdir(parents=True)
        protein = spec['entities'][0]['protein']
        seq = ''.join('A' * int(token) if token.isdigit() else token
                      for token in re.findall(r'\d+|[A-Z]', protein['sequence']))
        for i in range(count):
            write_complex(final / f'candidate_{i}.pdb', chains=(('A', 'AAAA'), (protein['id'], seq)))

    monkeypatch.setattr(boltzgen, '_run_command', fake_command)
    records = boltzgen.run(
        {'env': '', 'seed': 19, 'num_designs': 4, 'budget': 4, 'topology_plan': [
            {'topology': 'head_tail', 'num_designs': 2},
            {'topology': 'isopeptide', 'num_designs': 2},
        ]}, {'benchmark_dir': str(reference_dir), 'peptide_chain': 'B'}, tmp_path / 'out',
        gpus=['5', '6'])

    assert len(specs) == 4
    assert all(command[command.index('--num_designs') + 1] == '1' for command in commands)
    assert all(command[command.index('--budget') + 1] == '1' for command in commands)
    assert specs['isopeptide_000']['constraints'] != specs['isopeptide_001']['constraints']
    assert len(records) == 4
    assert all(row['status'] == 'ok' for row in records)
    assert len({row['design_id'] for row in records}) == 4
    assert len({row['structure_path'] for row in records}) == 4
    assert sum(row['planned_topology'] == 'isopeptide' for row in records) == 2
    assert set(used_gpus) == {'5', '6'}


def test_boltzgen_plan_requires_equal_budget_to_preserve_attempt_quotas(tmp_path):
    from BondFlow.experiment.model_eval import boltzgen
    with pytest.raises(ValueError, match='budget.*num_designs'):
        boltzgen.run({'num_designs': 4, 'budget': 2, 'topology_plan': [
            {'topology': 'head_tail', 'num_designs': 2}]}, {'benchmark_dir': str(tmp_path)}, tmp_path / 'out')


def test_pdb_input_drops_stale_entity_headers_without_changing_atoms_or_bonds(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import prepare_target_file
    source = write_complex(tmp_path / 'input.pdb')
    text = source.read_text()
    links = 'SSBOND   1 CYS A    1    CYS A    4\nCONECT    1    2\n'
    source.write_text('COMPND    MOL_ID: 1; MOLECULE: LOST; CHAIN: Z;\n' + text + links)
    prepared = prepare_target_file(source, tmp_path / 'prepared.pdb')
    assert 'COMPND' not in prepared.read_text()
    assert prepared.read_text() == text + links
    assert source.read_text().startswith('COMPND')


def test_failed_topology_attempt_keeps_its_quota_and_other_topologies_continue(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import boltzgen
    references = tmp_path / 'inputs'; references.mkdir()
    write_complex(references / 'target.pdb')
    calls = []

    def command_fails(command, *_args):
        calls.append(command)
        raise RuntimeError('inference stopped')

    monkeypatch.setattr(boltzgen, '_run_command', command_fails)
    rows = boltzgen.run({'env': '', 'num_designs': 3, 'budget': 3, 'topology_plan': [
        {'topology': 'head_tail', 'num_designs': 1},
        {'topology': 'disulfide', 'num_designs': 2},
    ]}, {'benchmark_dir': str(references), 'peptide_chain': 'B'}, tmp_path / 'out')
    assert len(calls) == len(rows) == 3
    assert len({row['design_id'] for row in rows}) == 3
    assert sum(row['planned_topology'] == 'disulfide' for row in rows) == 2
    assert all(row['status'] == 'failed' and row['planned_bonds'] for row in rows)


def test_isopeptide_rejects_conflicting_fixed_residue_identities(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import prepare_case
    reference = write_complex(tmp_path / 'input.pdb')
    case = {'peptide_chain': 'B', 'topology': 'isopeptide',
            'bonds': [{'res1': 1, 'atom1': 'NZ', 'res2': 4, 'atom2': 'CG', 'type': 'isopeptide'}],
            'residue_constraints': [{'position': 1, 'allowed': 'C'}]}
    with pytest.raises(ValueError, match='incompatible'):
        prepare_case(reference, 'input', case, {})


def test_boltzgen_official_command_and_ranked_mmcif_manifest(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import build_command, normalize_outputs
    command, env = build_command(
        {'env': 'BoltzGen', 'conda_binary': '/opt/conda/bin/conda',
         'hf_endpoint': 'https://hf-mirror.com', 'num_designs': 6, 'budget': 3,
         'seed': 104,
         'cache_dir': str(tmp_path / 'cache'), 'disable_hf_xet': False,
         'hf_xet_high_performance': True},
        tmp_path / 'spec.yaml', tmp_path / 'run', '5', topology='disulfide')

    assert command[:5] == ['/opt/conda/bin/conda', 'run', '--no-capture-output', '-n', 'BoltzGen']
    assert command[5:8] == ['boltzgen', 'run', str(tmp_path / 'spec.yaml')]
    assert command[command.index('--protocol') + 1] == 'peptide-anything'
    assert command[command.index('--num_designs') + 1] == '6'
    assert command[command.index('--budget') + 1] == '3'
    assert command[command.index('--devices') + 1] == '1'
    assert command[command.index('--inverse_fold_avoid') + 1] == ''
    assert env['CUDA_VISIBLE_DEVICES'] == '5'
    assert env['HF_ENDPOINT'] == 'https://hf-mirror.com'
    assert env['HF_HUB_DOWNLOAD_TIMEOUT'] == '600'
    assert env['HF_XET_HIGH_PERFORMANCE'] == '1'
    assert env['HF_HOME'] == str(tmp_path / 'cache' / 'hf')
    assert env['BONDFLOW_DESIGN_SEED'] == '104'
    bootstrap = Path(env['PYTHONPATH'].split(':')[0]) / 'sitecustomize.py'
    assert bootstrap.is_file()
    assert 'torch.manual_seed(seed)' in bootstrap.read_text()

    run_dir = tmp_path / 'run'
    final = run_dir / 'final_ranked_designs' / 'final_1_designs'
    final.mkdir(parents=True)
    source = write_complex(tmp_path / 'output.pdb', chains=(('A', 'AAAA'), ('C', 'ACAA')))
    to_mmcif(source, final / 'design_000.cif')
    before_refolding = final / 'before_refolding'
    before_refolding.mkdir()
    precursor = write_complex(tmp_path / 'precursor.pdb', chains=(('A', 'AAAA'), ('C', 'AAAA')))
    to_mmcif(precursor, before_refolding / 'design_000.cif')
    rows = normalize_outputs(run_dir, tmp_path / 'designs', 'target', 'C', 1,
                             topology='head_tail', bonds=[])

    assert len(rows) == 1
    assert rows[0]['status'] == 'ok'
    assert rows[0]['peptide_chain'] == 'C'
    assert rows[0]['sequence'] == 'ACAA'
    assert rows[0]['topology_status'] == 'known'
    assert rows[0]['bonds'] == [
        {'res1': 1, 'atom1': 'N', 'res2': 4, 'atom2': 'C', 'type': 'head_tail'}
    ]
    assert Path(rows[0]['structure_path']).suffix == '.cif'
    assert Path(rows[0]['structure_path']).with_suffix('.topology.json').is_file()
    assert rows[0]['closure_status'] == 'failed'  # Geometry is deliberately open in this fixture.
    assert rows[0]['closure_error']
    assert json.loads(Path(rows[0]['structure_path']).with_suffix('.topology.json').read_text())['bonds'] == rows[0]['bonds']


def test_normalization_does_not_use_intermediates_when_ranked_files_are_missing(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import normalize_outputs

    run_dir = tmp_path / 'run'
    intermediate = run_dir / 'intermediate_designs_inverse_folded/refold_cif'
    intermediate.mkdir(parents=True)
    write_complex(intermediate / 'unfiltered.pdb', chains=(('A', 'AAAA'), ('C', 'AAAA')))
    final_dir = run_dir / 'final_ranked_designs/final_2_designs'
    before_refolding = final_dir / 'before_refolding'
    before_refolding.mkdir(parents=True)
    write_complex(before_refolding / 'rank1.pdb', chains=(('A', 'AAAA'), ('C', 'AAAA')))

    rows = normalize_outputs(run_dir, tmp_path / 'designs', 'target', 'C', 2,
                             topology='linear', budget=2)

    assert len(rows) == 2
    assert all(row['status'] == 'failed' for row in rows)
    assert all('produced 0 ranked structures' in row['error'] for row in rows)


def test_ranked_sequence_identifies_renamed_binder_even_when_old_chain_exists(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import normalize_outputs

    run_dir = tmp_path / 'run'
    ranked = run_dir / 'final_ranked_designs'
    final = ranked / 'final_1_designs'
    final.mkdir(parents=True)
    write_complex(final / 'rank1_trial.pdb', chains=(('A', 'ACAA'), ('B', 'AAAA')))
    (ranked / 'final_designs_metrics_1.csv').write_text(
        'file_name,final_rank,designed_chain_sequence\ntrial.pdb,1,ACAA\n')
    row = normalize_outputs(run_dir, tmp_path / 'designs', 'target', 'B', 1,
                            expected_length=4)[0]
    assert row['status'] == 'ok'
    assert (row['peptide_chain'], row['sequence']) == ('A', 'ACAA')


def test_boltzgen_samples_disulfide_sites_when_bonds_are_not_explicit(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import prepare_case
    reference = write_complex(tmp_path / 'target.pdb')
    prepared = prepare_case(reference, 'target', {'peptide_chain': 'B', 'receptor_chains': ['A']},
                            {'topology': 'disulfide', 'seed': 7})
    assert len(prepared['bonds']) == 1
    assert prepared['design_spec']['entities'][0]['protein']['residue_constraints'] == [
        {'position': prepared['bonds'][0]['res1'], 'allowed': 'C'},
        {'position': prepared['bonds'][0]['res2'], 'allowed': 'C'},
    ]


def test_unified_runner_dispatches_boltzgen_adapter(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import benchmark_models, boltzgen

    calls = []
    monkeypatch.setattr(boltzgen, 'run', lambda *args, **kwargs: calls.append((args, kwargs)) or [])
    dataset = {'benchmark_dir': str(tmp_path / 'inputs')}
    config = {'env': '', 'num_designs': 1}

    result = benchmark_models.run_model('boltzgen', dataset, config, tmp_path / 'out', ['3', '4'])

    assert result == []
    assert calls == [((config, dataset, tmp_path / 'out'), {'gpus': ['3', '4']})]


def test_boltzgen_spec_encodes_cysteines_without_zero_length_repeats(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import _design_sequence

    assert _design_sequence(4, [1, 4]) == 'C2C'
    assert _design_sequence(5, [2, 3]) == '1CC2'


def test_isopeptide_with_changed_endpoint_identity_remains_an_evaluable_structure(tmp_path):
    from BondFlow.experiment.model_eval.boltzgen import normalize_outputs
    run_dir = tmp_path / 'run'
    final = run_dir / 'final_ranked_designs/final_1_designs'; final.mkdir(parents=True)
    write_complex(final / 'changed.pdb', chains=(('A', 'AAAA'), ('C', 'AAAA')))
    bonds = [{'res1': 1, 'atom1': 'NZ', 'res2': 4, 'atom2': 'CG', 'type': 'isopeptide'}]
    row = normalize_outputs(run_dir, tmp_path / 'designs', 'target', 'C', 1, 'isopeptide', bonds)[0]
    assert row['status'] == 'ok' and Path(row['structure_path']).is_file()
    assert row['topology_status'] == 'invalid'
    assert row['planned_topology'] == 'isopeptide'
    assert row['planned_bonds'] == bonds
    assert row['closure_status'] == 'failed'


def test_boltzgen_rejects_cpu_device_with_gpu_requirement():
    from BondFlow.experiment.model_eval.boltzgen import build_command

    with pytest.raises(ValueError, match='requires a CUDA-capable GPU'):
        build_command({'env': ''}, 'spec.yaml', 'output', gpu='cpu')


def test_run_records_final_budget_count_not_intermediate_design_count(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import boltzgen
    reference_dir = tmp_path / 'references'
    reference_dir.mkdir()
    write_complex(reference_dir / 'target.pdb')
    prepared = {'target_id': 'target', 'reference_path': str(reference_dir / 'target.pdb'),
                'peptide_chain': 'B', 'receptor_chains': ['A'], 'binder_chain': 'C',
                'length': 4, 'topology': 'linear', 'bonds': [], 'design_spec': {'entities': []}}
    monkeypatch.setattr(boltzgen, 'prepare_case', lambda *args: prepared)
    monkeypatch.setattr(boltzgen, 'build_command',
                        lambda config, _spec, output, *_args, **_kwargs:
                        (['fake', '--output', str(output), '--budget', str(config['budget'])], {}))

    def create_outputs(command, _env, _logfile, _timeout):
        output = Path(command[command.index('--output') + 1])
        budget = int(command[command.index('--budget') + 1])
        final = output / 'final_ranked_designs' / f'final_{budget}_designs'
        final.mkdir(parents=True)
        for index in range(budget):
            write_complex(final / f'design_{index}.pdb', chains=(('A', 'AAAAAA'), ('C', 'AAAA')))

    monkeypatch.setattr(boltzgen, '_run_command', create_outputs)
    records = boltzgen.run({'env': '', 'num_designs': 10, 'budget': 3},
                           {'benchmark_dir': str(reference_dir)}, tmp_path / 'out')

    assert len(records) == 3
    assert all(record['status'] == 'ok' for record in records)
