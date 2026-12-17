"""Explicit benchmark chain identity reaches each legacy model runner."""
import csv
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


RUNNERS = [
    ('afcycdesign','design_cyclic_binders_colabdesign','run_colabdesign_cycpep_benchmark.sh'),
    ('rfdiffusion_mpnn','design_cyclic_peptides_rfdiffusion_mpnn','run_rfdiffusion_mpnn_benchmark.sh'),
    ('diffpepbuilder','design_de_novo_diffpepbuilder','run_diffpepbuilder_benchmark.sh'),
    ('bondflow_cyc','build_cycpep_benchmark_configs','run_cycpep_benchmark.sh'),
]


def write_complex(path):
    lines = []
    serial = 0
    for chain,count,y in [('A',2,0.),('B',4,2.),('C',6,40.)]:
        for i in range(1,count+1):
            for atom,offset in [('N',0.),('CA',1.),('C',2.),('O',3.)]:
                serial += 1
                lines.append(f'ATOM  {serial:5d} {atom:^4s} ALA {chain}{i:4d}    {i*3.8+offset:8.3f}{y:8.3f}{0.:8.3f}  1.00 80.00           {atom[0]:>2s}\n')
        lines.append('TER\n')
    path.write_text(''.join(lines)+'END\n')


def extract(runner,tmp_path,monkeypatch,metadata):
    folder,module_name,_ = runner
    mod = importlib.import_module(f'BondFlow.experiment.model_eval.{folder}.{module_name}')
    inputs = tmp_path/'inputs';inputs.mkdir(exist_ok=True)
    write_complex(inputs/'toy.pdb')
    meta = tmp_path/'cases.json'
    if metadata is not None:
        meta.write_text(json.dumps({'toy':metadata}))
    path = str(meta) if metadata is not None else None
    if folder == 'rfdiffusion_mpnn':
        kwargs = {'case_metadata':path} if path else {}
        case = mod._build_cases(inputs,False,.25,6,4.,**kwargs)[0]
        return case.ligand_chain,case.ligand_length,case.target_chains
    if folder == 'bondflow_cyc':
        template=tmp_path/'template.yaml';template.write_text('{}\n')
        args = [module_name,'--input_dir',str(inputs),'--template_cfg',str(template),
                '--output_cfg_dir',str(tmp_path/'configs'),'--output_design_root',str(tmp_path/'designs'),
                '--guidance_mode','none','--match_ligand_length']
        if path:
            args += ['--case_metadata',path]
        monkeypatch.setattr(sys,'argv',args)
        mod.main()
        row = next(csv.DictReader((tmp_path/'configs/_summary.csv').open()))
        return row['ligand_chain'],int(row['ligand_length']),tuple(row['target_chains'].split(','))
    args = SimpleNamespace(input_path=str(inputs),input_dir=str(inputs),recursive_input=False,
                           chain_select_ratio=.25,min_chain_contacts=1.,contact_dist=4.,
                           hotspot_max_total=6,case_metadata=path)
    case = mod._make_cases(args)[0]
    return case.ligand_chain,case.ligand_length,case.target_chains


@pytest.mark.parametrize('runner',RUNNERS,ids=lambda x:x[0])
def test_explicit_peptide_and_remote_receptor_override_shortest_and_contacts(runner,tmp_path,monkeypatch):
    assert extract(runner,tmp_path,monkeypatch,{'peptide_chain':'B','receptor_chains':['C']}) == ('B',4,('C',))


@pytest.mark.parametrize('runner',RUNNERS,ids=lambda x:x[0])
def test_explicit_multiple_receptors_preserve_requested_order(runner,tmp_path,monkeypatch):
    assert extract(runner,tmp_path,monkeypatch,{'peptide_chain':'B','receptor_chains':['C','A']}) == ('B',4,('C','A'))


def test_diffpepbuilder_postprocess_reference_uses_selected_receptors(tmp_path):
    from Bio import PDB
    from BondFlow.experiment.model_eval.diffpepbuilder import design_de_novo_diffpepbuilder as mod

    source = tmp_path/'source.pdb'
    destination = tmp_path/'reference.pdb'
    write_complex(source)
    mod._write_full_complex_with_ligand_as_A(
        str(source),destination,'B',receptor_chains=('C',),
    )
    model = PDB.PDBParser(QUIET=True).get_structure('reference',destination)[0]
    assert [(chain.id,len(list(chain.get_residues()))) for chain in model] == [('A',4),('B',6)]


def test_diffpepbuilder_requests_multiple_backbone_candidates(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_models import build_command

    command = build_command(
        'diffpepbuilder', {'benchmark_dir': str(tmp_path)},
        {'samples_per_design': 8}, tmp_path / 'out', ['5'],
    )

    assert command[command.index('--samples-per-design') + 1] == '8'


def test_diffpepbuilder_prefers_a_cyclized_candidate():
    from BondFlow.experiment.model_eval.diffpepbuilder.design_de_novo_diffpepbuilder import _select_final_structure

    linear = Path('case_length_14_sample_0_final.pdb')
    cyclic = Path('case_length_14_sample_3_ss_final.pdb')

    selected, cyclized = _select_final_structure([linear, cyclic])

    assert selected == cyclic
    assert cyclized is True


def test_diffpepbuilder_fallback_is_known_linear_topology(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_models import normalize_legacy

    benchmark_dir = tmp_path / 'benchmark'
    benchmark_dir.mkdir()
    write_complex(benchmark_dir / 'target.pdb')
    output = tmp_path / 'model'
    designs = output / 'designs' / 'target'
    designs.mkdir(parents=True)
    structure = designs / 'design_000_seed0.pdb'
    write_complex(structure)
    with (output / 'designs' / '_design_summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'pdb_id', 'design_index', 'seed', 'status', 'ss_bond_built', 'output_pdb', 'error',
        ])
        writer.writeheader()
        writer.writerow(dict(pdb_id='target', design_index=0, seed=0, status='ok',
                             ss_bond_built='false', output_pdb=structure, error=''))

    records = normalize_legacy(
        'diffpepbuilder', {'benchmark_dir': str(benchmark_dir)},
        {'num_designs': 1}, output,
    )

    assert len(records) == 1
    assert records[0]['topology_status'] == 'known'
    assert records[0]['bonds'] == []
    assert records[0]['ss_bond_built'] is False
    from BondFlow.experiment.model_eval.highfold4 import make_input
    assert make_input(records[0])['bondedAtomPairs'] == []


def test_non_cyclization_other_geometry_does_not_count_as_closure():
    from BondFlow.experiment.analysis.evaluate_benchmark_designs import _has_cyclization

    assert not _has_cyclization({'other': (0.0, 0.0, 0.0, 0, 0, 1, 0)})
    assert _has_cyclization({'disulfide': (0.0, 0.0, 0.0, 0, 0, 1, 0)})


@pytest.mark.parametrize('runner',RUNNERS,ids=lambda x:x[0])
def test_no_metadata_preserves_shortest_chain_fallback(runner,tmp_path,monkeypatch):
    peptide,length,receptor = extract(runner,tmp_path,monkeypatch,None)
    assert peptide == 'A' and length == 2 and 'A' not in receptor


@pytest.mark.parametrize('runner',RUNNERS,ids=lambda x:x[0])
@pytest.mark.parametrize('metadata',[
    {'peptide_chain':'Z','receptor_chains':['C']},
    {'peptide_chain':'B','receptor_chains':['Z']},
    {'peptide_chain':'B','receptor_chains':['B','C']},
    {'peptide_chain':'B','receptor_chains':[]},
])
def test_invalid_explicit_chain_metadata_is_rejected(runner,metadata,tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='chain|receptor'):
        extract(runner,tmp_path,monkeypatch,metadata)


@pytest.mark.parametrize('runner',RUNNERS,ids=lambda x:x[0])
def test_shell_forwards_case_metadata_without_splitting_paths(runner,tmp_path):
    folder,_,shell = runner
    fakebin=tmp_path/'bin';fakebin.mkdir()
    capture=tmp_path/'captured.json'
    for command in ['conda','python']:
        executable=fakebin/command
        executable.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE"\n')
        executable.chmod(0o755)
    metadata=tmp_path/'cases with spaces.json';metadata.write_text('{}')
    script=Path(__file__).resolve().parents[1]/'experiment/model_eval'/folder/shell
    args=['bash',str(script),'--case-metadata',str(metadata),'--input-dir',str(tmp_path)]
    if folder == 'bondflow_cyc':
        args += ['--only-generate-configs','--guidance-mode','none','--output-cfg-dir',str(tmp_path/'configs')]
    result=subprocess.run(args,env={**os.environ,'PATH':str(fakebin)+os.pathsep+os.environ['PATH'],'CAPTURE':str(capture)},capture_output=True,text=True)
    assert result.returncode == 0,result.stderr+result.stdout
    argv=capture.read_text().splitlines()
    assert argv[argv.index('--case_metadata')+1] == str(metadata)
