"""Scientific contract tests; no predictor/model downloads are needed."""
import json
import inspect
from pathlib import Path
import subprocess

import numpy as np
import pytest

from BondFlow.experiment.model_eval import highfold4


def record(**updates):
    row = dict(dataset_id='d', model_id='m', target_id='t', design_id='design',
               sequence='ACGC', peptide_chain='B', bonds=[], topology_status='known', status='ok')
    row.update(updates)
    return row


def pdb(path, sequence='ACGC', chain='A', coords=None, confidence=None, missing=None):
    names = dict(A='ALA', C='CYS', G='GLY', D='ASP')
    coords = np.asarray(coords if coords is not None else [[0,0,0], [2,0,0], [2,2,0], [1,2,1]])
    confidence = confidence or [40, 60, 80, 100]
    lines=[]
    for i,(aa,xyz,b) in enumerate(zip(sequence, coords, confidence),1):
        atom = 'N' if i == missing else 'CA'
        x,y,z=xyz
        lines.append(f'ATOM  {i:5d} {atom:^4s} {names[aa]:>3s} {chain}{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{b:6.2f}           C\n')
    path.write_text(''.join(lines)+'TER\nEND\n')
    return path


def deployment(tmp_path):
    root=tmp_path/'source';root.mkdir()
    (root/'run_alphafold.py').write_text('# fixture')
    (root/'highfold4_provenance.json').write_text(json.dumps(dict(
        compatibility_patch='bondflow-polymer-v1', supported_topologies=['linear','head_to_tail','disulfide'])))
    models=tmp_path/'models'; models.mkdir();(models/'af3.bin').write_bytes(b'fixture')
    return dict(root=str(root), model_dir=str(models), python='/python/HighFold4',
                num_recycles=2, num_diffusion_samples=2)


def test_monomer_input_contains_only_sequence_and_explicit_bonds():
    row=record(bonds=[dict(res1=4,atom1='C',res2=1,atom2='N',type='head_to_tail'),
                      dict(res1=2,atom1='SG',res2=4,atom2='SG',type='disulfide')],
               structure_path='secret-generated.pdb',benchmark_path='secret-target.pdb')
    inp=highfold4.make_input(row)
    assert inp['bondedAtomPairs']==[[['A',4,'C'],['A',1,'N']],[['A',2,'SG'],['A',4,'SG']]]
    assert inp['sequences']==[{'protein':{'id':'A','sequence':'ACGC','unpairedMsa':'','pairedMsa':'','templates':[]}}]
    assert 'secret' not in json.dumps(inp)


def complex_pdb(path, receptor_sequence='ACGD'):
    receptor = pdb(path.parent / 'receptor.pdb', sequence=receptor_sequence, chain='A')
    ligand_coords = np.asarray([[12,0,0], [14,0,0], [14,2,0], [13,2,1]])
    peptide = pdb(path.parent / 'peptide.pdb', sequence='ACGC', chain='B', coords=ligand_coords)
    lines = []
    serial = 0
    for source in (receptor, peptide):
        for line in source.read_text().splitlines():
            if line.startswith('ATOM'):
                serial += 1
                lines.append(line[:6] + f'{serial:5d}' + line[11:] + '\n')
            elif line.startswith('TER'):
                lines.append('TER\n')
    path.write_text(''.join(lines) + 'END\n')
    return path


def reference_with_disulfide(path, sequence='ACGC', chain='R', alternate_sg=False):
    names = dict(A='ALA', C='CYS', G='GLY', D='ASP')
    lines = []
    serial = 0
    for index, aa in enumerate(sequence, 1):
        serial += 1
        x, y, z = index * 3.0, (index % 2) * 2.0, 0.0
        lines.append(f'ATOM  {serial:5d}  CA  {names[aa]:>3s} {chain}{index:4d}    '
                     f'{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{80.:6.2f}           C\n')
    cysteines = [index for index, aa in enumerate(sequence, 1) if aa == 'C']
    if len(cysteines) >= 2:
        for cysteine_index, (index, x) in enumerate(zip(cysteines[:2], (10.0, 12.05), strict=True)):
            alternatives = [('A', x, 0.6), ('B', 20.0, 0.4)] if alternate_sg and cysteine_index == 1 else [('', x, 1.0)]
            for altloc, atom_x, occupancy in alternatives:
                serial += 1
                lines.append(f'ATOM  {serial:5d}  SG {altloc or " "}CYS {chain}{index:4d}    '
                             f'{atom_x:8.3f}{0.:8.3f}{0.:8.3f}{occupancy:6.2f}{80.:6.2f}           S\n')
    path.write_text(''.join(lines) + 'TER\nEND\n')
    return path


def test_complex_input_includes_receptor_and_peptide_topology_without_coordinates(tmp_path):
    reference = reference_with_disulfide(tmp_path / 'reference.pdb', sequence='ACGD')
    row = record(structure_path=str(complex_pdb(tmp_path / 'complex.pdb')),
                 bonds=[dict(res1=4, atom1='C', res2=1, atom2='N', type='head_to_tail')],
                 benchmark_path=str(reference))

    inp = highfold4.make_complex_input(row)

    proteins = [item['protein'] for item in inp['sequences']]
    assert [(p['id'], p['sequence']) for p in proteins] == [('A', 'ACGD'), ('B', 'ACGC')]
    assert all(p['unpairedMsa'] == p['pairedMsa'] == '' and p['templates'] == [] for p in proteins)
    assert inp['bondedAtomPairs'] == [[['B', 4, 'C'], ['B', 1, 'N']]]
    assert str(reference) not in json.dumps(inp)
    assert 'coordinates' not in json.dumps(inp)


def test_complex_input_adds_reference_receptor_disulfides_without_coordinates(tmp_path):
    generated = complex_pdb(tmp_path / 'complex.pdb', receptor_sequence='ACGC')
    reference = reference_with_disulfide(tmp_path / 'reference.pdb', sequence='ACGC')
    row = record(structure_path=str(generated), benchmark_path=str(reference),
                 bonds=[dict(res1=4, atom1='C', res2=1, atom2='N', type='head_to_tail')])

    inp = highfold4.make_complex_input(row)

    proteins = [item['protein'] for item in inp['sequences']]
    assert [(protein['id'], protein['sequence']) for protein in proteins] == [
        ('A', 'ACGC'), ('B', 'ACGC')]
    assert inp['bondedAtomPairs'] == [
        [['A', 2, 'SG'], ['A', 4, 'SG']],
        [['B', 4, 'C'], ['B', 1, 'N']],
    ]
    serialized = json.dumps(inp)
    assert 'coordinates' not in serialized
    assert str(reference) not in serialized
    assert all(protein['unpairedMsa'] == protein['pairedMsa'] == ''
               and protein['templates'] == [] for protein in proteins)


def test_reference_disulfide_extraction_uses_selected_alternate_sg(tmp_path):
    reference = reference_with_disulfide(tmp_path / 'reference_altloc.pdb', alternate_sg=True)

    bonds = highfold4._reference_disulfide_bonds(reference, 'ACGC')

    assert bonds == [(2, 4)]


def test_complex_input_rejects_reference_without_exact_receptor_chain_match(tmp_path):
    reference = reference_with_disulfide(tmp_path / 'reference.pdb', sequence='ACGD')
    row = record(structure_path=str(complex_pdb(tmp_path / 'complex.pdb', receptor_sequence='ACGC')),
                 benchmark_path=str(reference))

    with pytest.raises(highfold4.UnsupportedTopology, match='no exact sequence match'):
        highfold4.make_complex_input(row)


def test_complex_input_requires_reference_for_multicysteine_receptor(tmp_path):
    row = record(structure_path=str(complex_pdb(tmp_path / 'complex.pdb', receptor_sequence='ACGC')))

    with pytest.raises(highfold4.UnsupportedTopology, match='reference structure is required'):
        highfold4.make_complex_input(row)


def test_complex_pose_rmsd_aligns_receptor_and_keeps_peptide_pose(tmp_path):
    receptor = np.asarray([[0,0,0], [2,0,0], [2,2,0], [1,2,1.]])
    peptide = np.asarray([[4,0,0], [5,0,0], [5,1,0], [4,1,1.]])
    rotation = np.asarray([[0,-1,0], [1,0,0], [0,0,1.]])
    translation = np.asarray([7., -3., 5.])
    predicted_receptor = receptor @ rotation + translation
    predicted_peptide = peptide @ rotation + translation

    score = highfold4.complex_pose_rmsd(receptor, predicted_receptor, peptide, predicted_peptide)
    assert score == pytest.approx(0, abs=1e-10)

    predicted_peptide = predicted_peptide.copy()
    predicted_peptide[0, 0] += 2
    score = highfold4.complex_pose_rmsd(receptor, predicted_receptor, peptide, predicted_peptide)
    assert score > 0.5


@pytest.mark.parametrize('updates, message', [
    ({'topology_status':'unknown'}, 'topology'),
    ({'bonds':None}, 'bonds'),
    ({'sequence':'ACXC'}, 'sequence'),
    ({'bonds':[dict(res1=1,atom1='NZ',res2=3,atom2='CG',type='lactam')]}, 'unsupported'),
    ({'bonds':[dict(res1=1,atom1='SG',res2=4,atom2='SG',type='disulfide')]}, 'Cys'),
    ({'bonds':[dict(res1=5,atom1='C',res2=1,atom2='N',type='head_to_tail')]}, 'range'),
    ({'bonds':[dict(res1=3,atom1='C',res2=1,atom2='N',type='head_to_tail')]}, 'unsupported'),
])
def test_invalid_topology_is_rejected(updates,message):
    with pytest.raises(ValueError,match=message): highfold4.make_input(record(**updates))


def test_kabsch_uses_ca_and_proper_rotations():
    coords=np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,3.]])
    rot=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    assert highfold4.ca_rmsd(coords,coords@rot+13)==pytest.approx(0,abs=1e-10)
    assert highfold4.ca_rmsd(coords,coords*[-1,1,1]) > .1
    with pytest.raises(ValueError):highfold4.ca_rmsd(coords,coords[:3])
    with pytest.raises(ValueError):highfold4.ca_rmsd(coords,np.full((4,3),np.nan))


def test_highfold_bucket_argument_uses_standard_sizes_and_configured_lists():
    expected = '--buckets=256,512,768,1024,1280,1536,2048,2560,3072,3584,4096,4608,5120'
    assert highfold4._bucket_argument({}) == expected
    assert highfold4._bucket_argument({'bucket_size':256}) == expected
    assert highfold4._bucket_argument({'bucket_size':512}) == (
        '--buckets=512,768,1024,1280,1536,2048,2560,3072,3584,4096,4608,5120')
    assert highfold4._bucket_argument({'buckets':[256,512]}) == '--buckets=256,512'
    with pytest.raises(ValueError, match='strictly increasing'):
        highfold4._bucket_argument({'buckets':[512,256]})


def test_unsupported_returns_empty_metrics_without_launch(tmp_path):
    result=highfold4.refold_design(record(topology_status='unknown'),{},tmp_path)
    assert result['scRMSD'] is None and result['PLDDT'] is None
    assert result['refold_status']=='unsupported'


def test_unpatched_source_is_not_silently_used(tmp_path):
    config=deployment(tmp_path)
    Path(config['root'],'highfold4_provenance.json').unlink()
    result=highfold4.refold_design(record(structure_path=str(pdb(tmp_path/'g.pdb',chain='B'))),config,tmp_path/'run')
    assert result['refold_status']=='unavailable'
    assert result['scRMSD'] is None


def install_fake_predictor(monkeypatch, outdir, *, sequence='ACGC', missing=None):
    calls=[]
    def run(cmd,**kwargs):
        calls.append((cmd,kwargs))
        # Deliberately make rank winner geometrically worse than rank loser.
        case=outdir/'prediction'/'design';case.mkdir(parents=True)
        for sample,delta in [(0,0),(1,5)]:
            sub=case/f'seed-0_sample-{sample}';sub.mkdir()
            pdb(sub/'model.cif.pdb',sequence=sequence,missing=missing,
                coords=[[0,0,0],[2,0,0],[2,2,delta],[1,2,1]],confidence=[40,60,80,100])
        (case/'ranking_scores.csv').write_text('seed,sample,ranking_score\n0,0,0.1\n0,1,0.9\n')
        return subprocess.CompletedProcess(cmd,0)
    monkeypatch.setattr(highfold4.subprocess,'run',run)
    return calls


def test_ranked_refold_is_selected_without_rmsd_cherry_picking(tmp_path,monkeypatch):
    config=deployment(tmp_path);out=tmp_path/'run'
    generated=pdb(tmp_path/'generated.pdb',chain='B')
    calls=install_fake_predictor(monkeypatch,out)
    result=highfold4.refold_design(record(structure_path=str(generated)),config,out,gpu='3')
    assert result['refold_status']=='ok', result
    assert result['scRMSD'] > .1
    assert result['PLDDT']==70
    assert 'sample-1' in result['refolded_path']
    cmd,kw=calls[0]
    assert cmd[0]=='/python/HighFold4'
    assert '--run_data_pipeline=false' in cmd and '--use_bonds=true' in cmd
    assert '--use_offsets=false' in cmd
    assert '--buckets=256,512,768,1024,1280,1536,2048,2560,3072,3584,4096,4608,5120' in cmd
    assert '--xla_gpu_enable_triton_gemm=false' in kw['env']['XLA_FLAGS']
    assert kw['env']['CUDA_VISIBLE_DEVICES']=='3'
    assert kw['env']['PYTHONNOUSERSITE']=='1'
    assert kw['env']['PYTHONPATH'].split(':')[0]==str(Path(config['root'])/'src')
    inp=json.loads((out/'input.json').read_text())
    assert len(inp['sequences'])==1 and inp['sequences'][0]['protein']['templates']==[]


def test_generated_multimodel_complex_uses_consistent_first_peptide_model(tmp_path):
    single = pdb(tmp_path / 'single.pdb', sequence='ACGC', chain='B')
    atom_lines = [line for line in single.read_text().splitlines() if line.startswith('ATOM')]
    generated = tmp_path / 'generated_multimodel.pdb'
    generated.write_text(''.join(
        f'MODEL     {model:4d}\n' + '\n'.join(atom_lines) + '\nENDMDL\n'
        for model in (1, 2)
    ) + 'END\n')

    coordinates, confidence = highfold4._read_ca(generated, 'B', 'ACGC')

    assert coordinates.shape == (4, 3)
    assert confidence.tolist() == [40, 60, 80, 100]


@pytest.mark.parametrize('sequence,missing',[('ACGD',None),('ACGC',2)])
def test_bad_predicted_mapping_never_receives_numeric_scores(tmp_path,monkeypatch,sequence,missing):
    config=deployment(tmp_path);out=tmp_path/'run'
    generated=pdb(tmp_path/'generated.pdb',chain='B')
    install_fake_predictor(monkeypatch,out,sequence=sequence,missing=missing)
    result=highfold4.refold_design(record(structure_path=str(generated)),config,out)
    assert result['refold_status']=='parse_error'
    assert result['scRMSD'] is None and result['PLDDT'] is None


def test_polymer_feature_bridge_preserves_explicit_bonds_only():
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    from types import SimpleNamespace
    fold_input=SimpleNamespace(chains=[SimpleNamespace(id='A',sequence='ACGC')],
                               bonded_atom_pairs=[(('A',4,'C'),('A',1,'N')),
                                                  (('A',2,'SG'),('A',4,'SG'))])
    batch={'residue_index':np.array([1,2,3,4,0,0]),
           'asym_id':np.array([1,1,1,1,0,0]),
           'seq_mask':np.array([1,1,1,1,0,0])}
    features=setup.polymer_bond_features(fold_input,batch)
    assert features['tokens_to_polymer_bonds:gather_idxs'][:2].tolist()==[[3,0],[1,3]]
    assert features['tokens_to_polymer_bonds:gather_mask'].sum()==4
    assert features['tokens_to_polymer_bonds:input_shape'].tolist()==[6]
    fold_input.bonded_atom_pairs=[]
    assert setup.polymer_bond_features(fold_input,batch)['tokens_to_polymer_bonds:gather_mask'].sum()==0


def test_polymer_feature_bridge_maps_cyclic_ligand_bonds_in_multichain_complex():
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    from types import SimpleNamespace
    fold_input = SimpleNamespace(
        chains=[SimpleNamespace(id='A', sequence='ACGD'), SimpleNamespace(id='B', sequence='ACGC')],
        bonded_atom_pairs=[(('B',4,'C'),('B',1,'N'))])
    batch = {'residue_index':np.array([1,2,3,4,1,2,3,4,0]),
             'asym_id':np.array([1,1,1,1,2,2,2,2,0]),
             'seq_mask':np.array([1,1,1,1,1,1,1,1,0])}

    features = setup.polymer_bond_features(fold_input, batch)

    assert features['tokens_to_polymer_bonds:gather_idxs'][0].tolist() == [7,4]
    assert features['tokens_to_polymer_bonds:gather_mask'].sum() == 2


def test_polymer_feature_bridge_rejects_interchain_bonds():
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    from types import SimpleNamespace
    fold_input = SimpleNamespace(
        chains=[SimpleNamespace(id='A', sequence='ACGD'), SimpleNamespace(id='B', sequence='ACGC')],
        bonded_atom_pairs=[(('A',1,'N'),('B',4,'C'))])
    batch = {'residue_index':np.array([1,2,3,4,1,2,3,4]),
             'asym_id':np.array([1,1,1,1,2,2,2,2]), 'seq_mask':np.ones(8)}
    with pytest.raises(ValueError, match='internal'):
        setup.polymer_bond_features(fold_input, batch)


def test_polymer_feature_bridge_fails_on_missing_residue():
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    from types import SimpleNamespace
    inp=SimpleNamespace(chains=[SimpleNamespace(id='A',sequence='ACGC')],
                        bonded_atom_pairs=[(('A',4,'C'),('A',1,'N'))])
    with pytest.raises(ValueError,match='mapping'):
        setup.polymer_bond_features(inp,{'residue_index':np.array([1,2,3]),'asym_id':np.array([1,1,1]),'seq_mask':np.ones(3)})


def test_smoke_does_not_enable_topology_when_inference_fails(tmp_path,monkeypatch):
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    from types import SimpleNamespace
    root=tmp_path/'source';root.mkdir()
    (root/'highfold4_provenance.json').write_text(json.dumps({'supported_topologies':[]}))
    def fail(*args,**kwargs): raise subprocess.CalledProcessError(1,args[0])
    monkeypatch.setattr(setup.subprocess,'run',fail)
    monkeypatch.setattr(setup,'verify_compatibility_patch',lambda _root:{},raising=False)
    args=SimpleNamespace(root=root,prefix=tmp_path/'env',model_dir=tmp_path/'models',
                         smoke_output=tmp_path/'smoke',gpu='0')
    with pytest.raises(subprocess.CalledProcessError): setup.smoke(args)
    assert json.loads((root/'highfold4_provenance.json').read_text())['supported_topologies']==[]


def test_changed_config_archives_predictions_and_honors_seed(tmp_path,monkeypatch):
    config=deployment(tmp_path);config['seed']=19
    out=tmp_path/'run';(out/'prediction').mkdir(parents=True)
    (out/'prediction'/'stale.txt').write_text('old prediction')
    generated=pdb(tmp_path/'g.pdb',chain='B')
    install_fake_predictor(monkeypatch,out)
    result=highfold4.refold_design(record(structure_path=str(generated)),config,out)
    assert result['refold_status']=='ok',result
    assert json.loads((out/'input.json').read_text())['modelSeeds']==[19]
    assert len(list(out.glob('prediction.previous-*/stale.txt')))==1


def test_parallel_download_reassembles_http_ranges(tmp_path):
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    payload=bytes(range(256))*100
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start,end=map(int,self.headers['Range'].split('=')[1].split('-'))
            piece=payload[start:end+1]
            self.send_response(206)
            self.send_header('Content-Length',str(len(piece)))
            self.end_headers();self.wfile.write(piece)
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        destination=tmp_path/'weights.bin'
        setup.download_ranges(f'http://127.0.0.1:{server.server_port}/weights',destination,len(payload),workers=4)
        assert destination.read_bytes()==payload
    finally:
        server.shutdown();server.server_close();thread.join()


def test_published_highfold4_prefixed_ranking_filename_is_supported(tmp_path):
    case=tmp_path/'prediction'/'design';case.mkdir(parents=True)
    sub=case/'seed-0_sample-0';sub.mkdir()
    structure=pdb(sub/'design_seed-0_sample-0_model.pdb')
    (case/'design_ranking_scores.csv').write_text('seed,sample,ranking_score\n0,0,0.9\n')
    assert highfold4._top_prediction(tmp_path/'prediction')==structure


def test_duplicate_generated_ca_is_parse_failure(tmp_path):
    generated=pdb(tmp_path/'g.pdb',chain='B')
    lines=generated.read_text().splitlines(True)
    lines.insert(1,lines[0])
    generated.write_text(''.join(lines))
    result=highfold4.refold_design(record(structure_path=str(generated)),{},tmp_path/'run')
    assert result['refold_status']=='parse_error'


def test_smoke_validation_never_enables_incomplete_outputs(tmp_path):
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    from types import SimpleNamespace
    root=tmp_path/'root';root.mkdir()
    marker=root/'highfold4_provenance.json';marker.write_text(json.dumps({'supported_topologies':[]}))
    args=SimpleNamespace(root=root,smoke_output=tmp_path/'smoke')
    with pytest.raises(ValueError): setup.validate_smoke(args)
    assert json.loads(marker.read_text())['supported_topologies']==[]


def test_compatibility_patch_verifier_requires_multichain_hooks(tmp_path):
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    package = tmp_path / 'src/alphafold3'
    (package / 'model/network').mkdir(parents=True)
    (package / 'data').mkdir()
    (package / 'model').mkdir(exist_ok=True)
    (package / 'highfold4_compat.py').write_text(
        '"""BondFlow explicit multichain compatibility patch; see setup_highfold4.py."""\n'
        + inspect.getsource(setup.polymer_bond_features))
    sources = {
        'data/featurisation.py': 'use_bonds: bool = True\nuse_offsets: bool = False\n'
            'validate_fold_input(fold_input)\nbatch.update(polymer_bond_features(fold_input, batch))',
        'model/features.py': 'class PolymerBondInfo:\n tokens_to_polymer_bonds: atom_layout.GatherInfo',
        'model/feat_batch.py': 'polymer_bond_info: features.PolymerBondInfo\n'
            'polymer_bond_info=features.PolymerBondInfo.from_data_dict(batch)',
        'model/pipeline/pipeline.py': 'tokens_to_polymer_bonds=atom_layout.GatherInfo( '
            'gather_idxs=np.zeros((padded_token_length, 2), dtype=np.int32)',
        'model/network/featurization.py': 'enable_cyclic_offset: bool = False\n'
            'unpublished HighFold4 cyclic offset implementation is unavailable',
    }
    for relative, content in sources.items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    fingerprints = setup.verify_compatibility_patch(tmp_path)

    assert set(fingerprints) == {
        'src/alphafold3/highfold4_compat.py',
        'src/alphafold3/data/featurisation.py',
        'src/alphafold3/model/features.py',
        'src/alphafold3/model/feat_batch.py',
        'src/alphafold3/model/pipeline/pipeline.py',
        'src/alphafold3/model/network/featurization.py',
    }
    assert all(len(value) == 64 for value in fingerprints.values())

    (package / 'data/featurisation.py').write_text('use_bonds: bool = True')
    with pytest.raises(ValueError, match='multichain'):
        setup.verify_compatibility_patch(tmp_path)


def test_successful_complex_smoke_upgrades_deployment_provenance(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    root = tmp_path / 'source'
    root.mkdir()
    marker = root / 'highfold4_provenance.json'
    marker.write_text(json.dumps({'compatibility_patch':'bondflow-polymer-v1',
                                  'supported_topologies':[]}))
    fingerprints = {'src/alphafold3/highfold4_compat.py':'a' * 64}
    monkeypatch.setattr(setup, 'verify_compatibility_patch', lambda _root: fingerprints, raising=False)
    output = tmp_path / 'smoke'
    inputs = output / 'inputs'
    inputs.mkdir(parents=True)
    (output / 'predictor.log').write_text('Done running 4 fold jobs.')
    cases = [
        ('linear', []),
        ('head_to_tail', [dict(res1=6, atom1='C', res2=1, atom2='N', type='head_to_tail')]),
        ('disulfide', [dict(res1=2, atom1='SG', res2=5, atom2='SG', type='disulfide')]),
    ]

    def write_prediction(name, chains):
        case = output / 'prediction' / name
        sample = case / 'seed-0_sample-0'
        sample.mkdir(parents=True)
        atom_lines = []
        for chain_id, sequence in chains:
            coordinates = np.asarray([[i * 3., (i % 2) * 2., i % 3] for i in range(len(sequence))])
            structure = pdb(tmp_path / f'{name}_{chain_id}.pdb', sequence=sequence, chain=chain_id,
                            coords=coordinates, confidence=[80] * len(sequence))
            atom_lines.extend(line for line in structure.read_text().splitlines() if line.startswith('ATOM'))
        (sample / f'{name}_model.pdb').write_text('\n'.join(atom_lines) + '\nTER\nEND\n')
        (case / f'{name}_ranking_scores.csv').write_text('seed,sample,ranking_score\n0,0,0.9\n')

    for name, bonds in cases:
        row = record(design_id=name, sequence='ACGGCG', bonds=bonds)
        (inputs / f'{name}.json').write_text(json.dumps(highfold4.make_input(row)))
        write_prediction(name, [('A', 'ACGGCG')])
    complex_row = record(design_id='complex_head_to_tail', sequence='ACGGCG',
                         bonds=cases[1][1])
    complex_input = highfold4.make_complex_input(complex_row,
        receptor_chains=[dict(source_chain='R', sequence='ACGD')])
    (inputs / 'complex_head_to_tail.json').write_text(json.dumps(complex_input))
    write_prediction('complex_head_to_tail', [('A', 'ACGD'), ('B', 'ACGGCG')])

    setup.validate_smoke(SimpleNamespace(root=root, smoke_output=output))

    provenance = json.loads(marker.read_text())
    assert provenance['compatibility_patch'] == 'bondflow-polymer-v2'
    assert provenance['complex_supported'] is True
    assert provenance['deployed_compatibility_sha256'] == fingerprints
    assert provenance['compatibility_changes']['src/alphafold3/highfold4_compat.py']['after'] == 'a' * 64


def test_smoke_validation_requires_each_requested_topology(tmp_path):
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    from types import SimpleNamespace
    output=tmp_path/'smoke';inputs=output/'inputs';inputs.mkdir(parents=True)
    (output/'predictor.log').write_text('Done running 4 fold jobs.')
    for name in ('linear','head_to_tail','disulfide'):
        inp=highfold4.make_input(record(design_id=name,sequence='ACGGCG'))
        (inputs/f'{name}.json').write_text(json.dumps(inp))
    complex_input=highfold4.make_complex_input(
        record(design_id='complex_head_to_tail',sequence='ACGGCG',
               bonds=[dict(res1=6,atom1='C',res2=1,atom2='N',type='head_to_tail')]),
        receptor_chains=[dict(source_chain='R',sequence='ACGD')])
    (inputs/'complex_head_to_tail.json').write_text(json.dumps(complex_input))
    with pytest.raises(ValueError,match='topology'):
        setup.validate_smoke(SimpleNamespace(root=tmp_path/'root',smoke_output=output))


def test_weight_download_rejects_same_size_corruption_before_decompression(tmp_path,monkeypatch):
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    import hashlib
    monkeypatch.setattr(setup,'WEIGHTS_SIZE',3,raising=False)
    monkeypatch.setattr(setup,'WEIGHTS_SHA256',hashlib.sha256(b'yes').hexdigest(),raising=False)
    (tmp_path/'af3.bin.zst').write_bytes(b'bad')
    with pytest.raises(ValueError,match='checksum'):
        setup.download_weights(tmp_path)


def test_setup_rejects_corrupt_existing_decompressed_weights(tmp_path,monkeypatch):
    from BondFlow.experiment.model_eval import setup_highfold4 as setup
    import hashlib
    monkeypatch.setattr(setup,'WEIGHTS_SIZE',3)
    monkeypatch.setattr(setup,'WEIGHTS_SHA256',hashlib.sha256(b'yes').hexdigest())
    monkeypatch.setattr(setup,'WEIGHTS_UNCOMPRESSED_SHA256',hashlib.sha256(b'yes').hexdigest(),raising=False)
    (tmp_path/'af3.bin.zst').write_bytes(b'yes')
    (tmp_path/'af3.bin').write_bytes(b'bad')
    with pytest.raises(ValueError,match='checksum'):
        setup.download_weights(tmp_path)
