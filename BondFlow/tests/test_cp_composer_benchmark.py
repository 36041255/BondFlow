import gzip
import importlib
import json
from pathlib import Path

import pytest


def adapter():
    try:
        return importlib.import_module('BondFlow.experiment.model_eval.cp_composer')
    except ModuleNotFoundError:
        pytest.fail('CP-Composer adapter is missing')


def fixture(path):
    lines = []
    serial = 0
    for chain, count, y in [('A', 3, 0), ('C', 3, 4), ('B', 6, 2)]:
        for i in range(count):
            for atom, dx in [('N', 0), ('CA', 1), ('C', 2), ('O', 3)]:
                serial += 1
                lines.append(f'ATOM  {serial:5d} {atom:^4s} ALA {chain}{i+1:4d}    {i*3.8+dx:8.3f}{y:8.3f}{0.:8.3f}  1.00 20.00           {atom[0]:>2s}\n')
        lines.append('TER\n')
    path.write_text(''.join(lines)+'END\n')
    return path


def test_prepare_mmap_uses_all_receptor_chains_and_dummy_ligand(tmp_path):
    mod = adapter()
    pdb = fixture(tmp_path/'complex.pdb')
    result = mod.prepare_case(pdb, {'peptide_chain': 'B', 'receptor_chains': ['A', 'C']},
                              {'topology': 'head_tail'}, tmp_path/'prepared')
    rec, lig = json.loads(gzip.decompress((tmp_path/'prepared/processed/data.bin').read_bytes()))
    assert len(rec) == 6 and len(lig) == 6
    assert all(block[0] == 'GLY' for block in lig)
    assert all(atom[1] == [0., 0., 0.] for block in lig for atom in block[1])
    assert result['receptor_chains'] == ['A', 'C']
    assert result['bonds'] == [{'res1': 1, 'atom1': 'N', 'res2': 6, 'atom2': 'C', 'type': 'head_tail'}]
    assert (tmp_path/'prepared/pdbs/complex.pdb').is_file()


def test_disulfide_sites_are_sampled_when_not_explicit_and_fixed_when_provided(tmp_path):
    mod = adapter()
    pdb = fixture(tmp_path/'complex.pdb')
    sampled = mod.prepare_case(pdb, {'peptide_chain':'B', 'seed':12},
                               {'topology':'disulfide'}, tmp_path/'sampled')
    assert len(sampled['bonds']) == 1
    assert abs(sampled['bonds'][0]['res1'] - sampled['bonds'][0]['res2']) >= 3
    bonds = [{'res1':2,'atom1':'SG','res2':6,'atom2':'SG','type':'disulfide'}]
    result = mod.prepare_case(pdb, {'peptide_chain':'B','bonds':bonds},
                              {'topology':'disulfide'}, tmp_path/'good')
    assert result['bonds'] == bonds


def test_linear_precursor_cannot_pass_physical_closure_validation(tmp_path):
    mod = adapter()
    pdb = fixture(tmp_path/'linear.pdb')
    with pytest.raises(ValueError, match='closure'):
        mod.validate_closure(pdb, 'B', [{'res1':1,'atom1':'N','res2':6,'atom2':'C','type':'head_tail'}])


def test_close_geometry_without_covalent_connectivity_is_rejected(tmp_path):
    mod = adapter()
    pdb = fixture(tmp_path/'near.pdb')
    lines = pdb.read_text().splitlines()
    n_id = c_id = None
    for i,line in enumerate(lines):
        if line.startswith('ATOM') and line[21] == 'B':
            if int(line[22:26]) == 1 and line[12:16].strip() == 'N':
                n_id = int(line[6:11])
            if int(line[22:26]) == 6 and line[12:16].strip() == 'C':
                c_id = int(line[6:11])
                lines[i] = line[:30]+f'{1.33:8.3f}{2.:8.3f}{0.:8.3f}'+line[54:]
    pdb.write_text('\n'.join(lines)+'\n')
    bonds = [{'res1':1,'atom1':'N','res2':6,'atom2':'C','type':'head_tail'}]
    with pytest.raises(ValueError,match='CONECT'):
        mod.validate_closure(pdb,'B',bonds)
    with pdb.open('a') as handle:
        handle.write(f'CONECT{n_id:5d}{c_id:5d}\n')
    assert mod.validate_closure(pdb,'B',bonds) == pytest.approx([1.33],abs=.001)


def test_run_preserves_requested_failure_count_and_does_not_emit_structures(tmp_path):
    mod = adapter()
    inputs = tmp_path/'inputs';inputs.mkdir()
    fixture(inputs/'one.pdb')
    result = mod.run({'root':str(tmp_path/'absent_model'),'topology':'unsupported','num_designs':2},
                     {'benchmark_dir':str(inputs),'peptide_chain':'B'},tmp_path/'out')
    assert len(result) == 2
    assert all(row['status'] == 'failed' and not row['structure_path'] for row in result)
    assert all('Unsupported' in row['error'] for row in result)


def test_fixed_condition_does_not_resample_disulfide_sites():
    mod = adapter()
    torch = pytest.importorskip('torch')
    class Diffusion:
        def _get_edge_dist(self, coordinates, edges, mask):
            return torch.zeros(edges.shape[1])
        def guidance_dist_rbf(self, distances):
            return distances[:,None]
    condition = mod.make_condition(Diffusion(), 'disulfide',
        [{'res1':2,'atom1':'SG','res2':6,'atom2':'SG','type':'disulfide'}])
    mask = torch.tensor([False]*3+[True]*6)
    args = (torch.zeros(6,20), torch.zeros(9,dtype=torch.long), mask, torch.zeros(9,14,3), torch.ones(9,14,dtype=torch.bool))
    for _ in range(3):
        selected, features, edges, _ = condition(*args)
        assert selected.tolist() == [4,8]
        assert edges.tolist() == [[4,8],[8,4]]
        assert features[4,4] == features[8,4] == 1


def test_relaxer_receives_force_tolerance_in_force_units():
    mod = adapter()
    assert hasattr(mod, 'make_relaxer'), 'OpenMM tolerance compatibility adapter is missing'
    class Unit:
        kilojoules_per_mole = 10.
        nanometer = 2.
    class Relaxer:
        def __init__(self, **kwargs):
            self.options = kwargs
    assert mod.make_relaxer(Relaxer, {'relax_iterations':250}, Unit).options == {
        'max_iterations':250,'tolerance':5.,'stiffness':0.1}


def test_disulfide_minimizer_uses_standard_charmm_disu_template(tmp_path):
    mod = adapter()
    assert hasattr(mod,'configure_standard_forcefield'), 'Incorrect upstream CYSC template is still active'
    class Base:
        custom_xml = 'upstream_bad_cys.xml'
    mod.configure_standard_forcefield(Base,tmp_path)
    assert Path(Base.custom_xml).read_text().strip() == '<ForceField/>'


def test_cysteine_constraints_apply_before_sequence_and_sidechain_decoding():
    mod = adapter()
    assert hasattr(mod,'constrain_cysteine_decoder'), 'Constrained cysteine decoder is missing'
    torch = pytest.importorskip('torch')
    class Autoencoder:
        seq_linear = torch.nn.Identity()
        s_map = torch.arange(24)
    autoencoder = Autoencoder()
    # The VOCAB cysteine ID is passed explicitly; no native sequence is consulted.
    handle = mod.constrain_cysteine_decoder(autoencoder,[2,6],6,cysteine_vocab_id=5)
    logits = torch.zeros(6,24)
    logits[:,1] = 10
    result = autoencoder.seq_linear(logits)
    assert result.argmax(-1).tolist() == [1,5,1,1,1,5]
    assert logits.argmax(-1).tolist() == [1]*6
    handle.remove()


def test_sampler_uses_official_backbone_and_sidechain_idealization():
    mod = adapter()
    assert hasattr(mod,'configure_idealization'), 'Official geometry correction is missing'
    class Autoencoder:
        def test(self, coordinates, *, idealize=False):
            return 'physical' if idealize else coordinates
    autoencoder = Autoencoder()
    mod.configure_idealization(autoencoder)
    assert autoencoder.test('clashing') == 'physical'


@pytest.mark.parametrize('receptors,error',[
    ([], 'nonempty'), (['A','A'], 'duplicate'), (['Z'], 'missing'), (['B'], 'overlap'),
])
def test_invalid_explicit_receptors_never_fall_back_to_inference(tmp_path,receptors,error):
    mod = adapter()
    pdb = fixture(tmp_path/'complex.pdb')
    with pytest.raises(ValueError,match=error):
        mod.prepare_case(pdb,{'peptide_chain':'B','receptor_chains':receptors},
                         {'topology':'head_tail'},tmp_path/'prepared')


def test_run_merges_dataset_receptors_and_keeps_case_overrides(tmp_path,monkeypatch):
    mod = adapter()
    inputs=tmp_path/'inputs';inputs.mkdir()
    fixture(inputs/'one.pdb');fixture(inputs/'two.pdb')
    seen=[]
    def fake_worker(command,**kwargs):
        spec=json.loads(Path(command[-1]).read_text())
        seen.append(spec['metadata']['receptor_chains'])
        Path(spec['result_file']).write_text('')
    monkeypatch.setattr(mod.subprocess,'run',fake_worker)
    mod.run({'root':str(tmp_path),'python':'python','topology':'head_tail','num_designs':1},
            {'benchmark_dir':str(inputs),'peptide_chain':'B','receptor_chains':['C'],
             'cases':{'two':{'receptor_chains':['A']}}},tmp_path/'out')
    assert seen == [['C'],['A']]


def test_run_dispatches_one_design_per_topology_job(tmp_path, monkeypatch):
    mod = adapter()
    from BondFlow.experiment.model_eval import setup_cp_composer
    inputs = tmp_path / 'inputs'; inputs.mkdir()
    fixture(inputs / 'target.pdb')
    prepared = []
    used_gpus = []

    def fake_prepare(pdb, case, config, work):
        prepared.append((case['topology'], config['num_designs']))
        work.mkdir(parents=True, exist_ok=True)
        return {'target_id': Path(pdb).stem, 'source_pdb': str(pdb), 'peptide_chain': 'B',
                'receptor_chains': ['A'], 'length': 6, 'topology': case['topology'],
                'bonds': case.get('bonds', []), 'mmap_dir': str(work / 'processed')}

    def fake_worker(command, **kwargs):
        used_gpus.append(kwargs['env']['CUDA_VISIBLE_DEVICES'])
        spec = json.loads(Path(command[-1]).read_text())
        metadata = spec['metadata']
        count = spec['config']['num_designs']
        rows = [{'target_id': metadata['target_id'], 'design_id': f"{metadata['topology']}_{spec['config']['seed']}_{i}",
                 'planned_topology': metadata['topology'], 'topology_type': metadata['topology'],
                 'status': 'failed', 'structure_path': '', 'bonds': metadata['bonds']}
                for i in range(count)]
        Path(spec['result_file']).write_text(''.join(json.dumps(row) + '\n' for row in rows))

    monkeypatch.setattr(mod, 'prepare_case', fake_prepare)
    monkeypatch.setattr(setup_cp_composer, 'runtime_environment', lambda _prefix: {})
    monkeypatch.setattr(mod.subprocess, 'run', fake_worker)
    rows = mod.run({'root': str(tmp_path), 'python': str(tmp_path / 'env/bin/python'),
                    'num_designs': 4, 'topology_plan': [
                        {'topology': 'head_tail', 'num_designs': 2},
                        {'topology': 'disulfide', 'num_designs': 2},
                    ]}, {'benchmark_dir': str(inputs), 'peptide_chain': 'B'}, tmp_path / 'out',
                    gpus=['5', '6'])

    assert prepared == [('head_tail', 1), ('head_tail', 1),
                        ('disulfide', 1), ('disulfide', 1)]
    assert len(rows) == 4
    assert len({row['design_id'] for row in rows}) == 4
    assert sum(row['planned_topology'] == 'head_tail' for row in rows) == 2
    assert sum(row['planned_topology'] == 'disulfide' for row in rows) == 2
    assert set(used_gpus) == {'5', '6'}


def test_empty_dataset_receptors_produce_failures_instead_of_inference(tmp_path):
    mod=adapter()
    inputs=tmp_path/'inputs';inputs.mkdir();fixture(inputs/'one.pdb')
    rows=mod.run({'root':str(tmp_path),'num_designs':2},
                 {'benchmark_dir':str(inputs),'peptide_chain':'B','receptor_chains':[]},tmp_path/'out')
    assert len(rows) == 2
    assert all(row['status'] == 'failed' and 'nonempty' in row['error'] for row in rows)


def setup_fixture(tmp_path,monkeypatch):
    from BondFlow.experiment.model_eval import setup_cp_composer as mod
    checkpoint=tmp_path/'checkpoints/version_325/checkpoint/epoch37_step85234.ckpt'
    checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(b'checkpoint')
    monkeypatch.setattr(mod,'CHECKPOINT_SHA256',mod.hashlib.sha256(b'checkpoint').hexdigest())
    for name in ['generate.py','data/codesign.py','models/LDM/prompt_ldm.py',
                 'models/LDM/diffusion/dpm_full.py','relaxer/base.py','relaxer/custom/residue.xml','env/bin/python']:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.touch()
    (tmp_path/'env/lib/python3.10/site-packages').mkdir(parents=True)
    return mod


def test_setup_repairs_nvrtc_after_real_cuda_probe_failure(tmp_path,monkeypatch):
    from types import SimpleNamespace
    mod=setup_fixture(tmp_path,monkeypatch)
    calls=[];probes=[]
    monkeypatch.setenv('LD_LIBRARY_PATH','/user/custom/lib')
    def fake_run(command,**kwargs):
        calls.append((command,kwargs))
        if '-c' in command and 'Context' in command[-1]:
            probes.append((command,kwargs))
            if len(probes) == 1:
                return SimpleNamespace(returncode=1,stdout='',stderr='libnvrtc.so.11.2: cannot open shared object')
            return SimpleNamespace(returncode=0,stdout=json.dumps({'platform':'CUDA','plugin_load_failures':[]}),stderr='')
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(mod.subprocess,'run',fake_run)
    metadata=mod.setup({'root':str(tmp_path)},clone_env=None)
    assert len(probes) == 2
    assert any('nvidia-cuda-nvrtc-cu11==11.8.89' in command for command,_ in calls)
    library_path=probes[-1][1]['env']['LD_LIBRARY_PATH'].split(':')
    assert str(tmp_path/'env/lib') in library_path
    assert any(path.endswith('/nvidia/cuda_nvrtc/lib') for path in library_path)
    assert '/user/custom/lib' in library_path
    assert 'getPluginLoadFailures' in probes[-1][0][-1]
    assert metadata['cuda_probe']['platform'] == 'CUDA'


def test_setup_uses_configured_python_prefix(tmp_path, monkeypatch):
    from types import SimpleNamespace
    mod = setup_fixture(tmp_path, monkeypatch)
    configured_python = tmp_path / 'shared-conda' / 'CPComposer' / 'bin' / 'python'
    configured_python.parent.mkdir(parents=True)
    configured_python.touch()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if '-c' in command and 'Context' in command[-1]:
            return SimpleNamespace(returncode=0,
                                   stdout=json.dumps({'platform': 'CUDA', 'plugin_load_failures': []}),
                                   stderr='')
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(mod.subprocess, 'run', fake_run)
    metadata = mod.setup({'root': str(tmp_path), 'python': str(configured_python)})

    assert metadata['python'] == str(configured_python)
    assert metadata['environment'] == str(configured_python.parent.parent)
    assert all(str(configured_python) in command for command in calls if '-c' in command)


def test_setup_fails_with_cuda_plugin_diagnostics_after_install(tmp_path,monkeypatch):
    from types import SimpleNamespace
    mod=setup_fixture(tmp_path,monkeypatch)
    def fake_run(command,**kwargs):
        if '-c' in command and 'Context' in command[-1]:
            return SimpleNamespace(returncode=1,stdout='',stderr='CUDA plugin load failed: missing libnvrtc.so.11.2')
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(mod.subprocess,'run',fake_run)
    with pytest.raises(RuntimeError,match='libnvrtc.so.11.2'):
        mod.setup({'root':str(tmp_path)})
    assert not (tmp_path/'deployment.json').exists()


def test_setup_reuses_a_working_environment_without_installing_packages(tmp_path,monkeypatch):
    from types import SimpleNamespace
    mod=setup_fixture(tmp_path,monkeypatch)
    calls=[]
    def fake_run(command,**kwargs):
        calls.append(command)
        assert '-c' in command,'A working environment must only be probed'
        return SimpleNamespace(returncode=0,stdout=json.dumps({'platform':'CUDA','plugin_load_failures':[]}),stderr='')
    monkeypatch.setattr(mod.subprocess,'run',fake_run)
    for _ in range(2):
        assert mod.setup({'root':str(tmp_path)})['cuda_probe']['platform'] == 'CUDA'
    assert len(calls) == 4


def test_worker_gets_isolated_cuda_library_paths(tmp_path,monkeypatch):
    mod=adapter()
    inputs=tmp_path/'inputs';inputs.mkdir();fixture(inputs/'one.pdb')
    python=tmp_path/'env/bin/python';python.parent.mkdir(parents=True);python.touch()
    seen=[]
    def fake_run(command,**kwargs):
        seen.append(kwargs['env'])
        spec=json.loads(Path(command[-1]).read_text());Path(spec['result_file']).write_text('')
    monkeypatch.setattr(mod.subprocess,'run',fake_run)
    mod.run({'root':str(tmp_path),'topology':'head_tail'},
            {'benchmark_dir':str(inputs),'peptide_chain':'B'},tmp_path/'out')
    assert str(tmp_path/'env/lib') in seen[0]['LD_LIBRARY_PATH'].split(':')


def test_adapter_remains_executable_as_a_worker_script():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, str(Path(adapter().__file__))], capture_output=True, text=True)
    assert 'Use run(config' in result.stderr
    assert 'ImportError' not in result.stderr


def test_partial_worker_results_survive_subprocess_failure(tmp_path, monkeypatch):
    mod = adapter()
    inputs = tmp_path / 'inputs'; inputs.mkdir(); fixture(inputs / 'one.pdb')

    calls = []

    def failing_worker(command, **_kwargs):
        calls.append(command)
        spec = json.loads(Path(command[-1]).read_text())
        if len(calls) == 1:
            row = {'target_id': 'one', 'design_id': 'already_generated', 'status': 'ok',
                   'structure_path': '/example/candidate.pdb', 'sequence': 'AAAAAA', 'bonds': []}
            Path(spec['result_file']).write_text(json.dumps(row) + '\n')
        raise mod.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(mod.subprocess, 'run', failing_worker)
    rows = mod.run({'root': str(tmp_path), 'python': 'python', 'num_designs': 2},
                   {'benchmark_dir': str(inputs), 'peptide_chain': 'B'}, tmp_path / 'out')
    assert len(rows) == 2
    assert rows[0]['design_id'] == 'already_generated'
    assert rows[0]['status'] == 'ok'
    assert rows[1]['status'] == 'failed'


def test_failed_closure_keeps_a_parseable_candidate_for_independent_metrics(tmp_path):
    mod = adapter()
    candidate = fixture(tmp_path / 'failed_closure.pdb')
    bonds = [{'res1': 1, 'atom1': 'N', 'res2': 6, 'atom2': 'C', 'type': 'head_tail'}]
    row = {'status': 'failed', 'structure_path': '', 'sequence': 'AAAAAA', 'peptide_chain': 'B',
           'bonds': bonds, 'topology_status': 'known', 'planned_topology': 'head_tail'}
    mod.preserve_failed_closure(row, candidate, tmp_path / 'precursor.pdb', ValueError('closure distance too long'))
    assert row['status'] == 'ok'
    assert row['structure_path'] == str(candidate)
    assert row['closure_status'] == 'failed'
    assert row['bonds'] == bonds
