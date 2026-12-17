"""Install the pinned official CP-Composer into an isolated prefix environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

SOURCE = 'https://github.com/jdp22/CP-Composer_final.git'
REVISION = 'e134db6e4a3f6daceae1f3b7a5df0b52d03f1e4a'
CHECKPOINT_SHA256 = 'eed3bcef300036967bbaec7bf9bb0c94f06b21bf3f4e5c5c571181280e2b7133'
NVRTC_PACKAGE = 'nvidia-cuda-nvrtc-cu11==11.8.89'


def runtime_environment(prefix):
    """Find Conda and pip CUDA libraries without modifying any environment files."""
    prefix = Path(prefix)
    libraries = [str(prefix/'lib')]
    libraries.extend(str(p/'nvidia/cuda_nvrtc/lib') for p in sorted((prefix/'lib').glob('python*/site-packages')))
    previous = os.environ.get('LD_LIBRARY_PATH')
    if previous:
        libraries.append(previous)
    return dict(os.environ,LD_LIBRARY_PATH=os.pathsep.join(libraries),PYTHONDONTWRITEBYTECODE='1')


CUDA_PROBE = '''
import json
import openmm as mm
failures = list(mm.Platform.getPluginLoadFailures())
if failures:
    raise RuntimeError('OpenMM plugin load failures: ' + repr(failures))
system = mm.System()
system.addParticle(1)
force = mm.CustomExternalForce('x*x+y*y+z*z')
force.addParticle(0, [])
system.addForce(force)
integrator = mm.VerletIntegrator(0.001)
context = mm.Context(system, integrator, mm.Platform.getPlatformByName('CUDA'))
context.setPositions([[0.1, 0, 0]])
energy = context.getState(getEnergy=True).getPotentialEnergy()
print(json.dumps({'platform': context.getPlatform().getName(), 'openmm_version': mm.__version__,
                  'energy': str(energy), 'plugin_load_failures': failures}))
'''


def _probe_cuda(python, environment):
    return subprocess.run([str(python),'-c',CUDA_PROBE],env=environment,capture_output=True,text=True)


def setup(config, *, clone_env=None):
    """Return deployment metadata; reuse an existing validated prefix when present.

    ``clone_env`` optionally points at an existing Torch/CUDA environment; Conda
    clones its files before installing OpenMM, so the source environment is never
    modified. Otherwise create a fresh Python 3.10 environment and matching wheels.
    """
    root = Path(config['root']).resolve()
    root.mkdir(parents=True,exist_ok=True)
    if not (root/'generate.py').is_file():
        staging = root/'upstream'
        subprocess.run(['git','clone',SOURCE,str(staging)],check=True)
        subprocess.run(['git','-C',str(staging),'checkout',REVISION],check=True)
        import shutil
        for item in staging.iterdir():
            if item.name != '.git':
                destination = root/item.name
                if item.is_dir():
                    shutil.copytree(item,destination,dirs_exist_ok=True)
                else:
                    shutil.copy2(item,destination)
    checkpoint = root/'checkpoints/version_325/checkpoint/epoch37_step85234.ckpt'
    if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError('Official CP-Composer checkpoint is missing or SHA256 does not match')
    env = (Path(config['python']).resolve().parent.parent
           if config.get('python') else root / 'env')
    python = (Path(config['python']).resolve()
              if config.get('python') else env / 'bin/python')
    conda = config.get('conda_binary', 'conda')
    conda_environment = os.environ.copy()
    if config.get('conda_envs_root'):
        conda_environment['CONDA_ENVS_PATH'] = str(Path(config['conda_envs_root']).expanduser())
    if not python.exists():
        command = [conda, 'create', '--prefix', str(env), '-y']
        command += ['--clone',str(clone_env)] if clone_env else ['python=3.10','pip']
        subprocess.run(command, check=True, env=conda_environment)
        if not clone_env:
            subprocess.run([str(python),'-m','pip','install','torch==2.6.0','--index-url','https://download.pytorch.org/whl/cu124'],check=True, env=conda_environment)
            subprocess.run([str(python),'-m','pip','install','torch-scatter','-f','https://data.pyg.org/whl/torch-2.6.0+cu124.html'],check=True, env=conda_environment)
            subprocess.run([str(python),'-m','pip','install','numpy<2','biopython','scipy','sympy','pyyaml','tqdm'],check=True, env=conda_environment)
    environment = runtime_environment(env)
    verify = subprocess.run([str(python),'-c','import torch,torch_scatter,openmm,pdbfixer; print(torch.__version__,openmm.__version__)'],env=environment,capture_output=True,text=True)
    if verify.returncode:
        subprocess.run([str(python),'-m','pip','install','openmm==8.2.0','pdbfixer==1.12.0'],check=True, env=conda_environment)
        subprocess.run([str(python),'-c','import torch,torch_scatter,openmm,pdbfixer'],env=environment,check=True)
    cuda = _probe_cuda(python,environment)
    if cuda.returncode:
        subprocess.run([str(python),'-m','pip','install','--no-deps',NVRTC_PACKAGE],check=True, env=conda_environment)
        environment = runtime_environment(env)
        cuda = _probe_cuda(python,environment)
    if cuda.returncode:
        raise RuntimeError('OpenMM CUDA Context probe failed after installing '+NVRTC_PACKAGE+':\n'+cuda.stdout+cuda.stderr)
    cuda_probe = json.loads(cuda.stdout.strip().splitlines()[-1])
    metadata = dict(source=SOURCE,revision=REVISION,checkpoint=str(checkpoint),checkpoint_sha256=CHECKPOINT_SHA256,
                    environment=str(env),python=str(python),runtime_adapter='BondFlow.experiment.model_eval.cp_composer',
                    cuda_probe=cuda_probe,cuda_runtime_dependency=NVRTC_PACKAGE,
                    runtime_library_path=environment['LD_LIBRARY_PATH'],
                    adapter_sha256=hashlib.sha256(Path(__file__).with_name('cp_composer.py').read_bytes()).hexdigest(),
                    source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
                                   ['generate.py','data/codesign.py','models/LDM/prompt_ldm.py',
                                    'models/LDM/diffusion/dpm_full.py','relaxer/base.py','relaxer/custom/residue.xml']},
                    adaptations=['Fixed explicit covalent endpoints replace broken environment selector and per-step random endpoints',
                                 'Explicit Cys logits fixed before sequence and sidechain decoding for configured disulfide endpoints',
                                 'CADS_sampler defaults false; optional upstream energy callbacks disabled',
                                 'torch.load(weights_only=False) for trusted official full-module checkpoint',
                                 'Zero-coordinate Gly ligand and receptor-only covariance prevent native coordinate leakage',
                                 'Official autoencoder idealize=True enables supported backbone/sidechain correction',
                                 'OpenMM force tolerance uses kJ/mol/nm; default stiffness0.1 and max_iterations10000',
                                 'Use standard CHARMM DISU instead of upstream custom CYSC template missing S-S force'])
    (root/'deployment.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--clone-env')
    args = parser.parse_args()
    print(json.dumps(setup({'root':args.root},clone_env=args.clone_env),indent=2))
