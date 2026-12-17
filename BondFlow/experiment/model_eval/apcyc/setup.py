"""Pinned APCyc deployment and access-aware preflight.

Credentials are read only from HF_TOKEN / an existing Hugging Face login and are
never written into commands, manifests, provenance or exception messages.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

from .adapter import MODEL_REPO, MODEL_REVISION, REPO_ROOT, SOURCE_REVISION, sha256

SOURCE_REPO = 'HKUSTGZ-ML4Health-Lab/APCyc'
MODEL_FILE = 'weights/apcyc-base.pt'
CPSEA_REPO = 'YZY010418/CPSea'
CPSEA_REVISION = '7333dd3656147c4b172837927260ff3e2bb5debb'


def _write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def environment_python(config):
    if config.get('python'):
        return Path(config['python']).resolve()
    name = config.get('env', 'APCyc')
    if not name or name in {'none', 'system'}:
        return Path(sys.executable)
    candidate = Path(name).expanduser()
    if candidate.is_absolute():
        return candidate / 'bin/python'
    roots = [Path.home() / '.conda/envs', Path(sys.prefix).parent / 'envs',
             Path('/home/miniconda3/miniconda3/envs')]
    return next((r / name / 'bin/python' for r in roots if (r / name / 'bin/python').is_file()), roots[0] / name / 'bin/python')


def cpsea_relax_dir(config):
    value = config.get('cpsea_relax_dir') or config.get('cpsea_root')
    if not value:
        return None
    root = Path(value).resolve()
    for candidate in [root, root / 'PostProcess/Relax', root / 'Model_Generation_and_Evaluation/PostProcess/Relax']:
        if (candidate / 'base_model.py').is_file():
            return candidate
    return root / 'Model_Generation_and_Evaluation/PostProcess/Relax'


def bundle_filename(bundle, root):
    try:
        return Path(bundle).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(bundle).name


def preflight(config):
    """Inspect local assets and verify a complete runtime without network access."""
    root = Path(config.get('root', REPO_ROOT / 'external/APCyc')).resolve()
    bundle = Path(config.get('bundle', root / MODEL_FILE)).resolve()
    python = environment_python(config)
    cpsea = cpsea_relax_dir(config)
    source = {'status': 'missing', 'repo': SOURCE_REPO, 'revision': SOURCE_REVISION, 'root': str(root)}
    if (root / 'source_provenance.json').is_file():
        source.update(json.loads((root / 'source_provenance.json').read_text()))
        expected = source.get('files', {})
        bad = [name for name, digest in expected.items()
               if not (root / name).is_file() or sha256(root / name) != digest]
        source['status'] = 'verified' if expected and not bad else 'modified_or_incomplete'
        source['mismatches'] = bad
    elif (root / 'apcyc/sample.py').is_file():
        source['status'] = 'present_unverified'
    weights = dict(status='available' if bundle.is_file() else 'gated_weights_missing', repo=MODEL_REPO,
                   revision=config.get('model_revision', MODEL_REVISION), filename=bundle_filename(bundle, root),
                   path=str(bundle), sha256=sha256(bundle) if bundle.is_file() else None,
                   access='local bundle' if bundle.is_file() else 'auto-gated; explicit account agreement is required',
                   action=None if bundle.is_file() else 'Obtain access at https://huggingface.co/qiaoqian0214/APCyc then set HF_TOKEN and use --download-weights.')
    closure = dict(status='external_dependency_missing', cpsea_relax_dir=str(cpsea) if cpsea else None,
                   relax_python=str(config.get('relax_python') or python),
                   required=['CPSea PostProcess/Relax/base_model.py', 'CPSea force-field XML', 'OpenMM', 'PDBFixer'],
                   note='No generator bundle is needed to verify closure dependency imports.')
    if cpsea and (cpsea / 'base_model.py').is_file():
        closure['status'] = 'source_present_runtime_unverified'
        closure['base_model_sha256'] = sha256(cpsea / 'base_model.py')
        closure['xml_sha256'] = {str(p.relative_to(cpsea)): sha256(p) for p in sorted(cpsea.rglob('*.xml'))}
    environment = dict(status='present_imports_unverified' if python.is_file() else 'missing', python=str(python))
    if (source['status'] == 'verified' and weights['status'] == 'available' and python.is_file()
            and closure.get('base_model_sha256') and closure.get('xml_sha256')):
        runtime, runtime_closure = verify_runtime(config, root)
        environment.update(runtime)
        closure.update(runtime_closure)
    ready = (source['status'] == 'verified' and weights['status'] == 'available'
             and environment['status'] == closure['status'] == 'verified')
    return dict(source=source, weights=weights, environment=environment, closure=closure, ready=ready)


def install_source(root):
    """Fetch only the pinned official code closure, verifying every CDN SHA256."""
    root = Path(root).resolve()
    if (root / '.git').exists():
        raise ValueError('Refusing to replace an existing git checkout; use a separate root')
    index_url = f'https://data.jsdelivr.com/v1/package/gh/{SOURCE_REPO}@{SOURCE_REVISION}'
    tree = json.loads(urllib.request.urlopen(index_url, timeout=30).read())
    def walk(items, prefix=''):
        for item in items:
            name = prefix + item['name']
            if item['type'] == 'directory':
                yield from walk(item['files'], name + '/')
            elif not name.startswith(('website/', 'assets/', '.github/')):
                yield name, item['hash']
    files = dict(walk(tree['files']))
    def fetch(item):
        name, encoded_hash = item
        path = root / name
        expected = base64.b64decode(encoded_hash).hex()
        if path.is_file() and sha256(path) == expected:
            return name, expected
        data = urllib.request.urlopen(f'https://cdn.jsdelivr.net/gh/{SOURCE_REPO}@{SOURCE_REVISION}/{name}', timeout=45).read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Pinned source checksum mismatch: {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.partial')
        temporary.write_bytes(data)
        temporary.replace(path)
        return name, expected
    with ThreadPoolExecutor(max_workers=8) as pool:
        checksums = dict(pool.map(fetch, files.items()))
    provenance = dict(repo=SOURCE_REPO, revision=SOURCE_REVISION, transport='jsDelivr pinned GitHub CDN',
                      source_url=f'https://github.com/{SOURCE_REPO}/tree/{SOURCE_REVISION}', files=checksums,
                      files_sha256=hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest())
    _write(root / 'source_provenance.json', provenance)
    return provenance


def patch_cpsea_chain(path):
    """Make pinned CPSea compatible with APCyc's ligand_chain constructor.

    Upstream hardcodes chain L and lacks that constructor keyword. Preserve its
    original bytes and record both digests; no force-field or chemistry changes.
    """
    path = Path(path)
    backup = path.with_suffix(path.suffix + '.upstream')
    original = backup.read_text() if backup.is_file() else path.read_text()
    old = "def __init__(self, tolerance=2.39*unit.kilocalories_per_mole, platform='CPU'):"
    if old not in original or "if chain.id == 'L': continue" not in original:
        raise ValueError('Unknown CPSea source; refusing unverified compatibility patch')
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    patched = original.replace(old, old.replace("platform='CPU'", "platform='CPU', ligand_chain='L'"))
    patched = patched.replace('self.platform = platform', 'self.platform = platform\n        self.ligand_chain = ligand_chain')
    patched = patched.replace("if chain.id == 'L': continue", 'if chain.id == self.ligand_chain: continue')
    path.write_text(patched)
    return dict(upstream_sha256=sha256(backup), patched_sha256=sha256(path),
                patch='Accept ligand_chain and freeze all other chains; preserve upstream CPU/OpenMM protocol')


def install_cpsea(root):
    root = Path(root).resolve()
    tree = json.loads(urllib.request.urlopen(f'https://data.jsdelivr.com/v1/package/gh/{CPSEA_REPO}@{CPSEA_REVISION}', timeout=30).read())
    def walk(items, prefix=''):
        for item in items:
            name = prefix + item['name']
            if item['type'] == 'directory':
                yield from walk(item['files'], name + '/')
            elif name.startswith('Model_Generation_and_Evaluation/PostProcess/Relax/') or name in {'README.md', 'LICENSE', 'LICENSE.txt', 'Model_Generation_and_Evaluation/README.md'}:
                yield name, item['hash']
    checksums = {}
    for name, encoded in walk(tree['files']):
        path = root / name
        expected = base64.b64decode(encoded).hex()
        original = path.with_suffix(path.suffix + '.upstream')
        if not (original.is_file() and sha256(original) == expected) and not (path.is_file() and sha256(path) == expected):
            data = urllib.request.urlopen(f'https://cdn.jsdelivr.net/gh/{CPSEA_REPO}@{CPSEA_REVISION}/{name}', timeout=30).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f'CPSea source checksum mismatch: {name}')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        checksums[name] = expected
    patch = patch_cpsea_chain(root / 'Model_Generation_and_Evaluation/PostProcess/Relax/base_model.py')
    provenance = dict(repo=CPSEA_REPO, revision=CPSEA_REVISION, files=checksums, compatibility_patch=patch)
    _write(root / 'source_provenance.json', provenance)
    return provenance


def _execute(command, log_path, *, cwd=None, env=None):
    with Path(log_path).open('a') as log:
        subprocess.run(command, cwd=cwd, env={**(env or os.environ), 'PYTHONNOUSERSITE': '1'}, stdout=log, stderr=subprocess.STDOUT, check=True)


def install_environment(config, root):
    python = environment_python(config)
    conda = config.get('conda_binary', 'conda')
    conda_environment = os.environ.copy()
    if config.get('conda_envs_root'):
        conda_environment['CONDA_ENVS_PATH'] = str(Path(config['conda_envs_root']).expanduser())
    log_path = Path(root) / 'environment-install.log'
    if not python.is_file():
        _execute([conda, 'create', '--prefix', str(python.parent.parent), 'python=3.12', 'pip', '-y'], log_path,
                 env=conda_environment)
    platform = config.get('torch_platform', 'cu124')
    if platform not in {'cpu', 'cu124'}:
        raise ValueError('torch_platform must be cpu or cu124')
    _execute([str(python), '-m', 'pip', 'install', 'torch==2.5.1', '--index-url',
              f'https://download.pytorch.org/whl/{platform}'], log_path)
    _execute([str(python), '-m', 'pip', 'install', '--only-binary=:all:', 'torch-scatter==2.1.2',
              '-f', f'https://data.pyg.org/whl/torch-2.5.0+{platform}.html'], log_path)
    _execute([conda, 'install', '--prefix', str(python.parent.parent), '-c', 'conda-forge',
              'openmm=8.2', 'pdbfixer=1.12', '-y'], log_path, env=conda_environment)
    # Reassert the official NumPy/Biopython pins after Conda resolves OpenMM.
    _execute([str(python), '-m', 'pip', 'install', '-r', str(Path(root) / 'requirements.txt'),
              'huggingface_hub'], log_path)
    _execute([conda, 'env', 'config', 'vars', 'set', '--prefix', str(python.parent.parent),
              'PYTHONNOUSERSITE=1'], log_path, env=conda_environment)
    _execute([str(python), '-m', 'pip', 'check'], log_path)
    return python


def download_bundle(config, root):
    """One explicit gated download attempt; no browser login or gate acceptance."""
    root = Path(root).resolve()
    python = environment_python(config)
    revision = config.get('model_revision', MODEL_REVISION)
    destination = Path(config.get('bundle', root / MODEL_FILE)).resolve()
    result_path = Path(root) / 'weight-download-status.json'
    try:
        model_file = destination.relative_to(root).as_posix()
    except ValueError:
        model_file = config.get('model_file', MODEL_FILE)
    model_file = config.get('model_file', model_file)
    if destination.is_file():
        result = dict(status='already_present', filename=bundle_filename(destination, root),
                      sha256=sha256(destination))
        _write(result_path, result)
        return result
    # Never print exceptions from the HTTP client, which may include sensitive headers.
    script = '''import os,json,hashlib,shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
try:
 p=Path(hf_hub_download(repo_id=os.environ['APCYC_MODEL_REPO'],filename=os.environ['APCYC_MODEL_FILE'],revision=os.environ['APCYC_MODEL_REVISION'],token=os.environ.get('HF_TOKEN') or True,local_dir=os.environ['APCYC_DOWNLOAD_DIR']))
 dst=Path(os.environ['APCYC_BUNDLE_DEST']);dst.parent.mkdir(parents=True,exist_ok=True)
 if p.resolve()!=dst.resolve():shutil.copy2(p,dst)
 result={'status':'available','sha256':hashlib.file_digest(dst.open('rb'),'sha256').hexdigest()}
except Exception as exc:
 response=getattr(exc,'response',None)
 result={'status':'download_failed','error_class':type(exc).__name__,'http_status':getattr(response,'status_code',None)}
Path(os.environ['APCYC_DOWNLOAD_RESULT']).write_text(json.dumps(result,indent=2)+'\\n')
'''
    env = os.environ.copy()
    env.update(APCYC_MODEL_REPO=MODEL_REPO, APCYC_MODEL_FILE=model_file, APCYC_MODEL_REVISION=revision,
               APCYC_DOWNLOAD_DIR=str(Path(root) / 'download'), APCYC_BUNDLE_DEST=str(destination),
               APCYC_DOWNLOAD_RESULT=str(result_path), HF_HUB_ETAG_TIMEOUT='15', HF_HUB_DOWNLOAD_TIMEOUT='30',
               HF_HUB_DISABLE_PROGRESS_BARS='1', PYTHONNOUSERSITE='1')
    # Discard client output entirely. The small structured result is the only public error.
    subprocess.run([str(python), '-c', script], env=env, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=True, timeout=config.get('download_timeout', 1800))
    return json.loads(result_path.read_text())


def verify_runtime(config, root):
    python = environment_python(config)
    status = {}
    code = ('import json,sys,torch,torch_scatter,numpy,scipy,Bio,yaml,rdkit,openmm,pdbfixer; '
            'import apcyc.sample,pipelines.postprocess; '
            'print(json.dumps(dict(python=sys.version.split()[0],torch=torch.__version__,scatter=torch_scatter.__version__,cuda=torch.cuda.is_available())))')
    try:
        result = subprocess.run([str(python), '-c', code], cwd=str(root), capture_output=True,
                                text=True, check=True, timeout=120,
                                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1'})
        status = dict(status='verified', versions=json.loads(result.stdout.strip().splitlines()[-1]))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        status = dict(status='failed', error_class=type(exc).__name__)
    cpsea = cpsea_relax_dir(config)
    closure = dict(status='external_dependency_missing')
    if cpsea and (cpsea / 'base_model.py').is_file():
        code = ('import sys,os;sys.path.insert(0,os.environ["APCYC_CPSEA_RELAX"]);'
                'from base_model import ForceFieldMinimizer,custom_xml;import openmm,pdbfixer;'
                'ForceFieldMinimizer(platform="CPU",ligand_chain="L");'
                'openmm.app.ForceField("charmm36.xml",custom_xml)')
        try:
            subprocess.run([str(config.get('relax_python') or python), '-c', code], cwd=str(cpsea),
                           env={**os.environ, 'APCYC_CPSEA_RELAX': str(cpsea), 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1'},
                           check=True, capture_output=True, timeout=120)
            closure['status'] = 'verified'
        except (OSError, subprocess.SubprocessError) as exc:
            closure.update(status='failed', error_class=type(exc).__name__)
    return status, closure


def setup(config, *, install_env=False, download_weights=False):
    root = Path(config.get('root', REPO_ROOT / 'external/APCyc')).resolve()
    root.mkdir(parents=True, exist_ok=True)
    install_source(root)
    cpsea_root = Path(config.get('cpsea_root') or root.parent / 'CPSea').resolve()
    install_cpsea(cpsea_root)
    config = {**config, 'cpsea_root': str(cpsea_root)}
    if install_env:
        install_environment(config, root)
    download = download_bundle(config, root) if download_weights else None
    result = preflight(config)
    if result['environment']['status'] != 'verified' or result['closure']['status'] != 'verified':
        runtime, runtime_closure = verify_runtime(config, root)
        result['environment'].update(runtime)
        result['closure'].update(runtime_closure)
    if download:
        result['download'] = download
    result['ready'] = (result['source']['status'] == 'verified' and result['weights']['status'] == 'available'
                       and result['environment']['status'] == result['closure']['status'] == 'verified')
    _write(root / 'deployment.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    shared_root = Path(os.environ.get('BONDFLOW_SHARED_ROOT', '/home/public/BondFlow'))
    conda_root = Path(os.environ.get('BONDFLOW_CONDA_ROOT', '/home/xjt/.conda/envs'))
    parser.add_argument('--root', default=str(shared_root / 'external/APCyc'))
    parser.add_argument('--env', default='APCyc')
    parser.add_argument('--bundle', default=str(shared_root / 'external/APCyc/weights/apcyc-base.pt'))
    parser.add_argument('--cpsea-root', default=str(shared_root / 'external/CPSea'))
    parser.add_argument('--cpsea-relax-dir', default=str(shared_root / 'external/CPSea'))
    parser.add_argument('--relax-python', default=str(conda_root / 'APCyc/bin/python'))
    parser.add_argument('--torch-platform', choices=['cpu', 'cu124'], default='cu124')
    parser.add_argument('--install-env', action='store_true')
    parser.add_argument('--download-weights', action='store_true')
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    config = {k: v for k, v in vars(args).items() if v is not None}
    result = preflight(config) if args.preflight_only else setup(config, install_env=args.install_env,
                                                               download_weights=args.download_weights)
    print(json.dumps(result, indent=2))
    return 0 if result['ready'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
