#!/usr/bin/env python3
"""Provision benchmark assets or report actionable missing resources from one YAML."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'BondFlow.experiment.model_eval'

from .benchmark_config import load_config, metric_options
from .benchmark_state import atomic_json


def highfold_command(config):
    hf = metric_options(config, 'self_consistency')
    options = config.get('setup', {}).get('highfold4', {})
    command = [sys.executable, str(Path(__file__).with_name('setup_highfold4.py')),
               '--root', hf['root'], '--prefix', str(Path(hf['python']).absolute().parents[1]),
               '--model-dir', hf['model_dir'], '--download-weights',
               '--gpu', str(config['resources']['gpus'][0])]
    for name in ('clone_env', 'base_source', 'ccd_source'):
        if options.get(name):
            command += ['--' + name.replace('_', '-'), options[name]]
    marker = Path(hf['root']) / 'highfold4_provenance.json'
    verified = False
    if marker.is_file():
        metadata = json.loads(marker.read_text())
        command.append('--skip-assemble')
        verified = {'linear', 'head_to_tail', 'disulfide'}.issubset(metadata.get('supported_topologies', []))
    if not verified:
        command += ['--smoke', '--smoke-output', str(Path(hf['root']).parent / 'HighFold4-smoke' / ('setup-' + uuid.uuid4().hex))]
    return command


def preflight(config):
    """Read-only checks; imports never require model-specific Python packages."""
    checks = []
    def check(component, exists, detail):
        checks.append({'component': component, 'status': 'ok' if exists else 'missing', 'detail': str(detail)})
    for name in config['run']['datasets']:
        ds = config['datasets'][name]
        check('dataset/' + name, Path(ds['benchmark_dir']).is_dir(), ds['benchmark_dir'])
    if 'generate' in config['run']['stages']:
        for name in config['run']['models']:
            model = config['models'][name]
            imported = model.get('mode') == 'import' or all(name in config['datasets'][d].get('design_roots', {}) for d in config['run']['datasets'])
            if imported:
                continue
            if name == 'apcyc':
                from .apcyc.setup import preflight as apcyc_preflight
                status = apcyc_preflight(model)
                checks.append({'component': 'model/apcyc', 'status': 'ok' if status['ready'] else 'missing', 'detail': status})
            elif name == 'cp_composer':
                root = Path(model['root'])
                check('model/cp_composer/source', (root / 'generate.py').is_file(), root)
                checkpoint = Path(model.get('checkpoint', root / 'checkpoints/version_325/checkpoint/epoch37_step85234.ckpt'))
                check('model/cp_composer/weights', checkpoint.is_file(), checkpoint)
                python = model.get('python', str(root / 'env/bin/python'))
                check('model/cp_composer/python', Path(python).is_file(), python)
            elif name == 'boltzgen':
                if model.get('ranked_run_root'):
                    source = Path(model['ranked_run_root'])
                    for field in ('boltzgen_runs', 'specs'):
                        check('model/boltzgen/' + field, (source / field).is_dir(), source / field)
                    continue
                binary = model.get('binary', 'boltzgen')
                conda = model.get('conda_binary', 'conda')
                command = ([conda, 'run', '-n', model['env'], binary, '--help']
                           if model.get('env') else [binary, '--help'])
                command_env = os.environ.copy()
                if model.get('conda_envs_root'):
                    command_env['CONDA_ENVS_PATH'] = str(Path(model['conda_envs_root']).expanduser())
                try:
                    result = subprocess.run(command, capture_output=True, text=True, timeout=30, env=command_env)
                    ready = result.returncode == 0
                except (OSError, subprocess.TimeoutExpired):
                    ready = False
                check('model/boltzgen/cli', ready, ' '.join(command))
                cache = Path(model.get('cache_dir', Path.home() / '.cache')).expanduser()
                required_weights = ('boltzgen1_diverse.ckpt', 'boltzgen1_adherence.ckpt',
                                    'boltzgen1_ifold.ckpt', 'boltz2_conf_final.ckpt')
                for filename in required_weights:
                    found = list((cache / 'models--boltzgen--boltzgen-1' / 'snapshots').glob('*/' + filename))
                    check('model/boltzgen/weight/' + filename, bool(found), found[0] if found else cache / filename)
                selected_gpus = config.get('resources', {}).get('gpus', [0])
                gpu_available = bool(selected_gpus) and str(selected_gpus[0]).lower() != 'cpu'
                check('model/boltzgen/gpu', gpu_available,
                      'peptide-anything requires a CUDA-capable GPU; selected=' + str(selected_gpus))
            else:
                if model.get('env'):
                    conda = model.get('conda_binary', 'conda')
                    command_env = os.environ.copy()
                    if model.get('conda_envs_root'):
                        command_env['CONDA_ENVS_PATH'] = str(Path(model['conda_envs_root']).expanduser())
                    r = subprocess.run([conda, 'run', '-n', model['env'], 'python', '-c', 'pass'],
                                       capture_output=True, env=command_env)
                    check('model/' + name + '/env', r.returncode == 0, model['env'])
                for field in ('rfdiff_repo', 'ligandmpnn_repo', 'diffpepbuilder_root', 'af_params_dir', 'colabdesign_root', 'template_cfg'):
                    if model.get(field):
                        check('model/' + name + '/' + field, Path(model[field]).exists(), model[field])
                if name == 'diffpepbuilder':
                    from .benchmark_models import diffpepbuilder_assets
                    for field, path in diffpepbuilder_assets(model).items():
                        check('model/diffpepbuilder/' + field, path.is_file() and path.stat().st_size > 0, path)
    if 'evaluate' in config['run']['stages']:
        energy = metric_options(config, 'energy')
        if energy is not False:
            evaluation = config.get('evaluation', {})
            python = evaluation.get('python')
            if python:
                command = [python, '-c', 'import pyrosetta']
            elif evaluation.get('env'):
                conda = evaluation.get('conda_binary', 'conda')
                command = [conda, 'run', '--no-capture-output', '-n', evaluation['env'],
                           'python', '-c', 'import pyrosetta']
            else:
                command = [sys.executable, '-c', 'import pyrosetta']
            command_env = os.environ.copy()
            if evaluation.get('conda_envs_root'):
                command_env['CONDA_ENVS_PATH'] = str(Path(evaluation['conda_envs_root']).expanduser())
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=60, env=command_env)
                ready = result.returncode == 0
                detail = ' '.join(command) if ready else (result.stderr or result.stdout or 'PyRosetta import failed')
            except (OSError, subprocess.TimeoutExpired) as exc:
                ready, detail = False, f'{" ".join(command)}: {exc}'
            check('evaluation/pyrosetta', ready, detail)
        checked_binaries = set()
        for metric_name in ('novelty', 'complex_novelty'):
            novelty = metric_options(config, metric_name)
            if novelty is False:
                continue
            binary = novelty.get('binary', 'foldseek')
            if binary not in checked_binaries:
                check('foldseek/binary/' + metric_name, bool(shutil.which(binary)), binary)
                checked_binaries.add(binary)
            for name in config['run']['datasets']:
                ds = config['datasets'][name]
                db = ds.get('pdb_db', novelty.get('pdb_db', ''))
                check(f'foldseek/database/{metric_name}/{name}',
                      bool(db) and Path(db + '.dbtype').is_file(), db)
        reference = metric_options(config, 'peptide_reference')
        if reference is not False:
            manifest = reference.get('manifest', '')
            structures = reference.get('structures_root', '')
            binary = reference.get('binary', reference.get('foldseek_binary', 'foldseek'))
            check('peptide_reference/manifest', bool(manifest) and Path(manifest).is_file(), manifest)
            check('peptide_reference/structures', bool(structures) and Path(structures).is_dir(), structures)
            check('peptide_reference/foldseek', bool(shutil.which(str(binary)) or Path(str(binary)).is_file()), binary)
        refold = metric_options(config, 'self_consistency')
        if refold is not False:
            root = Path(refold.get('root', ''))
            marker = root / 'highfold4_provenance.json'
            verified = json.loads(marker.read_text()).get('supported_topologies', []) if marker.is_file() else []
            check('highfold4/source', (root / 'run_alphafold.py').is_file(), root)
            check('highfold4/verified_topologies', {'linear', 'head_to_tail', 'disulfide'}.issubset(verified), verified)
            check('highfold4/weights', (Path(refold.get('model_dir', '')) / 'af3.bin').is_file(), refold.get('model_dir', ''))
            python = refold.get('python')
            if python:
                check('highfold4/python', Path(python).is_file(), python)
    return {'ready': all(r['status'] == 'ok' for r in checks), 'checks': checks}


def _build_local_foldseek_database(novelty, source):
    """Build a snapshot in a staging directory and publish the complete database."""
    database = Path(novelty['pdb_db'])
    parent = database.parent.parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{database.parent.name}.', dir=parent) as tmp:
        stage = Path(tmp)
        command = [novelty.get('binary', 'foldseek'), 'createdb', str(source), str(stage / database.name),
                   '--threads', str(novelty.get('build_threads', 12))]
        with (stage / 'build.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        required = ('.dbtype', '_ca.dbtype', '_ss.dbtype', '.lookup')
        if result.returncode or any(not (stage / (database.name + suffix)).is_file() for suffix in required):
            details = '\n'.join((stage / 'build.log').read_text(errors='replace').splitlines()[-5:])
            raise RuntimeError(f'Foldseek createdb did not produce a complete database: {details}')
        atomic_json(stage / 'database.json', {'source': str(source), 'version': novelty.get('database_version'),
                                               'command': command})
        stage.chmod(0o755)
        stage.rename(database.parent)
    return {'status': 'installed', 'prefix': str(database), 'source': str(source)}


def setup(config, components=None, download_pdb=False):
    selected = set(components or ['apcyc', 'cp_composer', 'highfold4', 'boltzgen'])
    results = {}
    for name in selected:
        try:
            if name == 'apcyc' and name in config['run']['models']:
                from .apcyc.setup import setup as install
                results[name] = install(config['models'][name], install_env=True, download_weights=True)
            elif name == 'cp_composer' and name in config['run']['models']:
                from .setup_cp_composer import setup as install
                results[name] = install(config['models'][name])
            elif name == 'boltzgen' and name in config['run']['models']:
                from .setup_boltzgen import setup as install
                results[name] = install(config['models'][name])
            elif name == 'highfold4' and metric_options(config, 'self_consistency') is not False:
                subprocess.run(highfold_command(config), check=True)
                results[name] = {'status': 'installed'}
        except Exception as exc:
            # Continue installing independent resources; never hide gated model failure.
            results[name] = {'status': 'failed', 'error': str(exc)}
    if download_pdb:
        seen_databases = set()
        for metric_name in ('novelty', 'complex_novelty'):
            novelty = metric_options(config, metric_name)
            if novelty is False or not novelty.get('pdb_db'):
                continue
            database = Path(novelty['pdb_db'])
            prefix = str(database.resolve())
            if prefix in seen_databases or Path(str(database) + '.dbtype').is_file():
                continue
            seen_databases.add(prefix)
            result_name = 'pdb_database' if metric_name == 'novelty' else metric_name + '_database'
            source = config.get('setup', {}).get('foldseek_structure_dir')
            if source:
                try:
                    results[result_name] = _build_local_foldseek_database(novelty, Path(source))
                except Exception as exc:
                    results[result_name] = {'status': 'failed', 'error': str(exc)}
            else:
                database.parent.mkdir(parents=True, exist_ok=True)
                command = [novelty.get('binary', 'foldseek'), 'databases', novelty.get('database_name', 'PDB'),
                           str(database), str(database.parent / 'download_tmp' / uuid.uuid4().hex), '--threads', str(novelty.get('threads', 4))]
                try:
                    with (database.parent / 'download.log').open('w') as log:
                        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        try:
                            returncode = process.wait(timeout=novelty.get('download_timeout_seconds', 7200))
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGTERM)
                            process.wait(timeout=30)
                            raise
                        if returncode:
                            raise subprocess.CalledProcessError(returncode, command)
                    results[result_name] = {'status': 'installed', 'prefix': str(database)}
                except Exception as exc:
                    results[result_name] = {'status': 'failed', 'error': str(exc)}
    result = {'installation': results, **preflight(config)}
    if any(value.get('status') == 'failed' or value.get('ready') is False for value in results.values()):
        result['ready'] = False
    atomic_json(Path(config['run']['output_root']) / 'setup_status.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--check', action='store_true', help='Read-only resource check')
    parser.add_argument('--component', choices=['apcyc', 'cp_composer', 'boltzgen', 'highfold4'], action='append')
    parser.add_argument('--download-pdb', action='store_true', help='Also fetch the Foldseek PDB database')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    result = preflight(config) if args.check else setup(config, args.component, args.download_pdb)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result['ready'] else 2


if __name__ == '__main__':
    sys.exit(main())
