"""Install BoltzGen's CLI in an isolated Conda environment."""
import json
import os
from pathlib import Path
import subprocess


def setup(config):
    conda = config.get('conda_binary', 'conda')
    env = config.get('env', 'BoltzGen')
    binary = config.get('binary', 'boltzgen')
    isolated_env = os.environ.copy()
    isolated_env['PYTHONNOUSERSITE'] = '1'
    if config.get('conda_envs_root'):
        isolated_env['CONDA_ENVS_PATH'] = str(Path(config['conda_envs_root']).expanduser())
    if config.get('disable_hf_xet', True):
        isolated_env['HF_HUB_DISABLE_XET'] = '1'
    if config.get('hf_xet_high_performance', False):
        isolated_env['HF_XET_HIGH_PERFORMANCE'] = '1'
    hub_timeout = str(config.get('hub_timeout_seconds', 600))
    isolated_env['HF_HUB_ETAG_TIMEOUT'] = hub_timeout
    isolated_env['HF_HUB_DOWNLOAD_TIMEOUT'] = hub_timeout
    if config.get('hf_endpoint'):
        isolated_env['HF_ENDPOINT'] = config['hf_endpoint']
    cache_dir = config.get('cache_dir')
    if cache_dir:
        isolated_env['HF_HOME'] = str(Path(cache_dir) / 'hf')
        isolated_env['UV_CACHE_DIR'] = str(Path(cache_dir) / 'uv')
        Path(isolated_env['HF_HOME']).mkdir(parents=True, exist_ok=True)
        Path(isolated_env['UV_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
    env_result = subprocess.run([conda, 'env', 'list', '--json'], check=True,
                                capture_output=True, text=True, env=isolated_env)
    envs = json.loads(env_result.stdout).get('envs', [])
    present = any(path.rstrip('/').rsplit('/', 1)[-1] == env for path in envs)
    if not present:
        subprocess.run([conda, 'create', '-y', '-n', env,
                        f"python={config.get('python_version', '3.12')}"], check=True, env=isolated_env)

    try:
        subprocess.run([conda, 'run', '-n', env, binary, '--help'], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=isolated_env)
        status = {'status': 'ready', 'environment': env, 'binary': binary}
    except (subprocess.CalledProcessError, FileNotFoundError):
        install_args = config.get('install_args', [])
        if not isinstance(install_args, list) or not all(isinstance(arg, str) for arg in install_args):
            raise ValueError('models.boltzgen.install_args must be a list of strings')
        package = config.get('package', 'boltzgen')
        subprocess.run([conda, 'run', '--no-capture-output', '-n', env, 'python', '-m', 'pip',
                        'install', package, *install_args], check=True, env=isolated_env)
        subprocess.run([conda, 'run', '-n', env, binary, '--help'], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=isolated_env)
        status = {'status': 'installed', 'environment': env, 'package': package, 'binary': binary}

    if config.get('download_models', True):
        cache = config.get('cache_dir')
        groups = config.get('download_groups', ['design-diverse', 'design-adherence', 'folding', 'inverse-fold'])
        if not isinstance(groups, list) or not groups or not all(isinstance(group, str) for group in groups):
            raise ValueError('models.boltzgen.download_groups must be a nonempty list of strings')
        downloaded_groups = []
        failed_groups = []
        download_errors = {}
        for group in groups:
            download = [conda, 'run', '--no-capture-output', '-n', env, binary,
                        'download', group]
            if cache:
                download += ['--cache', cache]
            try:
                subprocess.run(download, check=True, env=isolated_env)
            except (subprocess.CalledProcessError, OSError) as exc:
                failed_groups.append(group)
                if isinstance(exc, subprocess.CalledProcessError):
                    download_errors[group] = {
                        'returncode': exc.returncode,
                        'command': exc.cmd,
                    }
                else:
                    download_errors[group] = str(exc)
            else:
                downloaded_groups.append(group)

        if failed_groups and downloaded_groups:
            status['status'] = 'partial'
        elif failed_groups:
            status['status'] = 'failed'
        status['weights'] = {
            'boltzgen': 'downloaded' if not failed_groups else 'partial',
            'groups': groups,
            'downloaded_groups': downloaded_groups,
            'failed_groups': failed_groups,
            'download_errors': download_errors,
            'cache_dir': cache,
        }
        if not failed_groups and config.get('prewarm_esmfold2', True):
            warmup = config.get('esmfold2_warmup_command')
            if isinstance(warmup, list) and warmup and all(isinstance(arg, str) for arg in warmup):
                subprocess.run([conda, 'run', '--no-capture-output', '-n', env, binary,
                                *warmup], check=True, env=isolated_env)
                status['weights']['esmfold2_runtime'] = 'downloaded'
            else:
                status['weights']['esmfold2_runtime'] = 'initialized_on_first_design_run'
    return status
