import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'BondFlow/experiment/analysis/run_knottin_pipeline.sh'


class KnottinSlurmScriptTests(unittest.TestCase):
    def environment(self, temp):
        inputs = temp / 'input'
        inputs.mkdir()
        (inputs / '0.pdb').write_text('HEADER test\n')
        env = os.environ.copy()
        env.update(PIPELINE_DRY_RUN='1', SLURM_JOB_ID='dry-run', SLURM_JOB_NUM_NODES='5', SLURM_CPUS_PER_TASK='32',
                   BOND_FLOW_ROOT=str(ROOT), INPUT_DIR=str(inputs), OUTPUT_DIR=str(temp / 'results'))
        return env

    def run_script(self, env):
        return subprocess.run(['bash', str(SCRIPT)], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=30)

    def test_dry_run_launches_one_cpu_worker_per_allocated_node(self):
        script = SCRIPT.read_text()
        self.assertIn('#SBATCH --nodes=5', script)
        self.assertIn('#SBATCH --cpus-per-task=32', script)
        self.assertNotIn('#SBATCH --nodelist=', script)
        self.assertNotIn('#SBATCH --gres=gpu', script)
        with tempfile.TemporaryDirectory() as temporary:
            env = self.environment(Path(temporary))
            env['THRESHOLDS'] = '{"PLDDT": 80}'
            result = self.run_script(env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--nodes=5 --ntasks=5', result.stdout)
        self.assertIn('--cpus-per-task=32', result.stdout)
        self.assertIn('--rank-offset 0', result.stdout)
        self.assertIn('--cpu-bind=cores', result.stdout)
        self.assertIn('CPU-only', result.stdout)
        self.assertIn('--msa-mode single_sequence', result.stdout)
        self.assertNotIn('--msa-db-path', result.stdout)
        self.assertIn('{"PLDDT": 80}', result.stdout)
        self.assertNotIn('{"PLDDT": 80}}', result.stdout)

    def test_uses_allocation_node_counts_instead_of_hardcoded_rank_offset(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = self.environment(Path(temporary))
            env['SLURM_JOB_NUM_NODES'] = '2'
            result = self.run_script(env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--nodes=2 --ntasks=2', result.stdout)
        self.assertIn('--group-sizes 2 --group-cpus 32', result.stdout)

    def test_a_failed_resource_group_prevents_merge_and_success_message(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            env = self.environment(temp)
            env.pop('PIPELINE_DRY_RUN')
            binary = temp / 'bin'
            binary.mkdir()
            srun = binary / 'srun'
            srun.write_text('#!/bin/bash\nexit 17\n')
            srun.chmod(0o755)
            env['PATH'] = str(binary) + ':' + env['PATH']
            env['SRUN_EXE'] = str(srun)
            result = self.run_script(env)
            self.assertEqual(result.returncode, 17, result.stdout + result.stderr)
            self.assertTrue((temp / 'results/manifest.json').exists())
            self.assertFalse((temp / 'results/COMPLETE.json').exists())
        self.assertNotIn('Pipeline completed successfully', result.stdout)

    def test_resume_uses_old_directory_and_manifest_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            env = self.environment(temp)
            env['RESUME_OUTPUT_DIR'] = str(temp / 'old-output')
            env['INPUT_DIR'] = str(temp / 'unused-input-default')
            result = self.run_script(env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(' resume --output-dir ' + str(temp / 'old-output'), result.stdout)
        self.assertNotIn(' prepare ', result.stdout)
        self.assertNotIn('--thresholds', result.stdout)
        self.assertNotIn(str(temp / 'results'), result.stdout)

    def test_resume_checks_original_topology_before_launching_workers(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            env = self.environment(temp)
            old = temp / 'old-output'
            helper = ROOT/'BondFlow/experiment/analysis/knottin_distributed.py'
            prepared = subprocess.run([sys.executable, str(helper), 'prepare',
                '--input-dir',env['INPUT_DIR'],'--output-dir',str(old),
                '--group-sizes','5','--group-cpus','32','--','--thresholds','{"PLDDT":80}'],
                capture_output=True,text=True,check=True)
            before=(old/'manifest.json').read_bytes()
            srun=temp/'srun'
            srun.write_text('#!/bin/bash\ntouch "'+str(temp/'workers-started')+'"\nexit 17\n')
            srun.chmod(0o755)
            env.update(PIPELINE_DRY_RUN='0',RESUME_OUTPUT_DIR=str(old),SRUN_EXE=str(srun),SLURM_JOB_NUM_NODES='2')
            result=self.run_script(env)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('topology',result.stderr)
            self.assertFalse((temp/'workers-started').exists())
            env['SLURM_JOB_NUM_NODES']='5'
            result=self.run_script(env)
            self.assertEqual(result.returncode,17,result.stdout+result.stderr)
            self.assertTrue((temp/'workers-started').exists())
            self.assertEqual((old/'manifest.json').read_bytes(),before)
            self.assertFalse((temp/'results').exists())

    def test_refuses_to_run_without_slurm_node_allocation(self):
        env = os.environ.copy()
        env.pop('SLURM_JOB_ID', None)
        env['PIPELINE_DRY_RUN'] = '1'
        result = self.run_script(env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('sbatch', result.stderr.lower())
        env.update(SLURM_JOB_ID='single')
        env.pop('SLURM_JOB_NUM_NODES', None)
        env.pop('SLURM_NNODES', None)
        result = self.run_script(env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('node count', result.stderr.lower())


if __name__ == '__main__':
    unittest.main()
