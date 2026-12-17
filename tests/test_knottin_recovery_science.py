"""Exercise recovery in the analysis environment without running relax or AF2."""
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RecoveryScienceTests(unittest.TestCase):
    def test_energy_artifacts_checkpoints_and_pipeline_failures(self):
        code = r'''
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
from BondFlow.experiment.analysis import energy, knottin_pipeline as pipeline

class RecoveryTests(unittest.TestCase):
    def test_atomic_dump_preserves_previous_file_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / 'relaxed.pdb'
            dest.write_text('ATOM previous\n')
            with self.assertRaisesRegex(RuntimeError, 'dump failed'):
                with energy._atomic_relaxed_output(dest) as temporary:
                    Path(temporary).write_text('ATOM partial\n')
                    raise RuntimeError('dump failed')
            self.assertEqual(dest.read_text(), 'ATOM previous\n')
            self.assertEqual(list(Path(temp).iterdir()), [dest])
            with self.assertRaisesRegex(ValueError, 'atom'):
                with energy._atomic_relaxed_output(dest) as temporary:
                    Path(temporary).write_text('HEADER no atoms\n')
            with energy._atomic_relaxed_output(dest) as temporary:
                Path(temporary).write_text('ATOM new\n')
            self.assertEqual(dest.read_text(), 'ATOM new\n')

    def test_resume_keeps_errors_but_recomputes_empty_success_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / 'inputs'
            inputs.mkdir()
            relaxed = root / 'energy_results/relaxed_structures'
            relaxed.mkdir(parents=True)
            for name in ('good', 'empty', 'failed'):
                (inputs / (name + '.pdb')).write_text('HEADER input\n')
            (relaxed / 'good_relaxed.pdb').write_text('ATOM good\n')
            (relaxed / 'empty_relaxed.pdb').touch()
            checkpoint = root / 'energy_results/Energy_results.csv'
            pd.DataFrame([dict(PDB='good', Binding_Energy=-50, Total_Energy=-100),
                          dict(PDB='empty', Binding_Energy=-50, Total_Energy=-100),
                          dict(PDB='failed', Error='known Rosetta failure')]).to_csv(checkpoint,index=False)
            with patch.object(energy, '_init_pyrosetta_once'), patch.object(energy, 'compute_energy_for_pdb', return_value=dict(Binding_Energy=-60, Total_Energy=-110)) as compute:
                result = energy.batch_energy(str(inputs), output_dir=str(root), num_workers=1,
                    save_relaxed_pdb=True, relaxed_pdb_dir=str(relaxed), resume_from_relaxed=True,
                    checkpoint_path=str(checkpoint), compute_pnear=False)
            self.assertEqual(compute.call_count, 1)
            self.assertEqual(compute.call_args.args[0], str(inputs / 'empty.pdb'))
            self.assertTrue(compute.call_args.args[1])
            self.assertTrue(compute.call_args.kwargs['save_relaxed_pdb'])
            self.assertEqual(set(result['PDB']), {'good','empty','failed'})
            self.assertEqual(result.set_index('PDB').loc['failed','Error'], 'known Rosetta failure')

    def test_pipeline_keeps_failure_rows_and_excludes_finite_error_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / 'inputs'
            inputs.mkdir()
            output = root / 'output'
            relaxed = output / 'energy_results/relaxed_structures'
            relaxed.mkdir(parents=True)
            for name in ('good','failed'):
                (inputs / (name + '.pdb')).write_text('HEADER test\n')
            (relaxed / 'good_relaxed.pdb').write_text('ATOM test\n')
            pd.DataFrame([dict(PDB='good', Binding_Energy=-50,Total_Energy=-100,SAP_total=10,SAP_mean=1),
                          dict(PDB='failed', Error='Rosetta failed')]).to_csv(output/'energy_results/Energy_results.csv',index=False)
            args = ['pipeline', '--input_dir',str(inputs),'--output_dir',str(output),
                    '--n_cores','1','--jobs_per_gpu','1','--msa-mode','single_sequence',
                    '--thresholds','{"PLDDT":80}']
            with patch('sys.argv',args), patch.object(pipeline,'batch_energy',side_effect=AssertionError('cache should be reused')) as batch, patch.object(pipeline,'evaluate_single_structure',return_value=dict(PDB='good',PLDDT=90,scRMSD=1,Error='explicit fold error')) as evaluate:
                pipeline.main()
            batch.assert_not_called()
            self.assertEqual(evaluate.call_count,1)
            metrics = pd.read_csv(output/'all_metrics.csv')
            self.assertEqual(set(metrics['PDB']), {'good','failed'})
            self.assertEqual(len(pd.read_csv(output/'passed_structures.csv')),0)

    def test_all_failed_shard_writes_empty_passed_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root/'inputs'
            inputs.mkdir()
            (inputs/'failed.pdb').write_text('HEADER input\n')
            output = root/'output'
            (output/'energy_results').mkdir(parents=True)
            pd.DataFrame([dict(PDB='failed',Error='Rosetta failed')]).to_csv(output/'energy_results/Energy_results.csv',index=False)
            args=['pipeline','--input_dir',str(inputs),'--output_dir',str(output),'--thresholds','{"PLDDT":80}']
            with patch('sys.argv',args), patch.object(pipeline,'batch_energy') as batch, patch.object(pipeline,'evaluate_single_structure') as evaluate:
                pipeline.main()
            batch.assert_not_called()
            evaluate.assert_not_called()
            self.assertEqual(len(pd.read_csv(output/'passed_structures.csv')),0)

    def test_sap_error_survives_aggregation_and_excludes_finite_fold(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs=root/'inputs'
            inputs.mkdir()
            (inputs/'good.pdb').write_text('HEADER input\n')
            output=root/'output'
            relaxed=output/'energy_results/relaxed_structures'
            relaxed.mkdir(parents=True)
            (relaxed/'good_relaxed.pdb').write_text('ATOM test\n')
            pd.DataFrame([dict(PDB='good',Binding_Energy=-50,Total_Energy=-100)]).to_csv(output/'energy_results/Energy_results.csv',index=False)
            args=['pipeline','--input_dir',str(inputs),'--output_dir',str(output),'--jobs_per_gpu','1','--thresholds','{"PLDDT":80}']
            with patch('sys.argv',args), patch.object(pipeline,'worker_init'), patch.object(pipeline,'extract_chain_a_pdb',return_value=False), patch.object(pipeline,'evaluate_single_structure',return_value=dict(PDB='good',PLDDT=90,scRMSD=1)):
                pipeline.main()
            metrics=pd.read_csv(output/'all_metrics.csv')
            self.assertIn('Failed to extract chain',metrics.loc[0,'SAP_Error'])
            self.assertEqual(len(pd.read_csv(output/'passed_structures.csv')),0)

unittest.main()
'''
        env = os.environ.copy()
        env.update(BOND_FLOW_EXTERNAL_SHARD='1', JAX_PLATFORMS='cpu')
        result = subprocess.run(
            ['/home/miniconda3/miniconda3/bin/conda', 'run', '-p',
             '/home/xjt/.conda/envs/analysis', 'python', '-c', code],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
