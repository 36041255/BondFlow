import csv
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / 'BondFlow/experiment/analysis/knottin_distributed.py'
SPEC = importlib.util.spec_from_file_location('knottin_distributed', HELPER)
distributed = None
if HELPER.exists():
    distributed = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(distributed)

METRICS = {'Binding_Energy': -50, 'Total_Energy': -100, 'SAP_total': 10,
           'PLDDT': 90, 'scRMSD': 1, 'dslf_fa13': -2,
           'target_chain_Energy_per_Res': -1}
THRESHOLDS = {'Binding_Energy': -40, 'SAP_total': 35, 'PLDDT': 70,
              'scRMSD': 3, 'dslf_fa13': -1, 'target_chain_Energy_per_Res': 10}


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DistributedTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(distributed, 'distributed screening helper is not implemented')
        affinity = os.sched_getaffinity(0)
        self.addCleanup(os.sched_setaffinity, 0, affinity)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.inputs = self.base / 'inputs'
        self.inputs.mkdir()
        self.output = self.base / 'output'

    def prepare(self, count=9, sizes=(1, 1), cpus=(1, 2)):
        for index in range(count):
            (self.inputs / f'{index}.pdb').write_text('HEADER test\n')
        return distributed.prepare(self.inputs, self.output, sizes, cpus,
                                   ['--thresholds', json.dumps(THRESHOLDS), '--relax'])

    def finish_shard(self, shard):
        rows = [dict(PDB=item['key'], **METRICS) for item in shard['inputs']]
        target = self.output / 'shards' / f"{shard['rank']:04d}"
        if rows:
            write_csv(target / 'all_metrics.csv', rows)
            write_csv(target / 'passed_structures.csv', rows)
            write_csv(target / 'energy_results/Energy_results.csv', rows)
            for item in shard['inputs']:
                relaxed = target / 'energy_results/relaxed_structures' / (Path(item['name']).stem + '_relaxed.pdb')
                relaxed.parent.mkdir(exist_ok=True)
                relaxed.write_text(item['name'])
        distributed.complete_shard(self.output, shard['rank'])

    def test_remote_threshold_directions_and_auto_cpu_concurrency(self):
        row = dict(Rg_Calpha=10, Interchain_Disulfide_Energy=-2, Complex_IPAE_mean=5,
                   Complex_IPAE_min=2, Complex_IPAE_median=4, Covalent_Bonds=2, PLDDT=85)
        thresholds = dict(Rg_Calpha=50, Interchain_Disulfide_Energy=-1, Complex_IPAE_mean=10,
                          Complex_IPAE_min=10, Complex_IPAE_median=10, Covalent_Bonds=2, PLDDT=80)
        self.assertTrue(distributed.passes(row, thresholds))
        row['Covalent_Bonds'] = 1
        self.assertFalse(distributed.passes(row, thresholds))

    def test_external_shard_worker_does_not_enable_native_slurm_sharding(self):
        self.prepare(count=1, sizes=(1,), cpus=(1,))
        with self.output.joinpath('manifest.json').open() as stream:
            manifest = json.load(stream)
        manifest['pipeline_args'] += ['--jobs_per_gpu', 'auto']
        distributed.atomic_json(self.output/'manifest.json', manifest)
        pipeline = self.base/'fake.py'
        pipeline.write_text("import os,sys\nassert os.environ.get('BOND_FLOW_EXTERNAL_SHARD') == '1'\nassert os.environ['JAX_CPU_THREADS'] == '1'\nassert sys.argv[sys.argv.index('--jobs_per_gpu')+1] == '1'\n")
        # Pipeline succeeds, then missing CSV validation must fail (not subprocess).
        from unittest.mock import patch
        with patch.dict(os.environ, SLURM_NNODES='3', SLURM_NTASKS='2', SLURM_PROCID='1'):
            with self.assertRaisesRegex(ValueError, 'Missing CSV'):
                distributed.run_worker(self.output, 0, 1, pipeline)

    def test_weighted_disjoint_inputs_and_bond_sidecars(self):
        (self.inputs / 'bonds_0.txt').write_text('bond metadata')
        manifest = self.prepare()
        self.assertEqual([len(s['inputs']) for s in manifest['shards']], [3, 6])
        items = [i['source'] for s in manifest['shards'] for i in s['inputs']]
        self.assertEqual(len(items), len(set(items)))
        link = self.output / 'shards/0000/input/bonds_0.txt'
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.read_text(), 'bond metadata')
        with self.assertRaisesRegex(ValueError, 'empty|exists'):
            self.prepare()

    def test_rejects_colliding_pdb_cif_names(self):
        (self.inputs / '0.cif').write_text('data_test')
        with self.assertRaisesRegex(ValueError, 'Duplicate|duplicate|collision'):
            self.prepare(1)

    def test_merge_covers_inputs_and_empty_shards_with_exact_file_names(self):
        manifest = self.prepare(count=2, sizes=(3,), cpus=(1,))
        for shard in manifest['shards']:
            self.finish_shard(shard)
        distributed.merge(self.output)
        rows = distributed.read_csv(self.output / 'all_metrics.csv')
        self.assertEqual({r['PDB'] for r in rows}, {'0', '1'})
        self.assertEqual((self.output / 'passed/relaxed/0_relaxed.pdb').read_text(), '0.pdb')
        self.assertTrue((self.output / 'COMPLETE.json').exists())

    def test_failed_or_partial_shard_cannot_publish_complete_results(self):
        manifest = self.prepare(count=2)
        self.finish_shard(manifest['shards'][0])
        with self.assertRaisesRegex(ValueError, 'complete|Complete|marker'):
            distributed.merge(self.output)
        self.assertFalse((self.output / 'COMPLETE.json').exists())
        self.finish_shard(manifest['shards'][1])
        target = self.output / 'shards/0001/all_metrics.csv'
        rows = distributed.read_csv(target)
        rows[0]['PLDDT'] = 'nan'
        write_csv(target, rows)
        with self.assertRaisesRegex(ValueError, 'PLDDT|finite'):
            distributed.merge(self.output)
        self.assertFalse((self.output / 'all_metrics.csv').exists())

    def test_requested_packstat_cannot_silently_disappear(self):
        manifest = self.prepare(count=1, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        manifest['pipeline_args'].append('--extract_packstat')
        distributed.atomic_json(self.output/'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'Packstat'):
            distributed.merge(self.output)

    def test_complex_run_requires_all_six_confidence_outputs(self):
        manifest = self.prepare(count=1, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        manifest['pipeline_args'].append('--run-complex-highfold')
        distributed.atomic_json(self.output/'manifest.json', manifest)
        target=self.output/'shards/0000/all_metrics.csv'
        row=distributed.read_csv(target)[0]
        row.update(Complex_iPTM=.8, Complex_IPAE_mean=3, Complex_IPAE_min=1, Complex_IPAE_median=2)
        write_csv(target,[row])
        with self.assertRaisesRegex(ValueError, 'Complex_pTM|Complex_PLDDT'):
            distributed.merge(self.output)

    def test_worker_returns_pipeline_failure_without_completion_marker(self):
        self.prepare(count=1, sizes=(1,), cpus=(1,))
        pipeline = self.base / 'failing.py'
        pipeline.write_text('raise SystemExit(17)\n')
        with self.assertRaises(Exception) as caught:
            distributed.run_worker(self.output, 0, 1, pipeline)
        self.assertEqual(caught.exception.returncode, 17)
        self.assertFalse((self.output / 'shards/0000/COMPLETE.json').exists())

    def test_missing_and_duplicate_metrics_are_rejected(self):
        manifest = self.prepare(count=2, sizes=(1,), cpus=(1,))
        shard = manifest['shards'][0]
        target = self.output / 'shards/0000/all_metrics.csv'
        row = dict(PDB='0', **METRICS)
        write_csv(target, [row, row])
        with self.assertRaisesRegex(ValueError, 'duplicate|Duplicate|coverage'):
            distributed.complete_shard(self.output, shard['rank'])
        write_csv(target, [row])
        with self.assertRaisesRegex(ValueError, 'coverage|missing'):
            distributed.complete_shard(self.output, shard['rank'])

    def test_explicit_errors_complete_with_auditable_failures(self):
        manifest = self.prepare(count=2, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        directory = self.output / 'shards/0000'
        rows = distributed.read_csv(directory / 'all_metrics.csv')
        rows[0].update(PLDDT='', Error_x='Rosetta failed', Error_y='Failed to extract chain A')
        write_csv(directory / 'all_metrics.csv', rows, list(rows[0]))
        write_csv(directory / 'passed_structures.csv', rows[1:])
        (directory / 'energy_results/relaxed_structures/0_relaxed.pdb').unlink()
        distributed.complete_shard(self.output, 0)
        status = json.loads((directory / 'COMPLETE.json').read_text())
        self.assertEqual((status['evaluated'], status['succeeded'], status['failed'], status['passed']), (2, 1, 1, 1))
        self.assertEqual(status['status'], 'complete_with_failures')
        distributed.merge(self.output)
        failed = distributed.read_csv(self.output / 'failed_structures.csv')
        self.assertEqual([r['PDB'] for r in failed], ['0'])
        self.assertIn('Rosetta failed', failed[0]['Failure_Reason'])
        self.assertIn('extract chain A', failed[0]['Failure_Reason'])
        self.assertFalse((self.output / 'passed/original/0.pdb').exists())

    def test_energy_error_is_authoritative_even_when_metrics_look_valid(self):
        manifest = self.prepare(count=1, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        directory = self.output / 'shards/0000'
        write_csv(directory / 'energy_results/Energy_results.csv', [dict(PDB='0', Error='energy failed')])
        write_csv(directory / 'passed_structures.csv', [], ['PDB'])
        metrics, _, passed = distributed.validate_shard(self.output, manifest, 0)
        self.assertEqual(metrics[0]['Evaluation_Status'], 'failed')
        self.assertIn('energy failed', metrics[0]['Failure_Reason'])
        self.assertFalse(distributed.passes(metrics[0], THRESHOLDS))
        self.assertEqual(passed, [])

    def test_error_placeholders_do_not_mask_unexplained_missing_metrics(self):
        manifest = self.prepare(count=1, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        target = self.output / 'shards/0000/all_metrics.csv'
        for placeholder in ('', 'nan', 'None', 'null'):
            write_csv(target, [dict(METRICS, PDB='0', Error=placeholder, PLDDT='')])
            with self.assertRaisesRegex(ValueError, 'PLDDT'):
                distributed.validate_shard(self.output, manifest, 0)

    def test_all_error_columns_prevent_passing_despite_finite_metrics(self):
        for column in ('Error', 'Error_x', 'Error_y', 'HighFold_Error', 'SAP_Error', 'RMSD_Error', 'Complex_HighFold_Error'):
            self.assertFalse(distributed.passes(dict(METRICS, **{column: 'failed'}), THRESHOLDS), column)
        self.assertTrue(distributed.passes(dict(METRICS, Error=float('nan')), THRESHOLDS))

    def test_success_requires_nonempty_relaxed_structure(self):
        manifest = self.prepare(count=1, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        (self.output / 'shards/0000/energy_results/relaxed_structures/0_relaxed.pdb').write_text('')
        with self.assertRaisesRegex(ValueError, 'relaxed'):
            distributed.validate_shard(self.output, manifest, 0)

    def test_resume_validates_topology_sources_and_preserves_manifest(self):
        manifest = self.prepare(count=2, sizes=(1,), cpus=(1,))
        before = (self.output / 'manifest.json').read_bytes()
        self.assertEqual(distributed.resume(self.output, [1], [1]), manifest)
        self.assertEqual((self.output / 'manifest.json').read_bytes(), before)
        with self.assertRaisesRegex(ValueError, 'allocation|topology'):
            distributed.resume(self.output, [2], [1])
        (self.inputs / '0.pdb').write_text('changed input')
        with self.assertRaisesRegex(ValueError, 'Input changed'):
            distributed.resume(self.output, [1], [1])

    def test_worker_reuses_validated_outputs_without_a_marker(self):
        manifest = self.prepare(count=1, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        (self.output / 'shards/0000/COMPLETE.json').unlink()
        pipeline = self.base / 'must_not_run.py'
        pipeline.write_text('raise SystemExit(42)\n')
        distributed.run_worker(self.output, 0, 1, pipeline)
        self.assertTrue((self.output / 'shards/0000/COMPLETE.json').exists())

    def test_worker_rejects_changed_inputs_before_starting_pipeline(self):
        self.prepare(count=1, sizes=(1,), cpus=(1,))
        (self.inputs / '0.pdb').write_text('changed input')
        pipeline = self.base / 'must_not_run.py'
        pipeline.write_text('raise SystemExit(42)\n')
        with self.assertRaisesRegex(ValueError, 'Input changed'):
            distributed.run_worker(self.output, 0, 1, pipeline)

    def test_energy_cache_requires_artifacts_only_for_successful_rows(self):
        manifest = self.prepare(count=2, sizes=(1,), cpus=(1,))
        relaxed_dir = self.output / 'shards/0000/energy_results/relaxed_structures'
        relaxed_dir.mkdir(parents=True)
        files = [item['source'] for item in manifest['shards'][0]['inputs']]
        rows = [dict(PDB='0', **METRICS), dict(PDB='1', Error='Rosetta failed')]
        self.assertFalse(distributed.energy_cache_complete(rows, files, relaxed_dir))
        relaxed = relaxed_dir / '0_relaxed.pdb'
        relaxed.touch()
        self.assertFalse(distributed.energy_cache_complete(rows, files, relaxed_dir))
        relaxed.write_text('ATOM test\n')
        self.assertTrue(distributed.energy_cache_complete(rows, files, relaxed_dir))
        rows[0]['Binding_Energy'] = float('inf')
        self.assertFalse(distributed.energy_cache_complete(rows, files, relaxed_dir))

    def test_worker_checks_partial_checkpoint_integrity_before_computation(self):
        self.prepare(count=2, sizes=(1,), cpus=(1,))
        write_csv(self.output / 'shards/0000/energy_results/Energy_results.csv',
                  [dict(PDB='0', **METRICS)] * 2)
        pipeline = self.base / 'must_not_run.py'
        pipeline.write_text('raise SystemExit(42)\n')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            distributed.run_worker(self.output, 0, 1, pipeline)

    def test_success_requires_finite_energy_checkpoint_values(self):
        manifest = self.prepare(count=1, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        target = self.output/'shards/0000/energy_results/Energy_results.csv'
        write_csv(target, [dict(METRICS, PDB='0', Binding_Energy='nan')])
        with self.assertRaisesRegex(ValueError, 'energy'):
            distributed.validate_shard(self.output, manifest, 0)

    def test_worker_repairs_old_candidate_table_containing_explicit_errors(self):
        manifest = self.prepare(count=1, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        directory = self.output/'shards/0000'
        rows=distributed.read_csv(directory/'all_metrics.csv')
        rows[0]['HighFold_Error']='old fold failure'
        write_csv(directory/'all_metrics.csv',rows)
        pipeline=self.base/'refilter.py'
        pipeline.write_text("from pathlib import Path\nimport sys\nout=Path(sys.argv[sys.argv.index('--output_dir')+1])\n(out/'passed_structures.csv').write_text('PDB\\n')\n(out/'refiltered').touch()\n")
        distributed.run_worker(self.output,0,1,pipeline)
        self.assertTrue((directory/'refiltered').exists())
        status=json.loads((directory/'COMPLETE.json').read_text())
        self.assertEqual((status['failed'],status['passed']),(1,0))

    def test_repeated_merge_removes_revoked_candidate_copies(self):
        manifest = self.prepare(count=1, sizes=(1,), cpus=(1,))
        self.finish_shard(manifest['shards'][0])
        distributed.merge(self.output)
        directory=self.output/'shards/0000'
        rows=distributed.read_csv(directory/'all_metrics.csv')
        rows[0]['HighFold_Error']='fold failure'
        write_csv(directory/'all_metrics.csv',rows)
        write_csv(directory/'passed_structures.csv',[],['PDB'])
        distributed.complete_shard(self.output,0)
        distributed.merge(self.output)
        self.assertFalse((self.output/'passed/original/0.pdb').exists())
        self.assertFalse((self.output/'passed/relaxed/0_relaxed.pdb').exists())
        self.assertEqual(distributed.read_csv(self.output/'passed_structures.csv'),[])


if __name__ == '__main__':
    unittest.main()
