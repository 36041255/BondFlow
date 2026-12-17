"""Behavioral checks for migrated science; run with analysis Python on n15."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'BondFlow/experiment/analysis/run_knottin_pipeline.sh'
EXPECTED_THRESHOLDS = {'Binding_Energy': -40, 'SAP_total': 35, 'PLDDT': 80,
    'scRMSD': 3, 'dslf_fa13': -1, 'target_chain_Energy_per_Res': 10,
    'Disulfide_Bonds': 0, 'Amide_Bonds': 0, 'Lactone_Bonds': 0,
    'Covalent_Bonds': 2, 'Hydrogen_Bonds_Inter_Chain': 0,
    'Hydrogen_Bonds_Intra_Target_Chain': 0, 'Hydrogen_Bonds_Total': 0, 'Rg_Calpha': 50}


class ShellDefaultsTests(unittest.TestCase):
    def test_all_remote_scientific_defaults_are_forwarded(self):
        with tempfile.TemporaryDirectory() as directory:
            env = os.environ.copy()
            env.update(PIPELINE_DRY_RUN='1', SLURM_JOB_ID='test', SLURM_JOB_NUM_NODES='5', SLURM_CPUS_PER_TASK='32',
                       BOND_FLOW_ROOT=str(ROOT), OUTPUT_DIR=directory)
            env.pop('THRESHOLDS', None)
            result = subprocess.run(['bash', str(SCRIPT)], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = result.stdout
        thresholds = json.JSONDecoder().raw_decode(output.split('--thresholds ', 1)[1])[0]
        self.assertEqual(thresholds, EXPECTED_THRESHOLDS)
        for flag in ['--resume-from-relaxed', '--extract_dslf_fa13', '--extract_interchain_dslf_energy',
                     '--interchain_dslf_missing_penalty 1000000', '--extract_fa_dun', '--extract_packstat',
                     '--exclude-interchain-covalent-from-binding', '--constraint-weight 1',
                     '--constraint-dihedral-sigma 20.0', '--constrain-in-relax', '--no-disulfide-constraints']:
            self.assertIn(flag, output)
        self.assertNotIn('--no-cyclic-constraints', output)
        self.assertNotIn('--run-complex-highfold', output)


@unittest.skipUnless(os.environ.get('BOND_FLOW_SCIENCE_TEST') == '1', 'science checks run on n15')
class ScienceMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from BondFlow.experiment.analysis import energy
        from BondFlow.experiment.analysis import knottin_pipeline
        cls.energy, cls.pipeline = energy, knottin_pipeline
        energy._init_pyrosetta_once()

    def test_hydrogen_bonds_match_rosetta_hbondset_count(self):
        import pyrosetta
        from pyrosetta import rosetta
        pose = pyrosetta.pose_from_sequence('AAAAAAAAAAAA')
        for i in range(1, pose.total_residue()+1):
            pose.set_phi(i, -60); pose.set_psi(i, -45); pose.set_omega(i, 180)
        pyrosetta.get_fa_scorefxn()(pose)
        hbond_set = rosetta.core.scoring.hbonds.HBondSet()
        rosetta.core.scoring.hbonds.fill_hbond_set(pose, False, hbond_set)
        self.assertGreater(hbond_set.nhbonds(), 0)
        result = self.energy.calculate_hydrogen_bonds(pose, target_chain_id='A')
        self.assertEqual(result['total'], hbond_set.nhbonds())
        self.assertEqual(result['intra_target_chain'], hbond_set.nhbonds())

    def test_complete_scoring_cli_accepts_remote_options(self):
        result = subprocess.run([sys.executable, str(ROOT/'BondFlow/experiment/analysis/knottin_pipeline.py'), '--help'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ['--extract_packstat', '--extract_fa_dun', '--run-complex-highfold',
                       '--no-disulfide-constraints', '--exclude-interchain-covalent-from-binding',
                       '--resume-from-relaxed']:
            self.assertIn(option, result.stdout)

    def test_cpu_workers_get_disjoint_affinity(self):
        function = self.pipeline.initialize_highfold_cpu_worker
        class Counter:
            value = 0
            def get_lock(self):
                from contextlib import nullcontext
                return nullcontext()
        counter = Counter()
        with patch('os.sched_setaffinity') as set_affinity:
            function([(0,1),(2,3)], counter)
            function([(0,1),(2,3)], counter)
            self.assertEqual([c.args[1] for c in set_affinity.call_args_list], [(0,1),(2,3)])

    def test_highfold_constraints_can_be_disabled_without_changing_detected_topology(self):
        pdb = ROOT/'outputs/highfold_n15_smoke_20261028/inputs/final_refined_structure_3_chainA.pdb'
        with tempfile.TemporaryDirectory() as output:
            with patch.object(self.pipeline, 'run_highfold_for_sequence', return_value=(80.,None)) as run:
                self.pipeline.evaluate_single_structure(str(pdb), str(pdb), output, gpu_id='cpu', no_disulfide_constraints=True)
            self.assertTrue(run.called)
            self.assertEqual(run.call_args.args[1], [])


if __name__ == '__main__':
    unittest.main()
