import unittest
from pathlib import Path

from Bio.PDB import PDBParser
import yaml

from BondFlow.experiment.model_eval.benchmark_config import load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'BondFlow/config/benchmark/lnr_smoke.yaml'


class LNRBenchmarkConfigTests(unittest.TestCase):
    def test_lnr_is_an_independent_five_target_smoke_dataset(self):
        config = load_config(CONFIG, repo_root=ROOT)
        self.assertEqual(config['run']['datasets'], ['lnr'])
        self.assertEqual(config['run']['models'], [
            'bondflow', 'apcyc', 'cp_composer', 'afcycdesign',
            'rfdiffusion_mpnn', 'diffpepbuilder', 'boltzgen',
        ])

        dataset = config['datasets']['lnr']
        self.assertEqual(
            Path(dataset['benchmark_dir']),
            Path('/data/xjt/BondFlow/LNR/pdbs'),
        )
        targets = ['1bjr', '1d4t', '1fiw', '1t4f', '3pkn']
        self.assertEqual(dataset['targets'], targets)
        self.assertEqual(set(dataset['cases']), set(targets))

        parser = PDBParser(QUIET=True)
        for target in targets:
            case = dataset['cases'][target]
            path = Path(dataset['benchmark_dir']) / f'{target}.pdb'
            chains = {chain.id for chain in parser.get_structure(target, str(path))[0]}
            self.assertIn(case['peptide_chain'], chains)
            self.assertTrue(case['receptor_chains'])
            self.assertTrue(set(case['receptor_chains']).issubset(chains))
            self.assertNotIn(case['peptide_chain'], case['receptor_chains'])


if __name__ == '__main__':
    unittest.main()
