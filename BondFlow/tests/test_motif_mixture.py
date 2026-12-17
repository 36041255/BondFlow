import random
import unittest
from pathlib import Path

from omegaconf import OmegaConf

from BondFlow import motif_mixture as mixture
from BondFlow.data.utils import Target, process_target


class MotifMixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = OmegaConf.load(Path(__file__).parents[1] / "config/TL1A_DR3_competitive_mixture.yaml")
        cls.pdb = process_target(cls.cfg.design_config.input_pdb, parse_hetatom=False,
                                 center=False, parse_link=True, link_csv_path=cls.cfg.preprocess.link_config)
        cls.designs = {name: design for name, _, _, design in mixture.motif_configs(cls.cfg)}

    def test_full_chains_keep_internal_linkers(self):
        for name in ("A", "AB"):
            design = OmegaConf.create(self.designs[name])
            design.length[0] = 28
            target = Target(design, self.pdb, nc_pos_prob=0, inference=True)
            expected = target.full_origin_pdb_idx[1:29]
            self.assertEqual(target.pdb_idx_full[:28], expected)
            self.assertEqual(len(target.pdb_idx_full), 28 + 3 * 164)
            tokens = dict(zip(self.pdb["pdb_idx"], self.pdb["seq"]))
            self.assertEqual(target.pdb_seq_full[:28].tolist(), [int(tokens.get(o, 20)) for o in expected])

    def test_batch_has_distinct_layouts_and_both_orders(self):
        design = OmegaConf.create(self.designs["A"])
        design.length[0] = 28
        targets = mixture.layout_targets(design, self.pdb, 8, random.Random(42))
        layouts = [tuple(t.full_origin_pdb_idx[1:29]) for t in targets]
        self.assertEqual(len(set(layouts)), 8)
        self.assertEqual({next(r for c, r in layout if not r.startswith("NEW"))
                          for layout in layouts}, {"57", "60"})
        for target, layout in zip(targets, layouts):
            self.assertEqual(target.pdb_idx_full[:28], list(layout))
            self.assertEqual(sum(not r.startswith("NEW") for _, r in layout), 4)

    def test_only_one_layout_still_fills_batch(self):
        design = OmegaConf.create(self.designs["B"])
        design.length[0] = 12
        design.contigs[0] = ["New_4-4", "D/72-74:seq_FIX:str_FIX", "New_5-5"]
        targets = mixture.layout_targets(design, self.pdb, 8, random.Random(1))
        self.assertEqual(len(targets), 8)
        self.assertTrue(all(t.full_origin_pdb_idx[5] == ("D", "72") for t in targets))

    def test_linker_closure_preserves_fixed_frames(self):
        import torch
        from BondFlow.models import peptide_closure

        idx = [self.pdb["pdb_idx"].index(("D", str(i))) for i in range(57, 64)]
        native = torch.as_tensor(self.pdb["xyz_14"])[idx, :3].float()
        xyz = native.clone()
        xyz[2:4] += 2.0
        move = torch.tensor([False, True, True, True, True, False, False])
        result = peptide_closure.close_linkers(xyz, move, [], 150)
        self.assertTrue(torch.equal(result[~move], native[~move]))
        cn = (result[:-1, 2] - result[1:, 0]).norm(dim=-1)
        self.assertLess((cn - 1.33).abs().max().item(), 0.12)

    def test_geometry_reports_breaks_and_unpaired_cys(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            for stage, prefix in (("pre_refine", "final_structure_"), ("post_refine", "final_refined_structure_")):
                folder = Path(temp) / stage
                folder.mkdir()
                data = []
                for i in range(2):
                    for j, name in enumerate(("N", "CA", "C", "SG")):
                        x = 8.0 * i + j
                        data.append(f"ATOM  {len(data)+1:5d} {name:^4} CYS A{i+1:4d}    "
                                    f"{x:8.3f}{0.:8.3f}{0.:8.3f}  1.00  0.00          {name[0]:>2}\n")
                (folder / f"{prefix}0.pdb").write_text("".join(data))
            (folder / "bonds_final_refined_structure_0.txt").write_text("is_valid\n")
            result = mixture.assess_candidate(Path(temp), 0)
            self.assertEqual(result["max_cn"], 6.)
            self.assertEqual(result["max_ca_shift"], 0.)
            self.assertEqual(result["min_receptor_distance"], "")
            self.assertEqual(result["pre_max_cn"], 6.)
            self.assertEqual(result["bad_cn_pairs"], "1-2")
            self.assertEqual(result["unpaired_cys"], 2)
            self.assertFalse(result["passes_geometry"])

    def test_batch_plan_is_shared_across_workers(self):
        variants = list(mixture.motif_configs(self.cfg))
        plan = mixture.batch_plan(variants, 4, 42)
        self.assertEqual(len(plan), 4)
        self.assertEqual(len({length for _, length in plan}), 4)
        self.assertEqual(plan, mixture.batch_plan(variants, 4, 42))
        for name, length in plan:
            low, high = self.cfg.design_config.motif_variants[name].length
            self.assertTrue(low <= length <= high)
        fixed = [("B", 1, (13, 13), {})]
        self.assertEqual(mixture.batch_plan(fixed, 3, 42), [("B", 13)] * 3)
