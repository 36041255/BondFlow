import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from BondFlow.experiment.model_eval.performance import StageTimings, aggregate_task_timings
except ImportError:
    StageTimings = aggregate_task_timings = None


class PerformanceTests(unittest.TestCase):
    def test_aggregate_uses_actual_jsonl_key_and_excludes_invalid_durations(self):
        self.assertIsNotNone(aggregate_task_timings, 'JSONL timing aggregation is missing')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tasks.jsonl'
            records = [{'generation_task_seconds': n} for n in (10, 20, 30)]
            records += [{'generation_task_seconds': None}, {'generation_task_seconds': -1},
                        {'generation_task_seconds': float('nan')}, {'error': 'failed'}]
            path.write_text(''.join(json.dumps(r) + '\n' for r in records))
            result = aggregate_task_timings(path)
        self.assertEqual(result['generation_task_seconds_n'], 3)
        self.assertEqual(result['generation_task_seconds_mean'], 20)
        self.assertEqual(result['generation_task_seconds_median'], 20)

    def test_disabled_stage_timing_does_not_synchronize(self):
        self.assertIsNotNone(StageTimings, 'Stage profiling is missing')
        with patch('torch.cuda.synchronize') as synchronize:
            timer = StageTimings(device='cuda:0', enabled=False)
            started = timer.start()
            timer.stop('sampling_seconds', started)
            self.assertEqual(timer.seconds, {})
            synchronize.assert_not_called()

    def test_stage_timing_returns_elapsed_for_nested_stage_accounting(self):
        self.assertIsNotNone(StageTimings, 'Stage profiling is missing')
        timer = StageTimings(device='cpu', enabled=True)
        outer = timer.start()
        inner = timer.start()
        inner_elapsed = timer.stop('model_load_seconds', inner)
        outer_elapsed = timer.stop('sampler_init_seconds', outer)
        self.assertIsInstance(inner_elapsed, float)
        self.assertIsInstance(outer_elapsed, float)
        self.assertGreaterEqual(outer_elapsed, inner_elapsed)

    def test_default_sidechain_refine_steps_is_fifty(self):
        from BondFlow.models.sampler import DEFAULT_SIDECHAIN_REFINE_STEPS
        self.assertEqual(DEFAULT_SIDECHAIN_REFINE_STEPS, 50)

    def test_model_cache_shares_weights_across_targets_but_invalidates_config(self):
        from omegaconf import OmegaConf
        import torch
        from BondFlow.models.sampler import Sampler
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / 'model.yaml'
            config_path.write_text('model:\n  ckpt_path: dummy.pt\n  width: 1\n  unused_training_field: ${training.absent}\n')
            cache = {}
            def sampler(target):
                result = object.__new__(Sampler)
                result._conf = OmegaConf.create({'model': {'model_config_path': str(config_path)},
                                                'design_config': {'input_pdb': target}})
                result.device = 'cpu'
                result._model_cache = cache
                if StageTimings is not None:
                    result.profiler = StageTimings(device='cpu', enabled=True)
                return result
            with patch('BondFlow.models.sampler.build_design_model', side_effect=lambda *a, **k: torch.nn.Linear(1, 1)) as build:
                first = sampler('a.pdb').load_model('apm_backbone')
                first.last_input_feats = {'previous_target': torch.ones(1)}
                second = sampler('b.pdb').load_model('apm_backbone')
                self.assertIs(first, second, 'Each task reloads identical weights')
                self.assertIsNone(second.last_input_feats, 'Previous target tensors leaked through cache')
                self.assertEqual(build.call_count, 1)
                config_path.write_text('model:\n  ckpt_path: dummy.pt\n  width: 2\n')
                third = sampler('a.pdb').load_model('apm_backbone')
                self.assertIsNot(first, third)
                self.assertEqual(build.call_count, 2)

    def test_quiet_bond_guidance_preserves_updates_without_per_step_tensor_logs(self):
        import contextlib
        import io
        import torch
        from omegaconf import OmegaConf
        from BondFlow.models.guidance import SoftBondCountGuidance

        config = OmegaConf.create({
            'mode': 'at_least_N', 'target_N': 1, 'weight': 2.0,
            'schedule': 'exp', 'power': 0, 'n_steps': 1,
            'sinkhorn_iters': 5, 'entropy_weight': 0.05,
            'min_bond_distance': 0, 'suppress_adjacent_weight': 0.1,
        })
        ss = torch.tensor([[[0.0, .4, .2, .1], [.4, 0.0, .2, .1],
                            [.2, .2, 0.0, .4], [.1, .1, .4, 0.0]]])
        mask = torch.ones_like(ss, dtype=torch.bool)
        mask[:, range(4), range(4)] = False
        inputs = {'ss_t_2': ss.clone()}
        context = {'t_1': torch.tensor([0.5]), 'masks': {'bond_mask': mask}}
        quiet = SoftBondCountGuidance(config)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            quiet_result = quiet.post_step({'ss_t_2': ss.clone()}, **context)['ss_t_2']
        self.assertEqual(output.getvalue(), '')
        config.debug = True
        verbose = SoftBondCountGuidance(config)
        with contextlib.redirect_stdout(io.StringIO()):
            verbose_result = verbose.post_step({'ss_t_2': ss.clone()}, **context)['ss_t_2']
        self.assertTrue(torch.equal(quiet_result, verbose_result))


if __name__ == '__main__':
    unittest.main()
