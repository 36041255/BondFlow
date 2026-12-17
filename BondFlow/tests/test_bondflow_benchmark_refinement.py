from pathlib import Path
from types import SimpleNamespace


def test_benchmark_config_builder_sets_refinement_steps(tmp_path):
    from BondFlow.experiment.model_eval.bondflow_cyc.build_cycpep_benchmark_configs import _build_config

    config = _build_config(
        template_cfg={'inference': {}},
        pdb_path=tmp_path / 'target.pdb',
        output_prefix=str(tmp_path / 'designs'),
        target_chains=['A'],
        new_length_range='8-16',
        hotspots=[],
        guidance_cfg=None,
        num_designs=1,
        num_cycle=1,
        inference_step=200,
        sidechain_refine_steps=50,
    )

    assert config['inference']['inference_step'] == 200
    assert config['inference']['sidechain_refine_steps'] == 50


def test_benchmark_runner_forwards_refinement_steps(tmp_path):
    from BondFlow.experiment.model_eval.benchmark_models import build_command

    command = build_command(
        'bondflow', {'benchmark_dir': str(tmp_path)},
        {'num_designs': 1, 'sidechain_refine_steps': 50}, tmp_path / 'out', ['0'],
    )

    assert command[command.index('--sidechain-refine-steps') + 1] == '50'


def test_sampler_refinement_steps_default_to_100_and_allow_override():
    from BondFlow.models.refinement_config import configured_sidechain_refine_steps

    config = SimpleNamespace(inference=SimpleNamespace())
    assert configured_sidechain_refine_steps(config) == 100

    config.inference.sidechain_refine_steps = 50
    assert configured_sidechain_refine_steps(config) == 50


def test_benchmark_yaml_selects_200_sampling_and_50_refinement():
    import yaml

    config_path = Path(__file__).parents[1] / 'config/benchmark/cyclic_peptide.yaml'
    config = yaml.safe_load(config_path.read_text())
    bondflow = config['models']['bondflow']

    assert bondflow['inference_step'] == 200
    assert bondflow['sidechain_refine_steps'] == 50
