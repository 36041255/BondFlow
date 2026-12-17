from pathlib import Path
from argparse import Namespace


def test_rfdiffusion_mpnn_builds_one_gpu_job_per_target_design(tmp_path):
    from BondFlow.experiment.model_eval.rfdiffusion_mpnn import design_cyclic_peptides_rfdiffusion_mpnn as runner

    cases = [
        runner.CaseInfo(f'target_{index}', tmp_path / f'target_{index}.pdb', 'B', 8,
                        ('A',), (('A', ((1, 12),)),), ('A3',))
        for index in range(3)
    ]

    jobs = runner.design_jobs(cases, 4)

    assert len(jobs) == 12
    assert [(case.name, design_index) for _, case, design_index in jobs[:6]] == [
        ('target_0', 0), ('target_1', 0), ('target_2', 0),
        ('target_0', 1), ('target_1', 1), ('target_2', 1),
    ]
    assert len({(case.name, index) for _, case, index in jobs}) == len(jobs)


def test_rfdiffusion_mpnn_runs_exactly_one_backbone_for_one_design_job(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval.rfdiffusion_mpnn import design_cyclic_peptides_rfdiffusion_mpnn as runner

    case = runner.CaseInfo('target', tmp_path / 'target.pdb', 'B', 8,
                           ('A',), (('A', ((1, 12),)),), ('A3',))
    args = Namespace(
        out_root=str(tmp_path / 'out'), skip_existing=False, rfdiff_repo=str(tmp_path / 'rf'),
        ligandmpnn_repo=str(tmp_path / 'mpnn'), seed=2026, rf_config_name='base', diffuser_T=50,
        rf_cyclic=True, rf_cyc_chains='a', rf_ckpt_override_path=None, rfdiff_env='rf',
        mpnn_env='mpnn', mpnn_batch_size=1, mpnn_number_of_batches=1,
        mpnn_pack_side_chains=True, mpnn_packs_per_design=1,
        mpnn_pack_with_ligand_context=0, mpnn_checkpoint_path_sc=None,
    )
    commands = []

    def fake_run(command, cwd=None, env=None):
        commands.append(command)
        if any('run_inference.py' in item for item in command):
            assert 'inference.num_designs=1' in command
            # Upstream seeds each trajectory with its design index, not inference.seed.
            assert 'inference.design_startnum=2028' in command
            prefix = Path(next(item.split('=', 1)[1] for item in command
                               if item.startswith('inference.output_prefix=')))
            prefix.with_name(prefix.name + '_2028.pdb').write_text('RF backbone')
        else:
            output = Path(command[command.index('--out_folder') + 1]) / 'packed'
            output.mkdir(parents=True)
            (output / 'packed.pdb').write_text('designed structure')

    monkeypatch.setattr(runner, '_run_cmd', fake_run)
    row = runner._run_single_case(case, 0, 2, '5', args)

    assert len(commands) == 2
    assert row['status'] == 'ok'
    assert Path(row['output_pdb']).name == 'design_003_seed2028.pdb'
