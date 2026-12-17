from pathlib import Path

import yaml


def write_complex(path: Path):
    lines = []
    serial = 0
    for chain, residues in (("A", [("ALA", 1), ("CYS", 113)]),
                            ("B", [("ALA", 1), ("CYS", 2), ("GLY", 3)])):
        for resname, resnum in residues:
            for atom, xyz, element in (("N", (0.0, 0.0, 0.0), "N"),
                                       ("CA", (1.0, 0.0, 0.0), "C"),
                                       ("C", (2.0, 0.0, 0.0), "C"),
                                       ("O", (2.5, 0.0, 0.0), "O"),
                                       ("CB", (1.0, 1.0, 0.0), "C")):
                serial += 1
                lines.append(
                    f"ATOM  {serial:5d} {atom:^4s} {resname:>3s} {chain}{resnum:4d}    "
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{80.0:6.2f}          {element:>2s}\n"
                )
            if resname == "CYS":
                serial += 1
                lines.append(
                    f"ATOM  {serial:5d} {'SG':^4s} {resname:>3s} {chain}{resnum:4d}    "
                    f"{1.0:8.3f}{2.0:8.3f}{0.0:8.3f}{1.0:6.2f}{80.0:6.2f}          S\n"
                )
        lines.append("TER\n")
    path.write_text("".join(lines) + "END\n")
    return path


def test_boltz2_input_uses_sequences_cyclic_peptide_and_optional_covalent_bond(tmp_path):
    from BondFlow.experiment.model_eval.boltz2_fold import make_spec, read_complex

    info = read_complex(write_complex(tmp_path / "complex.pdb"))
    assert info["protein_cys_index"] == 2
    assert info["peptide_cys_index"] == 2

    plain = make_spec(info)
    peptide = plain["sequences"][1]["protein"]
    assert peptide["sequence"] == "ACG"
    assert peptide["cyclic"] is True
    assert peptide["msa"] == "empty"
    assert "constraints" not in plain

    linked = make_spec(info, assume_disulfide=True)
    assert linked["constraints"] == [{"bond": {
        "atom1": ["A", 2, "SG"], "atom2": ["B", 2, "SG"]
    }}]


def test_boltz_command_limits_sample_parallelism_for_v100(tmp_path):
    from types import SimpleNamespace
    from BondFlow.experiment.model_eval.boltz2_fold import boltz_command

    args = SimpleNamespace(
        python="/env/bin/python", cache=tmp_path / "cache", recycling_steps=3,
        sampling_steps=200, samples=3,
    )
    command = boltz_command(args, tmp_path / "input.yaml", tmp_path / "out")
    assert command[:3] == ["/env/bin/python", str(Path(__file__).parents[1] / "experiment/model_eval/boltz2_v100_cli.py"), "predict"]
    assert command[command.index("--max_parallel_samples") + 1] == "1"
    assert command[command.index("--no_kernels")] == "--no_kernels"


def test_prediction_dir_matches_boltz_out_dir_layout(tmp_path):
    from BondFlow.experiment.model_eval.boltz2_fold import prediction_dir

    assert prediction_dir(tmp_path / "unlinked", "123_unlinked") == (
        tmp_path / "unlinked" / "boltz_results_123_unlinked" / "predictions" / "123_unlinked"
    )


def test_v100_uses_full_precision_for_boltz2_trainer():
    from BondFlow.experiment.model_eval.boltz2_v100_cli import compatible_trainer

    captured = {}

    def trainer_class(**kwargs):
        captured.update(kwargs)
        return kwargs

    trainer = compatible_trainer(trainer_class, (7, 0))
    result = trainer(precision="bf16-mixed")

    assert result["precision"] == 32
    assert captured["precision"] == 32
