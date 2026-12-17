import pytest


pyrosetta = pytest.importorskip("pyrosetta")


def test_custom_bond_csv_removes_terminal_variants_for_head_to_tail(tmp_path):
    from pyrosetta import pose_from_sequence, rosetta

    if not rosetta.basic.was_init_called():
        pyrosetta.init("-ignore_unrecognized_res true -mute all -multithreading:total_threads 1")

    from BondFlow.experiment.analysis.energy import apply_custom_bonds

    pose = pose_from_sequence("AAAA")
    pdb_info = rosetta.core.pose.PDBInfo(pose)
    for residue_index in range(1, pose.total_residue() + 1):
        pdb_info.chain(residue_index, "A")
        pdb_info.number(residue_index, residue_index)
    pose.pdb_info(pdb_info)

    bond_file = tmp_path / "head_tail.csv"
    bond_file.write_text(
        "res1_chain,res1_idx,atom1_name,res2_chain,res2_idx,atom2_name,is_valid\n"
        "A,1,N,A,4,C,1\n"
    )

    applied = apply_custom_bonds(pose, str(bond_file), strict=True)

    assert applied == 1
    assert pose.residue(1).is_bonded(pose.residue(4))
    assert not pose.residue(1).is_lower_terminus()
    assert not pose.residue(4).is_upper_terminus()


def test_head_to_tail_closes_chain_endpoints_with_one_missing_terminal_variant():
    from pyrosetta import pose_from_sequence, rosetta
    from BondFlow.experiment.analysis.energy import _try_head_tail_cyclization

    if not rosetta.basic.was_init_called():
        pyrosetta.init('-ignore_unrecognized_res true -mute all -multithreading:total_threads 1')
    pose = pose_from_sequence('AAAA')
    rosetta.core.pose.remove_variant_type_from_pose_residue(
        pose, rosetta.core.chemical.VariantType.LOWER_TERMINUS_VARIANT, 1)
    assert not pose.residue(1).is_lower_terminus()
    assert not _try_head_tail_cyclization(pose, 2, 'N', 4, 'C')

    assert _try_head_tail_cyclization(pose, 1, 'N', 4, 'C')
    assert pose.residue(1).connected_residue_at_lower() == 4
    assert pose.residue(4).connected_residue_at_upper() == 1


def test_head_to_tail_detection_does_not_join_distinct_blank_chains():
    from pyrosetta import pose_from_sequence, rosetta

    if not rosetta.basic.was_init_called():
        pyrosetta.init("-ignore_unrecognized_res true -mute all -multithreading:total_threads 1")

    from BondFlow.experiment.analysis.energy import _try_head_tail_cyclization

    pose = pose_from_sequence("AA")
    second_chain = pose_from_sequence("AA")
    rosetta.core.pose.append_pose_to_pose(pose, second_chain, True)
    pdb_info = rosetta.core.pose.PDBInfo(pose)
    for residue_index in range(1, pose.total_residue() + 1):
        pdb_info.chain(residue_index, " ")
    pose.pdb_info(pdb_info)

    assert not _try_head_tail_cyclization(pose, 2, "C", 3, "N")
    assert not pose.residue(2).is_bonded(pose.residue(3))


def test_first_model_pdb_text_discards_later_models_and_keeps_headers(tmp_path):
    from BondFlow.experiment.analysis.evaluate_benchmark_designs import _first_model_pdb_text
    from pyrosetta import pose_from_sequence, rosetta

    if not rosetta.basic.was_init_called():
        pyrosetta.init('-ignore_unrecognized_res true -mute all -multithreading:total_threads 1')
    source = pose_from_sequence('AAAA')
    second_chain = pose_from_sequence('AAAA')
    rosetta.core.pose.append_pose_to_pose(source, second_chain, True)
    pdb_info = rosetta.core.pose.PDBInfo(source)
    for residue_idx in range(1, 9):
        pdb_info.chain(residue_idx, 'A' if residue_idx <= 4 else 'B')
        pdb_info.number(residue_idx, residue_idx if residue_idx <= 4 else residue_idx - 4)
    source.pdb_info(pdb_info)
    source_path = tmp_path / 'single.pdb'
    source.dump_pdb(str(source_path))
    atom_lines = [line for line in source_path.read_text().splitlines(keepends=True)
                  if line.startswith(('ATOM', 'TER'))]
    multi = (
        'HEADER    MULTI FIXTURE\n'
        'MODEL        1\n' + ''.join(atom_lines) + 'ENDMDL\n'
        'MODEL        2\n' + ''.join(atom_lines) + 'ENDMDL\nEND\n'
    )

    first = _first_model_pdb_text(multi)

    assert first is not None
    assert 'HEADER    MULTI FIXTURE' in first
    assert not any(line[:6].strip() in {'MODEL', 'ENDMDL'} for line in first.splitlines())
    assert first.count('ATOM') == len([line for line in atom_lines if line.startswith('ATOM')])
    assert first.rstrip().endswith('END')

    from pyrosetta import pose_from_file
    first_path = tmp_path / 'first_model.pdb'
    first_path.write_text(first)
    pose = pose_from_file(str(first_path))
    assert pose.total_residue() == 8
