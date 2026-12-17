"""Scientific invariants for whole-chain deduplication and US-align distances."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiment/analysis/peptide_landscape/usalign_landscape.py"


@pytest.fixture
def module():
    assert SCRIPT.exists(), "US-align landscape module must exist"
    spec = importlib.util.spec_from_file_location("usalign_landscape", SCRIPT)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_greedy_dedup_uses_strict_threshold_and_does_not_chain(module):
    # A~B and B~C must not transitively imply A~C. Exactly .5 is retained.
    rmsd = np.array([[0, .3, .7, .5], [.3, 0, .3, .8], [.7, .3, 0, .9], [.5, .8, .9, 0]])
    reps, assignment = module.greedy_representatives(rmsd, .5)
    np.testing.assert_array_equal(reps, [0, 2, 3])
    np.testing.assert_array_equal(assignment, [0, 0, 2, 3])
    assert np.all(rmsd[np.arange(4), assignment] < .5)


def test_joint_dedup_preserves_source_and_different_topology_membership(module):
    records = [
        {"source": "natural", "length": 10, "sequence": "C" * 10, "bonds": [{"res1": 1, "atom1": "SG", "res2": 5, "atom2": "SG", "type": "disulfide"}]},
        {"source": "natural", "length": 10, "sequence": "C" * 10, "bonds": [{"res1": 1, "atom1": "SG", "res2": 5, "atom2": "SG", "type": "disulfide"}]},
        {"source": "bondflow", "length": 10, "sequence": "C" * 10, "bonds": [{"res1": 1, "atom1": "SG", "res2": 5, "atom2": "SG", "type": "disulfide"}]},
        {"source": "natural", "length": 10, "sequence": "C" * 10, "bonds": [{"res1": 1, "atom1": "SG", "res2": 8, "atom2": "SG", "type": "disulfide"}]},
    ]
    groups = module.joint_groups(records, np.arange(4), np.zeros(4, int))
    assert len(groups) == 3
    assert sorted(len(g["members"]) for g in groups) == [1, 1, 2]


def test_independent_cycle_rank_counts_residue_level_peptide_loops(module):
    linear = {"length": 8, "bonds": []}
    head_tail = {"length": 8, "bonds": [
        {"res1": 1, "res2": 8, "type": "head_tail"},
    ]}
    two_disulfides = {"length": 10, "bonds": [
        {"res1": 1, "res2": 5, "type": "disulfide"},
        {"res1": 3, "res2": 9, "type": "disulfide"},
    ]}
    combined = {"length": 10, "bonds": head_tail["bonds"] + two_disulfides["bonds"]}

    assert module.independent_cycle_rank(linear) == 0
    assert module.independent_cycle_rank(head_tail) == 1
    assert module.independent_cycle_rank(two_disulfides) == 2
    assert module.independent_cycle_rank(combined) == 3


def test_independent_cycle_rank_does_not_double_count_duplicate_residue_edges(module):
    record = {"length": 8, "bonds": [
        {"res1": 2, "res2": 7, "atom1": "SG", "atom2": "SG", "type": "disulfide"},
        {"res1": 7, "res2": 2, "atom1": "SG", "atom2": "SG", "type": "disulfide"},
    ]}
    assert module.independent_cycle_rank(record) == 1


def test_symmetric_distance_uses_both_full_chain_normalizations(module):
    tm1=np.array([[1, .8], [.4, 1]])
    tm2=np.array([[1, .4], [.8, 1]])
    result=module.structural_distance(tm1,tm2)
    np.testing.assert_allclose(result,[[0,.4],[.4,0]])
    assert np.array_equal(result,result.T)
    with pytest.raises(ValueError):
        module.structural_distance(np.array([[1,np.nan],[np.nan,1]]),tm2)


def test_parse_tabular_alignment_retains_full_lengths_and_coverage(module):
    result=module.parse_alignment_table("#PDBchain1\tPDBchain2\tTM1\tTM2\tRMSD\tID1\tID2\tIDali\tL1\tL2\tLali\n@a.pdb\tb.pdb\t3/10\t3/10\na.pdb\tb.pdb\t0.8\t0.4\t1.2\t0.1\t0.1\t0.2\t10\t20\t8\n")
    assert len(result)==1
    assert result[0]["tm1"]==.8 and result[0]["tm2"]==.4
    assert result[0]["lali"]==8
    assert result[0]["length1"]==10 and result[0]["length2"]==20


def test_native_batch_handles_cyclic_equivalence_and_resumes_checkpoint(module, tmp_path):
    binary = os.environ.get("USALIGN_TEST_BINARY")
    if not binary:
        pytest.skip("Set USALIGN_TEST_BINARY to check the actual native executable")
    ca_dir, batches = tmp_path / "ca", tmp_path / "batches"
    ca_dir.mkdir(); batches.mkdir()
    coords = np.random.default_rng(13).normal(size=(14, 3)) * 4
    module.write_ca(ca_dir / "row_5.pdb", coords, "A" * 14)
    module.write_ca(ca_dir / "row_9.pdb", np.roll(coords, 4, axis=0) + [3, 7, -5], "A" * 14)
    pairs = np.array([[5, 9]])
    job = (binary, str(ca_dir), str(batches), "test_provenance", 0, 3, pairs)
    first = module.run_batch(job)
    assert not first["cached"]
    with np.load(first["path"]) as data:
        assert data["tm1"][0] == pytest.approx(1)
        assert data["tm2"][0] == pytest.approx(1)
        assert data["lali"][0] == 14
    assert module.run_batch(job)["cached"]
    with pytest.raises(ValueError, match="provenance"):
        module.run_batch((binary, str(ca_dir), str(batches), "changed", 0, 3, pairs))
