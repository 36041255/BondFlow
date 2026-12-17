"""Check geometry metrics used to audit one-dimensional projection collisions."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "experiment/analysis/peptide_landscape/audit_conformation_bands.py"


@pytest.fixture
def audit():
    assert SCRIPT.is_file(), "The conformation-band audit module must exist"
    spec = importlib.util.spec_from_file_location("audit_conformation_bands", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_alignment_removes_only_proper_rotation_and_translation(audit):
    rng = np.random.default_rng(3)
    reference = rng.normal(size=(14, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation[:, -1] *= np.linalg.det(rotation)
    mobile = reference @ rotation + [3., -8., 4.]
    aligned, rmsd = audit.superpose(reference, mobile)
    np.testing.assert_allclose(aligned, reference, atol=1e-12)
    assert rmsd < 1e-12
    _, mirror_rmsd = audit.superpose(reference, reference * [-1, 1, 1])
    assert mirror_rmsd > .3


def test_cyclic_shift_is_enabled_only_for_two_closed_backbones(audit):
    reference = np.random.default_rng(4).normal(size=(10, 3))
    mobile = np.roll(reference, 3, axis=0) + 7
    cyclic = audit.compare_equal_length(reference, mobile, cyclic=True)
    ordinary = audit.compare_equal_length(reference, mobile, cyclic=False)
    assert cyclic["ca_rmsd"] < 1e-12
    assert cyclic["long_range_drmsd"] < 1e-12
    assert cyclic["best_shift"] == 7
    assert ordinary["ca_rmsd"] > .3


def test_long_range_metric_measures_distance_matrix_in_angstroms(audit):
    reference = np.column_stack([np.arange(8.), np.zeros((8, 2))])
    mobile = reference.copy()
    mobile[-1, 0] += 2
    result = audit.compare_equal_length(reference, mobile)
    # Six unordered pairs have sequence separation >=5; three include residue 8.
    assert result["long_range_drmsd"] == pytest.approx(np.sqrt(2))
    assert result["ca_rmsd"] > 0


def test_no_long_range_pairs_is_missing_instead_of_zero(audit):
    coords = np.eye(4, 3)
    result = audit.compare_equal_length(coords, coords)
    assert np.isnan(result["long_range_drmsd"])
    assert result["ca_rmsd"] < 1e-12


def test_batched_pair_metrics_agree_with_single_pair_metrics(audit):
    coords = np.random.default_rng(7).normal(size=(5, 12, 3))
    cyclic = np.array([True, True, False, False, False])
    result = audit.compare_length_group((np.arange(5), coords, cyclic))
    assert len(result["row_i"]) == 10
    for i, j, rmsd, drmsd, shift in zip(result["row_i"], result["row_j"],
                                      result["ca_rmsd"], result["long_range_drmsd"],
                                      result["best_shift"]):
        expected = audit.compare_equal_length(coords[i], coords[j], bool(cyclic[i] and cyclic[j]))
        assert rmsd == pytest.approx(expected["ca_rmsd"], abs=1e-6)
        assert drmsd == pytest.approx(expected["long_range_drmsd"], abs=1e-6)
        assert shift == expected["best_shift"]


def test_actual_modified_residue_is_not_accepted_as_canonical_sequence(audit):
    result = audit.residue_diagnostics(["GLY", "4BF", "CYS"], "GYC")
    assert result["observed_sequence"] == "GFC"
    assert result["noncanonical_residues"] == [{"position": 2, "name": "4BF"}]
    assert not result["strict_standard"]
    assert not result["sequence_matches"]
    assert audit.residue_diagnostics(["GLY", "TYR", "CYS"], "GYC")["strict_standard"]
