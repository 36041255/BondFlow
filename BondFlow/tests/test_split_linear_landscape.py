"""Regression checks for cache alignment and the split-panel scientific semantics."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "experiment/analysis/peptide_landscape/split_linear.py"
spec = importlib.util.spec_from_file_location("split_linear", SCRIPT)
landscape = importlib.util.module_from_spec(spec)
spec.loader.exec_module(landscape)


def make_cache(tmp_path):
    records = [
        {"id": "repeated", "source": "bondflow", "bonds": [], "valid": True},
        {"id": "pdb:A", "source": "natural", "bonds": [{"type": "disulfide"}], "valid": True},
        {"id": "repeated", "source": "bondflow", "bonds": [{"type": "head_tail"}], "valid": True},
    ]
    np.savez(tmp_path / "topology_structure_axes_features.npz",
             ids=np.array([r["id"] for r in records]),
             topology_features=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
             conformation_features=np.array([[1], [2], [3]], dtype=np.float32))
    (tmp_path / "topology_structure_axes_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records))
    old = tmp_path / "umap_separate_axes"
    old.mkdir()
    np.savez(old / "axes_n30_seed0.npz", row_index=np.array([2, 0, 1]),
             axes=np.array([[7, 30], [8, 10], [9, 20]], dtype=float))
    hashes = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
              for name in ("topology_structure_axes_features.npz", "topology_structure_axes_records.jsonl")}
    (old / "umap_axes_summary.json").write_text(json.dumps({"cache_sha256": hashes, "n_records": 3}))
    return old


def test_partition_and_reused_y_preserve_rows_with_repeated_ids(tmp_path):
    old = make_cache(tmp_path)
    data = landscape.load_cache(tmp_path, old / "axes_n30_seed0.npz")
    np.testing.assert_array_equal(data["constrained"], [False, True, True])
    np.testing.assert_array_equal(data["conformation_y"], [10, 20, 30])
    assert [r["id"] for r in data["records"]] == ["repeated", "pdb:A", "repeated"]


def test_modified_cache_is_rejected_before_coordinate_reuse(tmp_path):
    old = make_cache(tmp_path)
    with (tmp_path / "topology_structure_axes_records.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        landscape.load_cache(tmp_path, old / "axes_n30_seed0.npz")


def test_axes_must_cover_each_row_exactly_once(tmp_path):
    old = make_cache(tmp_path)
    np.savez(old / "axes_n30_seed0.npz", row_index=np.array([0, 0, 2]), axes=np.ones((3, 2)))
    with pytest.raises(ValueError, match="row_index"):
        landscape.load_cache(tmp_path, old / "axes_n30_seed0.npz")


def test_linear_densities_are_normalized_within_source():
    y = np.array([-1., 0., 1., 1., -1.])
    source = np.array(["natural"] * 4 + ["bondflow"])
    bins = np.array([-2., 0., 2.])
    result = landscape.source_histograms(y, source, bins)
    assert result["natural"]["n"] == 4
    assert result["bondflow"]["n"] == 1
    for values in result.values():
        assert np.dot(values["density"], np.diff(bins)) == pytest.approx(1)
    np.testing.assert_allclose(result["natural"]["density"], [0.125, 0.375])
    np.testing.assert_allclose(result["bondflow"]["density"], [0.5, 0])


def test_duplicate_topology_vectors_have_identical_UMAP_coordinate():
    pytest.importorskip("umap")
    rng = np.random.default_rng(19)
    unique = rng.normal(size=(40, 6)).astype(np.float32)
    features = np.vstack([unique, unique[[0, 4, 0, 9]]])
    x, meta = landscape.fit_topology_axis(features, n_neighbors=8, seed=0, min_dist=0.1)
    assert x.shape == (44,)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x[40:], x[[0, 4, 0, 9]])
    assert meta["unique_fingerprints"] == 40


def test_linear_coordinates_are_absent_on_topology_axis():
    x = landscape.assemble_topology_x(np.array([False, True, False, True]), np.array([5., 7.]))
    assert np.isnan(x[[0, 2]]).all()
    np.testing.assert_array_equal(x[[1, 3]], [5., 7.])
