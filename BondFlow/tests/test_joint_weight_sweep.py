"""Scientific contracts for controlled joint topology/shape weighting."""
import numpy as np
import pytest


def test_weight_is_invariant_to_repeating_a_whole_feature_block():
    from BondFlow.experiment.analysis.peptide_landscape.joint_weight_sweep import weighted_features

    topology = np.array([[0, 0], [1, 3], [3, 1], [2, 4]], dtype=float)
    shape = np.array([[0], [4], [2], [1]], dtype=float)
    first, _ = weighted_features(topology, shape, .65)
    repeated, _ = weighted_features(np.tile(topology, (1, 3)), shape, .65)
    d1 = np.sum((first[:, None] - first[None, :]) ** 2, axis=-1)
    d2 = np.sum((repeated[:, None] - repeated[None, :]) ** 2, axis=-1)
    np.testing.assert_allclose(d1, d2, atol=1e-6)


def test_requested_weight_equals_the_pooled_squared_distance_contribution():
    from BondFlow.experiment.analysis.peptide_landscape.joint_weight_sweep import weighted_features

    topology = np.array([[0, 0, 1], [1, 0, 1], [4, 0, 1], [2, 0, 1]], dtype=float)
    shape = np.array([[0, 0], [1, 3], [3, 1], [2, 4]], dtype=float)
    features, metadata = weighted_features(topology, shape, .65)
    energy_topology = np.mean(np.sum(features[:, :3] ** 2, axis=1))
    energy_shape = np.mean(np.sum(features[:, 3:] ** 2, axis=1))
    assert energy_topology / (energy_topology + energy_shape) == pytest.approx(.65)
    assert metadata['topology_active_columns'] == 1
    assert metadata['shape_active_columns'] == 2


def test_higher_weight_favors_equal_topology_over_equal_shape():
    from BondFlow.experiment.analysis.peptide_landscape.joint_weight_sweep import weighted_features

    topology = np.array([[0], [0], [1], [1]], dtype=float)
    shape = np.array([[0], [1], [0], [1]], dtype=float)
    features, _ = weighted_features(topology, shape, .8)
    distance_same_topology = np.sum((features[0] - features[1]) ** 2)
    distance_same_shape = np.sum((features[0] - features[2]) ** 2)
    assert distance_same_topology < distance_same_shape
    only_topology, _ = weighted_features(topology, shape, 1)
    np.testing.assert_array_equal(only_topology[0], only_topology[1])


def test_joint_weight_rejects_nonfinite_misaligned_and_out_of_range_inputs():
    from BondFlow.experiment.analysis.peptide_landscape.joint_weight_sweep import weighted_features

    for topology, shape, weight in [
        (np.zeros((3, 2)), np.zeros((2, 2)), .65),
        (np.array([[0], [np.nan]]), np.zeros((2, 2)), .65),
        (np.zeros((3, 2)), np.zeros((3, 2)), 1.1),
    ]:
        with pytest.raises(ValueError):
            weighted_features(topology, shape, weight)


def test_shape_checkpoint_rejects_other_row_order_and_missing_geometry(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.joint_weight_sweep import load_shape_checkpoint

    path = tmp_path / 'features.npz'
    np.savez_compressed(path, signature='same', row_index=np.array([1, 0]), shape=np.ones((2, 133)))
    with pytest.raises(ValueError, match='row'):
        load_shape_checkpoint(path, 'same', 2)
    np.savez_compressed(path, signature='same', row_index=np.arange(2), shape=np.zeros((2, 133)))
    with pytest.raises(ValueError, match='geometry'):
        load_shape_checkpoint(path, 'same', 2)


def test_identical_joint_neighbors_have_zero_feature_disagreement():
    from BondFlow.experiment.analysis.peptide_landscape.joint_weight_sweep import neighborhood_diagnostics

    topology = np.array([[0], [0], [1], [1]], dtype=float)
    shape = topology.copy()
    coords = np.array([[0, 0], [.1, 0], [10, 0], [10.1, 0]])
    result = neighborhood_diagnostics(coords, topology, shape, np.array([0, 0, 1, 1]), k=1)
    assert result['topology_disagreement'] == 0
    assert result['shape_disagreement'] == 0
    assert result['mean_beta1_difference'] == 0


def test_bondflow_source_palette_is_distinct_from_reference_palette():
    from BondFlow.experiment.analysis.peptide_landscape.joint_weight_sweep import (
        BONDFLOW_WARM, BONDFLOW_WARM_EDGE,
    )

    assert BONDFLOW_WARM != BONDFLOW_WARM_EDGE
    assert BONDFLOW_WARM.startswith('#') and BONDFLOW_WARM_EDGE.startswith('#')
