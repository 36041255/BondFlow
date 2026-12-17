import numpy as np
import pytest
from pathlib import Path


def test_bondflow30_selection_uses_requested_replacement_ids():
    script = Path(__file__).parents[1] / "experiment/analysis/peptide_landscape/build_bondflow30_pca.py"
    text = script.read_text()

    assert "monomer_20261207__final_refined_structure_541" in text
    # The old PCA1 < -0.4 lactone remains only as an explicit exclusion.
    assert text.count("monomer_20261206__final_refined_structure_290") == 1
    assert "monomer_20261206__final_refined_structure_147" in text


def test_pca_weighted_features_balance_topology_and_shape_at_half_weight():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        weighted_pca_features,
    )

    topology = np.asarray([[0, 0], [1, 2], [2, 1], [3, 4]], dtype=float)
    shape = np.asarray([[0, 1], [1, 3], [3, 1], [2, 4]], dtype=float)
    features, metadata = weighted_pca_features(topology, shape, weight=0.5)

    assert features.shape == (4, 4)
    assert metadata["topology_energy_fraction"] == pytest.approx(0.5, abs=1e-6)
    assert metadata["shape_energy_fraction"] == pytest.approx(0.5, abs=1e-6)


def test_select_model_representatives_returns_exact_deterministic_quota():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_model_representatives,
    )

    rng = np.random.default_rng(7)
    coords = rng.normal(size=(90, 2))
    records = [
        {"source": source, "id": f"{source}:{i}"}
        for source in ("bondflow", "rfpeptide", "boltzgen")
        for i in range(30)
    ]
    first = select_model_representatives(records, coords, n_per_source=25)
    second = select_model_representatives(records, coords, n_per_source=25)

    assert first == second
    assert all(len(indices) == 25 for indices in first.values())
    assert all(len(set(indices)) == 25 for indices in first.values())
    assert set(first) == {"bondflow", "rfpeptide", "boltzgen"}


def test_select_model_representatives_accepts_source_specific_quotas():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_model_representatives,
    )

    rng = np.random.default_rng(12)
    coords = rng.normal(size=(90, 2))
    records = [
        {"source": source, "id": f"{source}:{i}"}
        for source in ("bondflow", "rfpeptide", "boltzgen")
        for i in range(30)
    ]
    quotas = {"bondflow": 10, "rfpeptide": 15, "boltzgen": 20}
    result = select_model_representatives(records, coords, n_per_source=quotas)

    assert {source: len(indices) for source, indices in result.items()} == quotas
    assert all(len(set(indices)) == quota for source, quota in quotas.items()
               for indices in [result[source]])


def test_uncovered_high_beta_selection_excludes_model_covered_and_low_beta_points():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_uncovered_high_beta_natural,
    )

    records = [
        {"source": "natural", "id": "high-covered", "beta1": 7},
        {"source": "natural", "id": "mid-covered", "beta1": 6},
        {"source": "natural", "id": "high-uncovered-a", "beta1": 5},
        {"source": "natural", "id": "high-uncovered-b", "beta1": 5},
        {"source": "natural", "id": "low-uncovered", "beta1": 4},
        {"source": "rfpeptide", "id": "rf"},
        {"source": "boltzgen", "id": "boltz"},
    ]
    coords = np.asarray([
        [0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [3.0, 3.0],
        [0.05, 0.0], [2.0, 0.05],
    ])

    selected = select_uncovered_high_beta_natural(
        records, coords, n=2, min_distance=0.3, min_beta=5,
    )

    assert {records[index]["id"] for index in selected} == {
        "high-uncovered-a", "high-uncovered-b",
    }


def test_select_targeted_representatives_covers_target_centers():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_targeted_representatives,
    )

    records = ([{"source": "rfpeptide", "id": f"rf:{i}"} for i in range(4)] +
               [{"source": "bondflow", "id": f"bf:{i}", "clash_free": True}
                for i in range(6)])
    coords = np.asarray([
        [0.0, 0.0], [0.0, 10.0], [10.0, 0.0], [10.0, 10.0],
        [0.1, 0.1], [0.1, 9.9], [9.9, 0.1], [9.9, 9.9],
        [5.0, 5.0], [2.0, 8.0],
    ])
    selected = select_targeted_representatives(
        records, coords, target_indices=range(4), source="bondflow", n=4,
        require_clash_free=True, random_state=0,
    )

    assert len(selected) == 4
    assert {records[i]["id"] for i in selected} == {"bf:0", "bf:1", "bf:2", "bf:3"}


def test_select_targeted_representatives_can_include_map_valid_clashing_rows():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_targeted_representatives,
    )

    records = [
        {"source": "rfpeptide", "id": "rf:0"},
        {"source": "bondflow", "id": "bf:0", "clash_free": False},
        {"source": "bondflow", "id": "bf:1", "clash_free": True},
    ]
    coords = np.asarray([[0.0, 0.0], [0.01, 0.01], [10.0, 10.0]])
    selected = select_targeted_representatives(
        records, coords, target_indices=[0], source="bondflow", n=1,
        require_clash_free=False,
    )
    assert [records[i]["id"] for i in selected] == ["bf:0"]


def test_select_bondflow_coverage_seeds_required_types_and_fills_maximin():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_bondflow_coverage,
    )

    records = []
    coords = []
    for index, bond_type in enumerate(("disulfide", "head_tail", "isopeptide", "lactone")):
        records.append({"source": "bondflow", "id": f"bf:{bond_type}", "valid": True,
                        "bonds": [{"type": bond_type}]})
        coords.append([float(index), float(index % 2)])
    for index in range(8):
        records.append({"source": "bondflow", "id": f"bf:fill:{index}", "valid": True,
                        "bonds": [{"type": "disulfide"}]})
        coords.append([10.0 + index, float(index)])
    selected = select_bondflow_coverage(records, np.asarray(coords), n=8)
    assert len(selected) == 8
    assert len(set(selected)) == 8
    for bond_type in ("disulfide", "head_tail", "isopeptide", "lactone"):
        assert any(any(bond["type"] == bond_type for bond in records[index]["bonds"])
                   for index in selected)


def test_select_bondflow_coverage_requires_explicit_invalid_fallback():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_bondflow_coverage,
    )

    records = [{"source": "bondflow", "valid": True, "bonds": [{"type": "disulfide"}]},
               {"source": "bondflow", "valid": True, "bonds": [{"type": "head_tail"}]},
               {"source": "bondflow", "valid": True, "bonds": [{"type": "isopeptide"}]},
               {"source": "bondflow", "valid": False, "bonds": [{"type": "lactone"}]}]
    coords = np.arange(8, dtype=float).reshape(4, 2)
    with pytest.raises(ValueError, match="No candidate for required BondFlow topology: lactone"):
        select_bondflow_coverage(records, coords, n=4)
    selected = select_bondflow_coverage(records, coords, n=4, allow_invalid_required=True)
    assert records[3]["valid"] is False
    assert 3 in selected


def test_inset_selection_is_bounded_and_covers_regions():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_inset_representatives,
    )

    coords = np.asarray([[x, (x * 3) % 7] for x in range(75)], dtype=float)
    records = [
        {"source": source, "id": f"{source}:{i}"}
        for source in ("bondflow", "rfpeptide", "boltzgen")
        for i in range(25)
    ]
    indices = list(range(75))
    selected = select_inset_representatives(records, coords, indices, n=8)

    assert 6 <= len(selected) <= 8
    assert len(selected) == len(set(selected))
    assert all(0 <= index < len(records) for index in selected)
    assert len({records[index]["source"] for index in selected}) >= 2


def test_pdb_beta_palette_is_light_and_low_saturation():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        pdb_beta_palette,
    )

    colors = pdb_beta_palette(8)
    assert len(colors) == 8
    assert all(color.startswith("#") for color in colors)
    from matplotlib.colors import rgb_to_hsv, to_rgb

    hsv = rgb_to_hsv(np.asarray([to_rgb(color) for color in colors]))
    assert float(hsv[:, 2].mean()) > 0.45
    assert float(hsv[:, 1].mean()) < 0.55
    assert len(set(colors)) == len(colors)
    assert float(hsv[:, 2].mean()) < 0.9
    assert float(np.ptp(hsv[:, 0])) > 0.2


def test_chemistry_filter_excludes_unknown_or_failed_external_records():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_chemically_valid_map_records,
    )

    records = [
        {"id": "ok", "map_eligible": True, "chemically_valid": True},
        {"id": "unknown", "map_eligible": True, "chemically_valid": False},
        {"id": "missing", "map_eligible": False, "chemically_valid": True},
    ]
    assert [record["id"] for record in select_chemically_valid_map_records(records)] == ["ok"]


def test_bondflow_callouts_split_three_per_side_and_sort_by_vertical_position():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        select_bondflow_callouts,
    )

    records = [{"source": "bondflow", "id": f"bf:{i}", "clash_free": i != 0} for i in range(7)]
    records += [{"source": "rfpeptide", "id": f"rf:{i}"} for i in range(25)]
    coords = np.zeros((len(records), 2), dtype=float)
    coords[:7] = [[-4, 1], [-3, 3], [-2, 2], [2, -1], [3, -3], [4, -2], [0, 4]]
    sides = select_bondflow_callouts(records, coords, range(7), n=6)
    left, right = sides["left"], sides["right"]

    assert len(left) == len(right) == 3
    assert all(records[index]["source"] == "bondflow" for index in left + right)
    assert [coords[index, 1] for index in left] == sorted(
        [coords[index, 1] for index in left], reverse=True
    )
    assert [coords[index, 1] for index in right] == sorted(
        [coords[index, 1] for index in right], reverse=True
    )
    assert all(records[index]["clash_free"] for index in left + right)
    candidate_indices = [index for index in range(7) if records[index]["clash_free"]]
    candidate_points = coords[candidate_indices]
    span = np.ptp(candidate_points, axis=0)
    span[span == 0] = 1.0
    normalized = (candidate_points - candidate_points.min(axis=0)) / span
    upper_right = candidate_indices[int(np.argmax(normalized.sum(axis=1)))]
    assert upper_right in left + right


def test_clash_metrics_ignore_declared_bonds_and_report_threshold():
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        clash_free_from_metrics,
    )

    assert clash_free_from_metrics({"clash_count": 0, "clash_threshold": 0.75})
    assert not clash_free_from_metrics({"clash_count": 1, "clash_threshold": 0.75})


def test_pymol_script_renders_cartoon_and_declared_crosslinks(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        build_pymol_script,
    )

    record = {
        "id": "bf:test", "source": "bondflow", "structure_path": str(tmp_path / "x.pdb"),
        "chain_id": "A", "length": 4,
        "bonds": [{"res1": 1, "atom1": "SG", "res2": 4, "atom2": "SG", "type": "disulfide"}],
    }
    (tmp_path / "x.pdb").write_text("")
    script = build_pymol_script([record], [0], [tmp_path / "x.png"])

    assert "show cartoon, peptide" in script
    assert "cartoon_smooth_loops" in script
    assert "ray_opaque_background, 0" in script
    assert "bond (peptide and chain A and resi 1 and name SG)" in script
    assert "set_color bf_disulfide" in script
    assert "color bf_disulfide" in script
    assert "not name N+CA+C+O" in script
    assert ".pse" in script
    assert "x.png" in script


def test_pymol_script_uses_distinct_crosslink_colors_and_terminal_backbone(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        build_pymol_script,
    )

    record = {
        "id": "bf:test", "source": "bondflow", "structure_path": str(tmp_path / "x.pdb"),
        "chain_id": "A", "length": 4,
        "bonds": [
            {"res1": 1, "atom1": "SG", "res2": 3, "atom2": "SG", "type": "disulfide"},
            {"res1": 1, "atom1": "N", "res2": 4, "atom2": "C", "type": "head_tail"},
            {"res1": 2, "atom1": "NZ", "res2": 4, "atom2": "CD", "type": "isopeptide"},
            {"res1": 2, "atom1": "OG", "res2": 4, "atom2": "C", "type": "lactone"},
        ],
    }
    (tmp_path / "x.pdb").write_text("")
    script = build_pymol_script([record], [0], [tmp_path / "x.png"])
    for bond_type in ("disulfide", "head_tail", "isopeptide", "lactone"):
        assert f"set_color bf_{bond_type}" in script
        assert f"color bf_{bond_type}" in script
    assert "set cartoon_color, bf_cartoon, peptide" in script
    assert "show spheres, (peptide and chain A and resi 2 and name NZ) or (peptide and chain A and resi 4 and name CD)" in script


def test_map_only_plot_writes_unannotated_png_and_pdf(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        plot_map_only,
    )

    records = ([{"source": "natural", "beta1": 0}] +
               [{"source": source, "clash_free": True}
                for source in ("bondflow", "rfpeptide", "boltzgen")])
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    plot_map_only(records, coords,
                  {"bondflow": [1], "rfpeptide": [2], "boltzgen": [3]}, tmp_path)
    assert (tmp_path / "pca_map_only.png").is_file()
    assert (tmp_path / "pca_map_only.pdf").is_file()
    assert (tmp_path / "pca_map_only.svg").is_file()
    no_bondflow = tmp_path / "without_bondflow"
    plot_map_only(records, coords,
                  {"bondflow": [1], "rfpeptide": [2], "boltzgen": [3]}, no_bondflow,
                  plot_settings={"show_bondflow": False})
    svg = (no_bondflow / "pca_map_only.svg").read_text()
    assert "BondFlow" not in svg


def test_landscape_can_show_uncovered_pdb_callouts_without_bondflow_markers(tmp_path):
    from PIL import Image
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        plot_landscape,
    )

    records = [
        {"source": "natural", "id": "1ABC:A", "beta1": 6, "bonds": [],
         "topology_type": "disulfide"},
        {"source": "bondflow", "id": "bf:0", "bonds": [], "topology_type": "disulfide"},
        {"source": "rfpeptide", "id": "rf:0", "bonds": []},
        {"source": "boltzgen", "id": "bg:0", "bonds": []},
    ]
    coords = np.asarray([[0.0, 1.0], [0.2, 0.1], [-0.2, 0.1], [0.1, 0.2]])
    image_path = tmp_path / "pdb.png"
    Image.new("RGBA", (30, 30), "white").save(image_path)

    plot_landscape(
        records, coords,
        {"bondflow": [1], "rfpeptide": [2], "boltzgen": [3]},
        {"left": [0], "right": []}, {0: image_path}, tmp_path,
        plot_settings={
            "show_bondflow": False, "figure_stem": "pdb_high_beta_figure",
            "callout_colors": {0: "#2878A0"},
            "callout_label_overrides": {0: "PDB 1ABC:A · ICK"},
        },
    )

    svg = (tmp_path / "pdb_high_beta_figure.svg").read_text()
    assert "PDB 1ABC:A" in svg
    assert "ICK" in svg
    assert "#2878a0" in svg.lower()
    assert "BondFlow" not in svg


def test_landscape_rejects_callouts_that_exceed_inset_capacity(tmp_path):
    from PIL import Image
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        plot_landscape,
    )

    records = [{"source": "natural", "id": f"PDB:{i}", "beta1": 3}
               for i in range(6)]
    coords = np.asarray([[i, i / 2] for i in range(6)], dtype=float)
    image_path = tmp_path / "pdb.png"
    Image.new("RGBA", (30, 30), "white").save(image_path)
    with pytest.raises(ValueError, match="at most 3 callouts per side"):
        plot_landscape(
            records, coords, {"bondflow": [], "rfpeptide": [], "boltzgen": []},
            {"left": [0, 1], "right": [2, 3, 4, 5]},
            {i: image_path for i in range(6)}, tmp_path,
        )


def test_pymol_script_accepts_notebook_render_settings(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        build_pymol_script,
    )

    record = {
        "id": "bf:test", "source": "bondflow", "structure_path": str(tmp_path / "x.pdb"),
        "chain_id": "A", "length": 4, "bonds": [],
    }
    (tmp_path / "x.pdb").write_text("")
    script = build_pymol_script(
        [record], [0], [tmp_path / "x.png"],
        render_settings={
            "color": "#336699", "stick_radius": 0.2, "zoom_buffer": 5,
            "width": 640, "height": 480, "dpi": 120,
            "rotations": {"bf:test": (10, 20, 30)},
        },
    )

    assert "set_color bf_cartoon, [0.200000, 0.400000, 0.600000]" in script
    assert "zoom peptide_chain, 5.0" in script
    assert "turn x, 10.0" in script
    assert "png " in script and ", 640, 480, 120, 1" in script


def test_pymol_script_restricts_cartoon_to_selected_chain(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        build_pymol_script,
    )

    record = {
        "id": "pdb:1ABC:A", "source": "natural", "structure_path": str(tmp_path / "x.cif"),
        "chain_id": "A", "length": 4, "bonds": [],
    }
    (tmp_path / "x.cif").write_text("")
    script = build_pymol_script([record], [0], [tmp_path / "x.png"])

    assert "select peptide_chain, peptide and chain A" in script
    assert "show cartoon, peptide_chain" in script
    assert "orient peptide_chain" in script
    assert "zoom peptide_chain" in script


def test_pymol_script_maps_mmcif_label_residues_to_author_numbers(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.pca_model_landscape import (
        build_pymol_script,
    )

    structure_path = tmp_path / "x.cif"
    structure_path.write_text(
        "data_test\n"
        "loop_\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.label_atom_id\n"
        "A B 3 8 SG\n"
        "A B 5 10 SG\n"
    )
    record = {
        "id": "pdb:1ABC:A", "source": "natural", "structure_path": str(structure_path),
        "chain_id": "A", "auth_chain_id": "B", "length": 5,
        "bonds": [{"res1": 3, "atom1": "SG", "res2": 5, "atom2": "SG", "type": "disulfide"}],
    }

    script = build_pymol_script([record], [0], [tmp_path / "x.png"])

    assert "select peptide_chain, peptide and chain B" in script
    assert "chain B and resi 8 and name SG" in script
    assert "chain B and resi 10 and name SG" in script

