import json

import numpy as np


def _write_cif(path, with_conn=True, sequence="ACGC"):
    conn = """
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
1 disulf A 1 SG A 4 SG
""" if with_conn else ""
    path.write_text(f"""data_demo
_entry.id demo
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_seq_one_letter_code_can
_entity_poly.pdbx_strand_id
1 polypeptide(L) {sequence} A
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
{conn}
""")


def test_mmCIF_index_extracts_chain_and_struct_conn_topology(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.landscape import parse_cif_file

    path = tmp_path / "demo.cif"
    _write_cif(path)
    rows, errors = parse_cif_file(path, min_length=4, max_length=10)

    assert errors == []
    assert len(rows) == 1
    assert rows[0]["sequence"] == "ACGC"
    assert rows[0]["topology_status"] == "known"
    assert rows[0]["bonds"] == [{
        "res1": 1, "atom1": "SG", "res2": 4, "atom2": "SG", "type": "disulfide"
    }]


def test_missing_struct_conn_is_unknown_rather_than_linear(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.landscape import parse_cif_file

    path = tmp_path / "no_links.cif"
    _write_cif(path, with_conn=False)
    rows, errors = parse_cif_file(path, min_length=4, max_length=10)

    assert errors == []
    assert rows[0]["topology_status"] == "unknown"
    assert rows[0]["topology_type"] == "unknown"


def test_mmCIF_default_natural_filter_requires_canonical_sequence_and_max_length_60(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.landscape import parse_cif_file

    noncanonical = tmp_path / "noncanonical.cif"
    too_long = tmp_path / "too_long.cif"
    _write_cif(noncanonical, sequence="ACGX")
    _write_cif(too_long, sequence="A" * 61)

    assert parse_cif_file(noncanonical)[0] == []
    assert parse_cif_file(too_long)[0] == []


def test_cif_geometry_uses_label_subchain_and_label_sequence_positions():
    import gemmi
    from BondFlow.experiment.analysis.peptide_landscape.landscape import _chain_geometry

    structure = gemmi.Structure()
    model = gemmi.Model("1")
    for auth_chain, label_chain, offset, residue_name in (("A", "B", 0, "ALA"), ("B", "A", 100, "GLY")):
        chain = gemmi.Chain(auth_chain)
        for index in (4, 3, 2, 1):
            residue = gemmi.Residue()
            residue.name = residue_name
            residue.seqid = gemmi.SeqId(100 + index, " ")
            residue.label_seq = index
            residue.subchain = label_chain
            atom = gemmi.Atom()
            atom.name = "CA"
            atom.pos = gemmi.Position(offset + index, 0, 0)
            residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    block = gemmi.cif.Block("demo")

    coords, atoms, names = _chain_geometry(structure, "B", 4, block)

    assert np.array_equal(coords[:, 0], np.arange(1, 5))
    assert names == ["ALA"] * 4
    assert np.array_equal(atoms[(2, "CA")], [2, 0, 0])


def test_strict_validity_requires_every_declared_bond():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import strict_bond_validity

    record = {
        "bonds": [
            {"res1": 1, "atom1": "N", "res2": 4, "atom2": "C", "type": "head_tail"},
            {"res1": 1, "atom1": "SG", "res2": 4, "atom2": "SG", "type": "disulfide"},
        ],
        "bond_distances": [1.32, 3.1],
    }
    result = strict_bond_validity(record)
    assert result["valid"] is False
    assert result["n_checked"] == 2
    assert result["n_valid"] == 1


def test_exact_topology_and_conformation_duplicates_collapse_but_distinct_folds_remain():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import deduplicate_records

    base = {
        "sequence": "ACGC", "length": 4, "topology_type": "disulfide",
        "bonds": [{"res1": 1, "atom1": "SG", "res2": 4, "atom2": "SG", "type": "disulfide"}],
    }
    a = {**base, "id": "a", "_ca_coords": np.asarray([[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 1]], float)}
    duplicate = {**base, "id": "b", "_ca_coords": np.asarray([[4, 3, 1], [5, 3, 1], [6, 4, 1], [7, 4, 2]], float)}
    distinct = {**base, "id": "c", "_ca_coords": np.asarray([[0, 0, 0], [1, 0, 0], [1, 2, 0], [3, 2, 1]], float)}

    assert [r["id"] for r in deduplicate_records([a, duplicate, distinct])] == ["a", "c"]


def test_topology_signature_is_length_normalized():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import topology_signature

    short = {"length": 10, "bonds": [{"res1": 1, "atom1": "SG", "res2": 10, "atom2": "SG", "type": "disulfide"}]}
    long = {"length": 20, "bonds": [{"res1": 1, "atom1": "SG", "res2": 20, "atom2": "SG", "type": "disulfide"}]}
    assert topology_signature(short) == topology_signature(long)


def test_natural_sequence_filter_requires_length_4_to_60_and_only_canonical_amino_acids():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import is_natural_sequence_candidate

    assert is_natural_sequence_candidate("ACDE", min_length=4, max_length=60)
    assert is_natural_sequence_candidate("A" * 60, min_length=4, max_length=60)
    assert not is_natural_sequence_candidate("A" * 61, min_length=4, max_length=60)
    assert not is_natural_sequence_candidate("ACDX", min_length=4, max_length=60)


def test_topology_and_structure_axes_are_reduced_independently_on_shared_samples():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import build_separate_axes

    topology = np.asarray([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=float)
    structure = np.asarray([[0, 0], [0, 1], [0, 2], [0, 3]], dtype=float)

    axes, variance = build_separate_axes(topology, structure)
    changed_structure_axes, _ = build_separate_axes(topology, structure[::-1])

    assert axes.shape == (4, 2)
    assert np.isfinite(axes).all()
    assert variance["topology_pc1"] > 0
    assert variance["structure_pc1"] > 0
    assert np.allclose(axes[:, 0], changed_structure_axes[:, 0])
    assert not np.allclose(axes[:, 1], changed_structure_axes[:, 1])


def test_conformation_axis_fingerprint_drops_length_and_absolute_rg_terms():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import conformation_features_from_shape

    shape = np.zeros((2, 133), dtype=float)
    shape[:, :64] = np.arange(64)
    shape[:, 64:128] = np.asarray([np.arange(64), np.arange(64)[::-1]])
    shape[0, -5:] = [10, 5, 0.8, 0.15, 0.05]
    shape[1, -5:] = [40, 25, 0.8, 0.15, 0.05]

    conformation = conformation_features_from_shape(shape)

    assert conformation.shape == (2, 67)
    assert np.array_equal(conformation[0], conformation[1])


def test_separate_umap_axes_fit_topology_and_structure_on_same_pooled_records(monkeypatch):
    import sys
    import types
    from BondFlow.experiment.analysis.peptide_landscape.landscape import build_separate_umap_axes

    calls = []

    class FakeUMAP:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit_transform(self, features):
            calls.append((self.kwargs, np.asarray(features).copy()))
            return np.arange(features.shape[0], dtype=float).reshape(-1, 1)

    monkeypatch.setitem(sys.modules, "umap", types.SimpleNamespace(UMAP=FakeUMAP))
    topology = np.asarray([[0, 1], [1, 0], [2, 2], [3, 1]], dtype=float)
    structure = np.asarray([[1, 0], [0, 1], [2, 1], [1, 3]], dtype=float)

    axes = build_separate_umap_axes(topology, structure, n_neighbors=2, random_state=7)

    assert axes.shape == (4, 2)
    assert np.allclose(axes[:, 0], np.arange(4))
    assert np.allclose(axes[:, 1], np.arange(4))
    assert len(calls) == 2
    assert all(call[0]["n_components"] == 1 for call in calls)
    assert calls[0][1].shape == topology.shape
    assert calls[1][1].shape == structure.shape
    assert all(call[0]["n_neighbors"] == 2 and call[0]["random_state"] == 7 for call in calls)


def test_umap_cache_preserves_repeated_ids_and_rejects_misaligned_rows(tmp_path):
    import pytest
    from BondFlow.experiment.analysis.peptide_landscape.umap_axes import load_cached_features

    records = [{"id": "repeat", "source": "bondflow", "target_id": "t1"},
               {"id": "repeat", "source": "bondflow", "target_id": "t2"},
               {"id": "other", "source": "natural", "geometry_extraction_version": 2}]
    record_path = tmp_path / "topology_structure_axes_records.jsonl"
    record_path.write_text("".join(json.dumps(r) + "\n" for r in records))
    topology = np.asarray([[0, 0], [0, 0], [1, 1]], dtype=np.float32)
    conformation = np.asarray([[0, 1], [1, 0], [1, 1]], dtype=np.float32)
    np.savez(tmp_path / "topology_structure_axes_features.npz",
             ids=np.asarray([r["id"] for r in records]),
             topology_features=topology, conformation_features=conformation)

    loaded, top, conf = load_cached_features(tmp_path)
    assert loaded == records
    assert np.array_equal(top, topology)
    assert np.array_equal(conf, conformation)

    records[2].pop("geometry_extraction_version")
    record_path.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match="rebuild"):
        load_cached_features(tmp_path)

    record_path.write_text("".join(json.dumps(r) + "\n" for r in records[::-1]))
    with pytest.raises(ValueError, match="row order"):
        load_cached_features(tmp_path)


def test_real_umap_keeps_identical_fingerprints_at_identical_coordinates():
    import pytest
    pytest.importorskip("umap")
    from BondFlow.experiment.analysis.peptide_landscape.landscape import build_separate_umap_axes

    rng = np.random.default_rng(14)
    topology = rng.normal(size=(18, 4))
    conformation = rng.normal(size=(18, 6))
    topology[4] = topology[1]
    conformation[7] = conformation[2]

    axes = build_separate_umap_axes(topology, conformation, n_neighbors=5)

    assert axes.shape == (18, 2)
    assert np.isfinite(axes).all()
    assert axes[4, 0] == axes[1, 0]
    assert axes[7, 1] == axes[2, 1]
    assert np.ptp(axes[:, 0]) > 0
    assert np.ptp(axes[:, 1]) > 0
    constant = build_separate_umap_axes(np.ones((4, 2)), np.zeros((4, 3)))
    assert np.array_equal(constant, np.zeros((4, 2)))


def test_head_to_tail_topology_signature_is_invariant_to_circular_sequence_rotation():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import topology_signature

    original = {
        "length": 8,
        "bonds": [
            {"res1": 1, "atom1": "N", "res2": 8, "atom2": "C", "type": "head_tail"},
            {"res1": 2, "atom1": "SG", "res2": 6, "atom2": "SG", "type": "disulfide"},
        ],
    }
    rotated = {
        "length": 8,
        "bonds": [
            {"res1": 3, "atom1": "C", "res2": 4, "atom2": "N", "type": "head_tail"},
            {"res1": 1, "atom1": "SG", "res2": 5, "atom2": "SG", "type": "disulfide"},
        ],
    }

    assert topology_signature(original) == topology_signature(rotated)


def test_generated_unknown_topology_is_not_marked_valid():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import generated_record_is_valid

    assert not generated_record_is_valid({"topology_status": "unknown", "bonds": [], "bond_distances": []})


def test_generated_topology_rejects_atom_reused_by_multiple_bonds():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import generated_record_is_valid

    record = {
        "topology_status": "known", "backbone_valid": True,
        "sequence": "TCCSWRGLLGCYCP",
        "bonds": [
            {"res1": 2, "atom1": "SG", "res2": 11, "atom2": "SG", "type": "disulfide"},
            {"res1": 2, "atom1": "SG", "res2": 13, "atom2": "SG", "type": "disulfide"},
        ],
        "bond_distances": [2.03, 2.04],
    }

    assert not generated_record_is_valid(record)


def test_generated_topology_rejects_residue_atom_mismatch_for_bond_type():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import generated_record_is_valid

    record = {
        "topology_status": "known", "backbone_valid": True, "sequence": "ACGC",
        "bonds": [{"res1": 1, "atom1": "N", "res2": 4, "atom2": "C", "type": "disulfide"}],
        "bond_distances": [2.0],
    }

    assert not generated_record_is_valid(record)


def test_topology_chemistry_accepts_supported_bond_endpoints():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import topology_chemistry_validity

    records = [
        {"sequence": "ACGC", "bonds": [
            {"res1": 2, "atom1": "SG", "res2": 4, "atom2": "SG", "type": "disulfide"}]},
        {"sequence": "ACGC", "bonds": [
            {"res1": 1, "atom1": "N", "res2": 4, "atom2": "C", "type": "head_tail"}]},
        {"sequence": "KAD", "bonds": [
            {"res1": 1, "atom1": "NZ", "res2": 3, "atom2": "CG", "type": "isopeptide"}]},
        {"sequence": "SAAA", "bonds": [
            {"res1": 1, "atom1": "OG", "res2": 4, "atom2": "C", "type": "lactone"}]},
    ]

    assert all(topology_chemistry_validity(record)["valid"] for record in records)


def test_sidechain_carboxyl_serine_ester_is_classified_as_lactone():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import (
        _classify_bond, topology_chemistry_validity,
    )
    from BondFlow.experiment.model_eval.benchmark_structures import classify_bond

    assert _classify_bond("CG", "OG", 3, 5, 5) == "lactone"
    assert classify_bond(3, "CG", 5, "OG", 5) == "lactone"
    record = {
        "sequence": "SADSS",
        "bonds": [{"res1": 3, "atom1": "CG", "res2": 5, "atom2": "OG",
                   "type": "lactone"}],
    }
    assert topology_chemistry_validity(record)["valid"]


def test_joint_embedding_uses_topology_and_shape_features():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import build_joint_embedding

    records = []
    for i, topology in enumerate(("linear", "disulfide", "head_tail", "disulfide")):
        records.append({
            "id": f"r{i}",
            "source": "natural" if i < 2 else "bondflow",
            "sequence": "ACGC",
            "topology_type": topology,
            "bonds": [] if topology == "linear" else [{
                "res1": 1, "atom1": "SG", "res2": 4, "atom2": "SG", "type": "disulfide"
            }],
            "_ca_coords": np.asarray([[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 1]], dtype=float),
        })
    coords = build_joint_embedding(records, n_neighbors=2, method="spectral", random_state=0)

    assert coords.shape == (4, 2)
    assert np.isfinite(coords).all()


def test_independent_cycle_rank_counts_linear_and_crosslinked_peptides():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import independent_cycle_rank

    assert independent_cycle_rank({"length": 8, "bonds": []}) == 0
    assert independent_cycle_rank({"length": 8, "bonds": [
        {"res1": 1, "res2": 8, "type": "head_tail"},
    ]}) == 1
    assert independent_cycle_rank({"length": 10, "bonds": [
        {"res1": 1, "res2": 5, "type": "disulfide"},
        {"res1": 3, "res2": 9, "type": "disulfide"},
    ]}) == 2


def test_parallel_scan_preserves_errors_and_records(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.landscape import scan_cif_root

    _write_cif(tmp_path / "ok.cif")
    (tmp_path / "bad.cif").write_text("not a valid mmCIF")
    rows, errors = scan_cif_root(tmp_path, workers=2, min_length=4, max_length=10)

    assert len(rows) == 1
    assert errors and errors[0]["path"].endswith("bad.cif")


def test_manifest_import_uses_parallel_geometry_and_validates_backbone(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.landscape import import_bondflow_manifest

    pdb = tmp_path / "linear.pdb"
    lines = []
    for index, (residue, x) in enumerate(zip(("ALA", "CYS", "GLY", "CYS"), (0.0, 2.66, 5.32, 7.98)), 1):
        for atom, dx, dy in (("N", 0.0, 0.0), ("CA", 0.5, 1.0), ("C", 1.33, 0.0)):
            lines.append(f"ATOM   {len(lines)+1:4d} {atom:>4s} {residue:>3s} A{index:4d}    "
                         f"{x+dx:8.3f}{dy:8.3f}{0.0:8.3f}{1.00:6.2f}{50.0:6.2f}          C \n")
    pdb.write_text("".join(lines) + "TER\nEND\n")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "model_id": "bondflow", "design_id": "linear_0", "target_id": "t1",
        "structure_path": str(pdb), "peptide_chain": "A", "sequence": "ACGC",
        "bonds": [], "topology_status": "known", "topology_type": "linear", "status": "ok",
    }) + "\n")

    records = import_bondflow_manifest(manifest, workers=2)

    assert len(records) == 1
    assert records[0]["backbone_valid"] is True
    assert records[0]["valid"] is True


def test_reference_overlap_separates_new_topologies_from_new_regions():
    from BondFlow.experiment.analysis.peptide_landscape.landscape import annotate_reference_overlap

    disulfide = [{"res1": 1, "atom1": "SG", "res2": 4, "atom2": "SG", "type": "disulfide"}]
    records = [
        {"source": "natural", "length": 4, "topology_type": "disulfide", "bonds": disulfide, "region": 1},
        {"source": "bondflow", "length": 4, "topology_type": "disulfide", "bonds": disulfide, "region": 1},
        {"source": "bondflow", "length": 4, "topology_type": "disulfide", "bonds": disulfide, "region": 2},
        {"source": "bondflow", "length": 4, "topology_type": "head_tail", "bonds": [
            {"res1": 1, "atom1": "N", "res2": 4, "atom2": "C", "type": "head_tail"}
        ], "region": 1},
    ]

    counts = annotate_reference_overlap(records)

    assert counts["bondflow_topologies_only"] == 1
    assert counts["bondflow_topology_region_pairs_only"] == 2
    assert counts["bondflow_pairs_new_topology"] == 1
    assert counts["bondflow_pairs_known_topology_new_region"] == 1
    assert records[2]["topology_region_novel_vs_natural"] is True


def test_representative_export_includes_bondflow_for_populated_regions(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.landscape import write_visualization

    natural_path = tmp_path / "natural.pdb"
    bondflow_path = tmp_path / "bondflow.pdb"
    for path in (natural_path, bondflow_path):
        lines = []
        for index, residue in enumerate(("ALA", "CYS", "GLY", "CYS"), 1):
            x = 2.5 * (index - 1)
            lines.append(f"ATOM   {index:4d} {'CA':>4s} {residue:>3s} A{index:4d}    "
                         f"{x:8.3f}{float(index % 2):8.3f}{0.0:8.3f}"
                         f"{1.00:6.2f}{20.0:6.2f}          C \n")
        path.write_text("".join(lines) + "TER\nEND\n")
    records = [
        {"id": "n1", "source": "natural", "sequence": "ACGC", "topology_type": "disulfide",
         "bonds": [], "valid": True, "structure_path": str(natural_path)},
        {"id": "b1", "source": "bondflow", "sequence": "ACGC", "topology_type": "disulfide",
         "bonds": [], "valid": True, "structure_path": str(bondflow_path)},
        {"id": "n2", "source": "natural", "sequence": "ACGC", "topology_type": "head_tail",
         "bonds": [], "valid": True, "structure_path": str(natural_path)},
        {"id": "b2", "source": "bondflow", "sequence": "ACGC", "topology_type": "head_tail",
         "bonds": [], "valid": True, "structure_path": str(bondflow_path)},
    ]
    coords = np.asarray([[0, 0], [0.1, 0], [5, 5], [5.1, 5]], dtype=float)

    write_visualization(records, coords, tmp_path, n_regions=2, random_state=0)

    import csv
    with (tmp_path / "representatives.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {row["source"] for row in rows} == {"natural", "bondflow"}
    assert len(rows) == 4
    pml = (tmp_path / "representatives.pml").read_text()
    assert "load " in pml and "region_01_natural" in pml and "region_01_bondflow" in pml
    assert "color lightblue, region_01_natural" in pml
    assert "color salmon, region_01_bondflow" in pml
    montage = tmp_path / "representative_structures.png"
    assert montage.is_file() and montage.stat().st_size > 1000


def test_refresh_visualization_reuses_existing_embedding_and_writes_overlap_summary(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.landscape import refresh_visualization

    records = [
        {"id": "natural-1", "source": "natural", "sequence": "ACGC", "length": 4,
         "topology_status": "known", "topology_type": "disulfide",
         "bonds": [{"res1": 2, "atom1": "SG", "res2": 4,
         "atom2": "SG", "type": "disulfide"}], "backbone_valid": True,
         "bond_distances": [2.0],
         "valid": True, "included_in_embedding": True},
        {"id": "bondflow-1", "source": "bondflow", "sequence": "ACGC", "length": 4,
         "topology_status": "known", "topology_type": "head_tail",
         "bonds": [{"res1": 1, "atom1": "N", "res2": 4,
         "atom2": "C", "type": "head_tail"}], "backbone_valid": True,
         "bond_distances": [1.3],
         "valid": True, "included_in_embedding": True},
    ]
    (tmp_path / "records_with_embedding.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    np.save(tmp_path / "embedding.npy", np.asarray([[0.0, 0.0], [5.0, 5.0]]))
    (tmp_path / "summary.json").write_text(json.dumps({"n_valid_records": 2}))

    summary = refresh_visualization(tmp_path, n_regions=2, random_state=0)

    assert summary["n_regions"] == 2
    assert summary["unique_topologies"] == 2
    assert summary["unique_topology_region_pairs"] == 2
    assert summary["bondflow_topologies_only"] == 1
    assert summary["bondflow_topology_region_pairs_only"] == 1
    assert (tmp_path / "landscape_novelty.png").is_file()
    refreshed = [json.loads(line) for line in (tmp_path / "records_with_embedding.jsonl").read_text().splitlines()]
    assert all("topology_region_novel_vs_natural" in r for r in refreshed if r["source"] == "bondflow")
