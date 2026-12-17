"""Build the pooled PCA cache with a spatially broad 30-structure BondFlow cohort."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from .landscape import _topology_vector, independent_cycle_rank, write_jsonl
from .pca_model_landscape import (
    annotate_structure_clashes,
    import_new_bondflow_roots,
    select_bondflow_coverage,
    weighted_pca_features,
)
from .split_linear import sha256


def _load_base_cache(cache_root):
    cache_root = Path(cache_root).resolve()
    records = [json.loads(line) for line in
               (cache_root / "pca_records.jsonl").read_text().splitlines() if line.strip()]
    with np.load(cache_root / "pca_features.npz") as cached:
        topology = cached["topology"].astype(float)
        shape = cached["shape"].astype(float)
    if len(records) != len(topology) or len(records) != len(shape):
        raise ValueError("Cached records and feature rows are not aligned")
    keep = [index for index, record in enumerate(records)
            if record.get("source") != "bondflow"]
    return ([records[index] for index in keep], topology[keep], shape[keep],
            {"cache_root": str(cache_root), "n_old_bondflow_excluded": len(records) - len(keep)})


def build_cache(cache_root, bondflow_roots, output_root, workers=32, weight=0.5,
                selection_count=30, allow_invalid_required=True):
    base_records, base_topology, base_shape, base_meta = _load_base_cache(cache_root)
    library_ids = [Path(root).resolve().parent.name for root in bondflow_roots]
    imported = import_new_bondflow_roots(
        bondflow_roots, workers=workers, library_ids=library_ids,
    )
    candidates = [record for record in imported
                  if record.get("status", "ok") == "ok"
                  and isinstance(record.get("_shape_feature"), np.ndarray)
                  and np.asarray(record["_shape_feature"]).shape == (133,)
                  and np.isfinite(np.asarray(record["_shape_feature"], dtype=float)).all()]
    if len(candidates) < selection_count:
        raise ValueError(f"Only {len(candidates)} finite BondFlow candidates; need {selection_count}")
    candidate_topology = np.vstack([_topology_vector(record) for record in candidates])
    candidate_shape = np.vstack([np.asarray(record["_shape_feature"], dtype=float)
                                 for record in candidates])
    provisional_topology = np.vstack([base_topology, candidate_topology])
    provisional_shape = np.vstack([base_shape, candidate_shape])
    provisional_features, provisional_weight = weighted_pca_features(
        provisional_topology, provisional_shape, weight=weight,
    )
    provisional_coords = PCA(n_components=2, random_state=0).fit_transform(provisional_features)
    candidate_coords = provisional_coords[len(base_records):]
    selected_local = select_bondflow_coverage(
        candidates, candidate_coords, n=selection_count,
        required_types=("disulfide", "head_tail", "isopeptide", "lactone"),
        allow_invalid_required=allow_invalid_required,
        preferred_ids=(
            "bondflow:monomer_20261203__final_refined_structure_11",
            "bondflow:monomer_20261203__final_refined_structure_47",
            "bondflow:monomer_20261203__final_refined_structure_155",
            "bondflow:monomer_20261203__final_refined_structure_181",
            "bondflow:monomer_20261203__final_refined_structure_274",
            "bondflow:monomer_20261203__final_refined_structure_316",
            "bondflow:monomer_20261203__final_refined_structure_368",
            "bondflow:monomer_20261206__final_refined_structure_147",
            "bondflow:monomer_20261206__final_refined_structure_460",
            "bondflow:monomer_20261206__final_refined_structure_472",
            "bondflow:monomer_20261206__final_refined_structure_463",
            # Use the validated Asp--Ser side-chain ester from the 20261207 library.
            "bondflow:monomer_20261207__final_refined_structure_541",
            # Keep two positive-PCA1 structures visible in the final 30-point
            # cohort; these replace the prior PCA2>0.8 pair in the map.
            "bondflow:monomer_20261203__final_refined_structure_484",
            "bondflow:monomer_20261203__final_refined_structure_473",
        ),
        excluded_ids=(
            # Replace the two prior high-PCA2 map markers with positive-PCA1
            # structures requested for the updated illustration.
            "bondflow:monomer_20261203__final_refined_structure_345",
            "bondflow:monomer_20261206__final_refined_structure_132",
            # The prior lactone callout had PCA1 < -0.4 and is replaced by 541.
            "bondflow:monomer_20261206__final_refined_structure_290",
            # Do not retain the prior flagged lactone fallbacks now that 541 is available.
            "bondflow:monomer_20261206__final_refined_structure_494",
            "bondflow:monomer_20261206__final_refined_structure_498",
        ),
    )
    selected = [candidates[index] for index in selected_local]
    topology = np.vstack([base_topology] + [_topology_vector(record)[None, :] for record in selected])
    shape = np.vstack([base_shape] +
                      [np.asarray(record["_shape_feature"], dtype=float)[None, :] for record in selected])
    features, weight_meta = weighted_pca_features(topology, shape, weight=weight)
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(features)
    records = base_records + selected
    for record, point in zip(records, coords):
        record["beta1"] = independent_cycle_rank(record)
        record["pca1"], record["pca2"] = float(point[0]), float(point[1])
        if record.get("source") == "bondflow":
            record["chemically_valid"] = bool(record.get("valid", False))
            record["map_eligible"] = True
            record["selection_basis"] = "required_type_plus_maximin_pca_coverage"
    annotate_structure_clashes(records, workers=workers)
    output_root = Path(output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"Output directory must be empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, output_root / "pca_records.jsonl")
    write_jsonl(imported, output_root / "bondflow_candidates.jsonl")
    np.savez_compressed(
        output_root / "pca_features.npz",
        topology=topology.astype(np.float32), shape=shape.astype(np.float32),
        weighted=features.astype(np.float32), coords=coords.astype(np.float32),
        row_index=np.arange(len(records)),
    )
    with (output_root / "bondflow_selected.jsonl").open("w") as handle:
        for local_index in selected_local:
            handle.write(json.dumps({
                "candidate_index": int(local_index),
                "id": candidates[local_index].get("id", ""),
                "valid": bool(candidates[local_index].get("valid", False)),
                "topology_type": candidates[local_index].get("topology_type", ""),
                "bond_types": sorted({str(bond.get("type", "other"))
                                       for bond in candidates[local_index].get("bonds", [])}),
            }) + "\n")
    selected_ids = {record.get("id", "") for record in selected}
    summary = {
        **base_meta,
        "bondflow_roots": [str(Path(root).resolve()) for root in bondflow_roots],
        "bondflow_library_ids": library_ids,
        "bondflow_candidates": len(imported),
        "bondflow_finite_candidates": len(candidates),
        "bondflow_selected": len(selected),
        "bondflow_selected_valid": sum(bool(record.get("valid", False)) for record in selected),
        "bondflow_selected_ids": [record.get("id", "") for record in selected],
        "bondflow_selected_topology_types": dict(Counter(record.get("topology_type", "unknown")
                                                          for record in selected)),
        "bondflow_required_types": {
            bond_type: sum(_record_has_type(record, bond_type) for record in selected)
            for bond_type in ("disulfide", "head_tail", "isopeptide", "lactone")
        },
        "bondflow_selected_invalid_ids": [record.get("id", "") for record in selected
                                           if not record.get("valid", False)],
        "bondflow_import_errors": sum(record.get("status") == "failed" for record in imported),
        "n_records": len(records),
        "n_pdb": sum(record.get("source") == "natural" for record in records),
        "source_counts": dict(Counter(record.get("source", "") for record in records)),
        "weight": weight,
        "weight_metadata": weight_meta,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca": {"n_components": 2, "random_state": 0,
                "feature_weight": "sqrt(w), sqrt(1-w)"},
        "selection_policy": "Required disulfide/head_tail/isopeptide/lactone seeds, excluded prior PCA2>0.8 pair, then valid maximin PCA coverage; invalid required fallback retained with flags",
        "selection_sha256": sha256(output_root / "bondflow_selected.jsonl"),
        "base_cache": str(Path(cache_root).resolve()),
        "selected_id_set_sha256": sha256_text("\n".join(sorted(selected_ids))),
    }
    (output_root / "pca_model_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _record_has_type(record, bond_type):
    return any(str(bond.get("type", "other")) == bond_type
               for bond in record.get("bonds", []))


def sha256_text(value):
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()


def main(argv=None):
    project = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path,
                        default=project / "outputs/peptide_landscape_pca_models_20261205_final_valid")
    parser.add_argument("--bondflow-root", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument("--selection-count", type=int, default=30)
    args = parser.parse_args(argv)
    if args.workers < 1 or not 0 <= args.weight <= 1:
        parser.error("workers must be positive and weight must be in [0, 1]")
    summary = build_cache(args.cache_root, args.bondflow_root, args.output_root,
                          workers=args.workers, weight=args.weight,
                          selection_count=args.selection_count)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
