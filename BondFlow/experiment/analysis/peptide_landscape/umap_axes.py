"""Two independent one-dimensional UMAPs of cached peptide fingerprints.

Run as a module from the repository root. Each fit pools natural and generated
records, but the topology and conformation feature blocks are never mixed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .landscape import (build_separate_umap_axes, select_regions, topology_key,
                        write_representative_montage)


def load_cached_features(cache_root):
    """Read aligned rows directly, preserving IDs repeated across targets."""
    cache_root = Path(cache_root)
    records = [json.loads(line) for line in
               (cache_root / "topology_structure_axes_records.jsonl").read_text().splitlines()
               if line.strip()]
    with np.load(cache_root / "topology_structure_axes_features.npz") as data:
        ids = data["ids"].astype(str).tolist()
        topology = data["topology_features"].copy()
        conformation = data["conformation_features"].copy()
    if ids != [str(record.get("id", "")) for record in records]:
        raise ValueError("Feature cache and metadata differ in row order or IDs")
    if any(record.get("source") == "natural" and record.get("geometry_extraction_version") != 2
           for record in records):
        raise ValueError("Natural geometry cache uses legacy chain mapping; rebuild with rebuild_cache")
    if any(block.ndim != 2 or len(block) != len(records) for block in (topology, conformation)):
        raise ValueError("Feature cache and metadata have different row counts")
    return records, topology, conformation


def _fit_job(arguments):
    cache_root, n_neighbors, min_dist, seed = arguments
    start = time.monotonic()
    _, topology, conformation = load_cached_features(cache_root)
    axes = build_separate_umap_axes(topology, conformation, n_neighbors=n_neighbors,
                                   min_dist=min_dist, random_state=seed)
    return {"n_neighbors": n_neighbors, "min_dist": min_dist, "seed": seed,
            "seconds": time.monotonic() - start, "axes": axes}


def _draw_scatter(ax, records, axes, legend=True):
    for source, color, marker, size, alpha, label in (
        ("natural", "#43847b", "o", 7, 0.25, "Natural"),
        ("bondflow", "#d4543d", "^", 20, 0.8, "BondFlow"),
    ):
        indices = [i for i, record in enumerate(records) if record.get("source") == source]
        if indices:
            ax.scatter(axes[indices, 0], axes[indices, 1], c=color, marker=marker,
                       s=size, alpha=alpha, linewidths=0,
                       label=f"{label} (n={len(indices):,})", rasterized=True)
    ax.set_xlabel("Topology UMAP 1")
    ax.set_ylabel("Cα conformation UMAP 1")
    ax.spines[["top", "right"]].set_visible(False)
    if legend:
        ax.legend(frameon=False, fontsize=8, loc="best")


def _knn_sites(features, k=15):
    scaled = StandardScaler().fit_transform(np.asarray(features, dtype=float))
    _, first, inverse = np.unique(scaled, axis=0, return_index=True, return_inverse=True)
    unique = scaled[first]
    k = min(k, len(unique) - 1)
    if k < 1:
        return first, inverse, np.empty((len(first), 0), dtype=int)
    neighbors = NearestNeighbors(n_neighbors=k, n_jobs=1).fit(unique).kneighbors(return_distance=False)
    return first, inverse, neighbors


def _axis_neighbors(values, k):
    if k == 0:
        return np.empty((len(values), 0), dtype=int)
    return NearestNeighbors(n_neighbors=k, n_jobs=1).fit(
        np.asarray(values).reshape(-1, 1)).kneighbors(return_distance=False)


def _neighbor_overlap(left, right):
    if left.shape[1] == 0:
        return 1.0
    return float(np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(left, right)]))


def _export_representatives(records, axes, output_root, n_regions):
    # Scale the two arbitrary UMAP ranges equally for exploratory region selection.
    labels, representatives = select_regions(
        records, StandardScaler().fit_transform(axes), n_regions=n_regions, random_state=0)
    with (output_root / "representatives.csv").open("w", newline="") as handle:
        fields = ["region", "row_index", "id", "source", "target_id", "chain_id", "auth_chain_id",
                  "sequence", "length", "topology_type", "bonds", "structure_path", "copied_path"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        pml = ["hide everything"]
        for region, index, source in representatives:
            record = records[index]
            source_path = Path(record.get("structure_path", ""))
            copied = ""
            if source_path.is_file():
                object_name = f"R{region + 1:02d}_{source}"
                pml.append(f'load "{source_path.resolve()}", {object_name}')
                chain_id = record.get("auth_chain_id") or record.get("peptide_chain") or record.get("chain_id")
                if chain_id:
                    pml.append(f"remove ({object_name} and not chain {chain_id})")
                pml.extend([f"show cartoon, {object_name}",
                            f"color {'lightblue' if source == 'natural' else 'salmon'}, {object_name}"])
            row = {field: record.get(field, "") for field in fields}
            row.update(region=region + 1, row_index=index, bonds=json.dumps(record.get("bonds", [])),
                       chain_id=record.get("chain_id") or record.get("peptide_chain", ""),
                       auth_chain_id=record.get("auth_chain_id", ""),
                       structure_path=str(source_path.resolve()),
                       copied_path=copied)
            writer.writerow(row)
        pml.append("orient")
        (output_root / "representatives.pml").write_text("\n".join(pml) + "\n")
    write_representative_montage(records, representatives, output_root)
    return np.asarray(labels), representatives


def run_cached_umap(cache_root, output_root, workers=6, neighbors=(15, 30), seeds=(0, 1, 2),
                    min_dist=0.1, n_regions=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cache_root, output_root = Path(cache_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    records, topology, conformation = load_cached_features(cache_root)
    if not records:
        raise ValueError("The feature cache contains no records")
    jobs = [(str(cache_root), n, min_dist, seed) for n in neighbors for seed in seeds]
    main_key = (30, 0) if (30, 0) in [(j[1], j[3]) for j in jobs] else (jobs[0][1], jobs[0][3])
    print(f"Fitting {len(jobs)} configurations on {len(records):,} pooled records; "
          f"{min(workers, len(jobs))} worker processes", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(_fit_job, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            if not np.isfinite(result["axes"]).all():
                raise ValueError("Non-finite UMAP coordinates")
            results.append(result)
            print(f"Finished neighbors={result['n_neighbors']}, seed={result['seed']} "
                  f"in {result['seconds']:.1f}s", flush=True)
    results.sort(key=lambda result: (result["n_neighbors"], result["seed"]))
    main = next(result for result in results if (result["n_neighbors"], result["seed"]) == main_key)
    main_axes = main["axes"]
    sites = [_knn_sites(features) for features in (topology, conformation)]
    with np.load(cache_root / "topology_structure_axes_features.npz") as cache:
        pca_axes = cache["axes"] if "axes" in cache else None
    pca_retention = {}
    if pca_axes is not None:
        for axis, name in enumerate(("topology", "conformation")):
            first, _, original_neighbors = sites[axis]
            pca_retention[name] = _neighbor_overlap(
                original_neighbors, _axis_neighbors(pca_axes[first, axis], original_neighbors.shape[1]))
    for result in results:
        diagnostics = {}
        for axis, name in enumerate(("topology", "conformation")):
            first, inverse, original_neighbors = sites[axis]
            values = result["axes"][:, axis]
            if not np.array_equal(values, values[first][inverse]):
                raise ValueError(f"Identical {name} fingerprints received different UMAP coordinates")
            low_neighbors = _axis_neighbors(values[first], original_neighbors.shape[1])
            baseline_neighbors = _axis_neighbors(main_axes[first, axis], original_neighbors.shape[1])
            diagnostics[name] = {
                "unique_fingerprints": len(first), "k": original_neighbors.shape[1],
                "input_neighbor_retention": _neighbor_overlap(original_neighbors, low_neighbors),
                "neighbor_overlap_vs_main": _neighbor_overlap(baseline_neighbors, low_neighbors),
            }
        result["diagnostics"] = diagnostics
        np.savez_compressed(output_root / f"axes_n{result['n_neighbors']}_seed{result['seed']}.npz",
                            axes=result["axes"], row_index=np.arange(len(records)))
    labels, representatives = _export_representatives(records, main_axes, output_root, n_regions)
    natural = [record for record in records if record.get("source") == "natural"]
    generated = [record for record in records if record.get("source") == "bondflow"]
    natural_topologies = {topology_key(record) for record in natural}
    generated_topologies = {topology_key(record) for record in generated}
    region_summary = []
    for region in range(int(labels.max()) + 1):
        members = [record for record, label in zip(records, labels) if label == region]
        by_source = {}
        for source in ("natural", "bondflow"):
            source_records = [record for record in members if record.get("source") == source]
            by_source[source] = {
                "n": len(source_records),
                "topology_types": dict(sorted(Counter(
                    str(record.get("topology_type", "unknown")) for record in source_records
                ).items())),
            }
        region_summary.append({"region": region + 1, "n": len(members), "sources": by_source})
    natural_pairs = {(topology_key(record), int(label)) for record, label in zip(records, labels)
                     if record.get("source") == "natural"}
    generated_pairs = {(topology_key(record), int(label)) for record, label in zip(records, labels)
                       if record.get("source") == "bondflow"}
    with (output_root / "topology_structure_umap_axes.csv").open("w", newline="") as handle:
        fields = ["row_index", "id", "source", "target_id", "chain_id", "auth_chain_id", "sequence", "length",
                  "topology_type", "topology_umap1", "conformation_umap1", "region", "structure_path"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, (record, point, label) in enumerate(zip(records, main_axes, labels)):
            row = {field: record.get(field, "") for field in fields}
            row.update(row_index=index, topology_umap1=float(point[0]), conformation_umap1=float(point[1]),
                       region=int(label) + 1, chain_id=record.get("chain_id") or record.get("peptide_chain", ""))
            writer.writerow(row)
    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=200)
    _draw_scatter(ax, records, main_axes)
    ax.set_title("Peptide topology–conformation landscape")
    fig.tight_layout()
    fig.savefig(output_root / "topology_structure_umap_axes.png")
    fig.savefig(output_root / "topology_structure_umap_axes.pdf")
    for region in range(int(labels.max()) + 1):
        center = main_axes[labels == region].mean(axis=0)
        ax.annotate(f"R{region + 1:02d}", center, fontsize=9, weight="bold",
                    bbox={"facecolor": "white", "edgecolor": "#888888", "alpha": 0.85, "pad": 2})
    for _, index, source in representatives:
        ax.scatter(*main_axes[index], s=75, facecolors="none",
                   edgecolors="#43847b" if source == "natural" else "#d4543d", linewidths=1)
    fig.savefig(output_root / "topology_structure_umap_regions.png")
    plt.close(fig)
    fig, panels = plt.subplots(len(neighbors), len(seeds),
                               figsize=(5 * len(seeds), 4 * len(neighbors)), dpi=160, squeeze=False)
    for result in results:
        ax = panels[list(neighbors).index(result["n_neighbors"]), list(seeds).index(result["seed"])]
        _draw_scatter(ax, records, result["axes"])
        ax.set_title(f"neighbors={result['n_neighbors']}; seed={result['seed']}")
    fig.tight_layout()
    fig.savefig(output_root / "umap_parameter_comparison.png")
    plt.close(fig)
    summary = {
        "n_records": len(records), "sources": dict(Counter(r.get("source") for r in records)),
        "cache_root": str(cache_root.resolve()), "main_neighbors": main_key[0], "main_seed": main_key[1],
        "natural_geometry_extraction_version": 2,
        "min_dist": min_dist, "topology_dimensions": topology.shape[1],
        "conformation_dimensions": conformation.shape[1], "workers": min(workers, len(jobs)),
        "axis_method": "independent UMAP(1) on topology and conformation; both pool all sources",
        "preprocessing": "StandardScaler fit on all pooled rows separately per feature block",
        "duplicate_handling": "UMAP unique=True; equal fingerprints share a coordinate; no jitter",
        "fixed_parameters": {"n_components": 1, "metric": "euclidean", "init": "random", "n_jobs": 1},
        "layout_policy": "legacy 0.5.x layout; compatibility_layout=True when the installed UMAP exposes it",
        "n_regions": int(labels.max()) + 1,
        "region_occupancy": region_summary,
        "regions": "KMeans on standardized 2D UMAP coordinates, seed=0, n_init=10; exploratory only",
        "topology_coverage": {
            "signature": "normalized typed bond endpoints; circular-rotation invariant for head-to-tail cycles",
            "natural_unique_topologies": len(natural_topologies),
            "bondflow_unique_topologies": len(generated_topologies),
            "bondflow_topologies_absent_from_natural": len(generated_topologies - natural_topologies),
            "natural_topology_region_pairs": len(natural_pairs),
            "bondflow_topology_region_pairs": len(generated_pairs),
            "bondflow_topology_region_pairs_absent_from_natural": len(generated_pairs - natural_pairs),
            "caveat": "Pairs depend on the 8 exploratory UMAP/KMeans regions; counts describe observed additions relative to this corpus",
        },
        "diagnostics": "15-neighbor retention on unique fingerprints; unweighted, excludes identical copies",
        "pca_input_neighbor_retention": pca_retention,
        "interpretation": "UMAP axes have arbitrary order, direction and spacing; area is not coverage",
        "cache_sha256": {filename: sha256((cache_root / filename).read_bytes()).hexdigest() for filename in
                         ("topology_structure_axes_features.npz", "topology_structure_axes_records.jsonl")},
        "packages": {name: version(name) for name in
                     ("umap-learn", "numpy", "scipy", "scikit-learn", "numba", "pynndescent")},
        "configurations": [{key: value for key, value in result.items() if key != "axes"} for result in results],
    }
    (output_root / "umap_axes_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--neighbors", type=int, nargs="+", default=[15, 30])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--min-dist", type=float, default=0.1)
    parser.add_argument("--regions", type=int, default=8)
    args = parser.parse_args(argv)
    if args.workers < 1 or any(n < 2 for n in args.neighbors) or not 0 <= args.min_dist <= 1:
        parser.error("workers >= 1, neighbors >= 2, and 0 <= min-dist <= 1 are required")
    output_root = args.output_root or args.cache_root / "umap_separate_axes"
    summary = run_cached_umap(args.cache_root, output_root, workers=args.workers,
                              neighbors=args.neighbors, seeds=args.seeds, min_dist=args.min_dist,
                              n_regions=args.regions)
    print(json.dumps({"output_root": str(output_root), "n_records": summary["n_records"]}), flush=True)


if __name__ == "__main__":
    main()
