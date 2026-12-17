#!/usr/bin/env python3
"""Separate linear peptides from a topology × conformation UMAP landscape.

Consumes the corrected cache and the previous pooled conformation UMAP. All joins
use global row indices: design IDs are not globally unique across targets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib.metadata
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np


FEATURE_FILE = "topology_structure_axes_features.npz"
RECORD_FILE = "topology_structure_axes_records.jsonl"
SOURCE_STYLE = {
    "natural": {"label": "PDB reference", "color": "#328D98"},
    "bondflow": {"label": "BondFlow", "color": "#E8813D"},
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_cache(cache_root, reuse_axes):
    """Validate provenance and align old y coordinates by row_index, never ID."""
    cache_root, reuse_axes = Path(cache_root), Path(reuse_axes)
    old_summary = json.loads((reuse_axes.parent / "umap_axes_summary.json").read_text())
    hashes = {}
    for name in (FEATURE_FILE, RECORD_FILE):
        hashes[name] = sha256(cache_root / name)
        if hashes[name] != old_summary["cache_sha256"][name]:
            raise ValueError(f"Input checksum mismatch: {name}; cannot reuse old coordinates")
    records = [json.loads(line) for line in (cache_root / RECORD_FILE).open() if line.strip()]
    with np.load(cache_root / FEATURE_FILE, allow_pickle=False) as features:
        ids = features["ids"].copy()
        topology = features["topology_features"].copy()
    n = len(records)
    if old_summary["n_records"] != n or topology.ndim != 2 or topology.shape[0] != n:
        raise ValueError("Feature/record/previous summary row counts disagree")
    if ids.tolist() != [r["id"] for r in records]:
        raise ValueError("Feature IDs and record row order disagree")
    if not np.isfinite(topology).all():
        raise ValueError("Nonfinite topology features")
    if any(r["source"] not in SOURCE_STYLE for r in records):
        raise ValueError("Unknown source in cache")
    if any(not r.get("valid", False) for r in records):
        raise ValueError("Cache contains records that did not pass the existing validity filters")
    with np.load(reuse_axes, allow_pickle=False) as previous:
        row_index, axes = previous["row_index"], previous["axes"]
        if (row_index.dtype.kind not in "iu" or row_index.shape != (n,)
                or not np.array_equal(np.sort(row_index), np.arange(n))):
            raise ValueError("Previous row_index must be a permutation of all cache rows")
        if axes.shape != (n, 2) or not np.isfinite(axes).all():
            raise ValueError("Previous UMAP axes must be finite with shape (n_records, 2)")
        y = np.empty(n, dtype=float)
        y[row_index] = axes[:, 1]
    return {
        "records": records, "topology_features": topology,
        "constrained": np.array([bool(r["bonds"]) for r in records]),
        "source": np.array([r["source"] for r in records]),
        "conformation_y": y, "cache_sha256": hashes,
        "reused_axes_sha256": sha256(reuse_axes),
    }


def fit_topology_axis(features, n_neighbors=30, seed=0, min_dist=0.1):
    """Fit one constrained-only axis; identical inputs receive identical x."""
    import umap
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    started = time.monotonic()
    n_unique = len(np.unique(features, axis=0))
    if n_unique < 4:
        raise ValueError("At least four unique constrained topology fingerprints are required")
    actual_neighbors = min(n_neighbors, n_unique - 1)
    params = dict(n_components=1, n_neighbors=actual_neighbors, min_dist=min_dist,
                  metric="euclidean", init="random", unique=True,
                  random_state=seed, n_jobs=1)
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        params["compatibility_layout"] = True
    with threadpool_limits(limits=1):
        scaled = StandardScaler().fit_transform(features)
        x = umap.UMAP(**params).fit_transform(scaled)[:, 0]
    # Enforce the invariant in addition to UMAP's unique=True contract.
    _, first, inverse = np.unique(features, axis=0, return_index=True, return_inverse=True)
    if not np.array_equal(x, x[first][inverse]) or not np.isfinite(x).all():
        raise ValueError("UMAP violated identical-fingerprint/finite-coordinate invariant")
    return x, {
        "n_neighbors": actual_neighbors, "requested_n_neighbors": n_neighbors,
        "seed": seed, "min_dist": min_dist, "unique_fingerprints": n_unique,
        "seconds": time.monotonic() - started,
        "compatibility_layout": params.get("compatibility_layout", "legacy default"),
    }


def assemble_topology_x(constrained, constrained_x):
    x = np.full(len(constrained), np.nan)
    x[constrained] = constrained_x
    return x


def source_histograms(y, source, bins):
    """Density integrates to 1 separately for each source, without smoothing."""
    widths = np.diff(bins)
    result = {}
    for name in SOURCE_STYLE:
        values = y[source == name]
        counts, _ = np.histogram(values, bins=bins)
        if int(counts.sum()) != len(values):
            raise ValueError("Histogram bins do not contain every conformation coordinate")
        density = counts / (len(values) * widths) if len(values) else np.zeros_like(widths)
        result[name] = {"n": len(values), "density": density}
    return result


def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.labelcolor": "#28333D", "text.color": "#28333D",
                         "axes.edgecolor": "#ACB5BA"})
    return plt


def draw_scatter(ax, x, y, source, constrained, small=False):
    # Interleave sources deterministically so draw order does not hide one source.
    indices = np.flatnonzero(constrained)
    indices = np.random.default_rng(0).permutation(indices)
    colors = [SOURCE_STYLE[s]["color"] for s in source[indices]]
    ax.scatter(x[indices], y[indices], c=colors, s=8 if small else 15,
               alpha=0.52 if small else 0.65, linewidths=0, rasterized=True)
    ax.set_xlabel("Covalent topology · UMAP 1")
    ax.grid(color="#E5E9EB", lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def render_main(data, x, output_dir, bins):
    plt = plot_style()
    from matplotlib.lines import Line2D

    y, source, constrained = data["conformation_y"], data["source"], data["constrained"]
    fig = plt.figure(figsize=(11.5, 6.7), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=(3.3, 1.25), wspace=0.07)
    ax = fig.add_subplot(grid[0, 0])
    side = fig.add_subplot(grid[0, 1], sharey=ax)
    draw_scatter(ax, x, y, source, constrained)
    ax.set_title(f"a   Constrained peptides  |  n = {int(constrained.sum()):,}",
                 loc="left", fontweight="bold", pad=17)
    ax.set_ylabel("Cα conformation · UMAP 1")
    side.set_title("b   Linear peptides",
                   loc="left", fontweight="bold", pad=17)
    histograms = source_histograms(y[~constrained], source[~constrained], bins)
    for name, style in SOURCE_STYLE.items():
        density = histograms[name]["density"]
        side.stairs(density, bins, orientation="horizontal", fill=True,
                    color=style["color"], alpha=0.15, linewidth=0)
        side.stairs(density, bins, orientation="horizontal", color=style["color"], lw=1.5)
    side.set_xlim(left=0)
    side.set_xlabel("Density within source")
    side.tick_params(axis="y", left=False, labelleft=False)
    side.spines["left"].set_visible(False)
    side.grid(axis="y", color="#E5E9EB", lw=0.5)
    ax.set_ylim(bins[0], bins[-1])
    handles = [Line2D([], [], marker="o", linestyle="", color=s["color"], markersize=6,
                      label=f"{s['label']}  n = {int(np.sum(constrained & (source == name))):,}")
               for name, s in SOURCE_STYLE.items()]
    ax.legend(handles=handles, loc="upper left", frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.94, fontsize=9)
    side.text(0.04, 0.98, f"Total  n = {int((~constrained).sum()):,}\n" + "\n".join(
        f"{style['label']}  n = {histograms[name]['n']:,}" for name, style in SOURCE_STYLE.items()),
        va="top", transform=side.transAxes, fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 4})
    fig.suptitle("Covalent topology–conformation landscape", fontsize=15, fontweight="bold")
    fig.savefig(output_dir / "topology_conformation_split_linear.png", dpi=240)
    fig.savefig(output_dir / "topology_conformation_split_linear.pdf", dpi=240)
    plt.close(fig)
    return histograms


def render_comparison(data, fits, output_dir):
    plt = plot_style()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharey=True, layout="constrained")
    for ax, (x_sub, meta) in zip(axes.flat, fits):
        x = assemble_topology_x(data["constrained"], x_sub)
        draw_scatter(ax, x, data["conformation_y"], data["source"], data["constrained"], small=True)
        ax.set_title(f"neighbors = {meta['n_neighbors']}, seed = {meta['seed']}", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Cα conformation · UMAP 1")
    fig.suptitle("Constrained topology-axis sensitivity · shared conformation coordinates", fontsize=14)
    fig.savefig(output_dir / "topology_axis_parameter_comparison.png", dpi=180)
    plt.close(fig)


def write_tables(data, x, histograms, bins, output_dir):
    fields = ["row_index", "id", "source", "target_id", "panel", "length", "topology_type",
              "extra_bonds", "topology_umap1", "conformation_umap1", "structure_path",
              "chain_id", "auth_chain_id", "peptide_chain"]
    with (output_dir / "split_linear_coordinates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, record in enumerate(data["records"]):
            row = {k: record.get(k, "") for k in fields}
            row.update(row_index=i, panel="constrained" if data["constrained"][i] else "linear",
                       extra_bonds=len(record["bonds"]),
                       topology_umap1=float(x[i]) if data["constrained"][i] else "",
                       conformation_umap1=float(data["conformation_y"][i]))
            writer.writerow(row)
    np.savez_compressed(output_dir / "split_linear_coordinates.npz",
                        row_index=np.arange(len(x)), topology_umap1=x,
                        conformation_umap1=data["conformation_y"], constrained=data["constrained"],
                        source=data["source"])
    with (output_dir / "linear_conformation_density.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "n", "bin_lower", "bin_upper", "density"])
        for name, histogram in histograms.items():
            for lo, hi, density in zip(bins[:-1], bins[1:], histogram["density"]):
                writer.writerow([name, histogram["n"], lo, hi, density])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_cache = Path(__file__).resolve().parents[4] / "outputs/peptide_landscape_corrected_20261126"
    parser.add_argument("--cache-root", type=Path, default=default_cache)
    parser.add_argument("--reuse-axes", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--compare", action="store_true", help="Run neighbors 15/30 × seeds 0/1/2 in parallel")
    parser.add_argument("--bins", type=int, default=70)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.bins < 2:
        parser.error("--workers must be positive and --bins must be at least 2")
    reuse_axes = args.reuse_axes or args.cache_root / "umap_separate_axes/axes_n30_seed0.npz"
    output_dir = args.output_dir or args.cache_root / "umap_split_linear"
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    data = load_cache(args.cache_root, reuse_axes)
    mask = data["constrained"]
    print(f"Validated {len(mask):,} cache rows: constrained={int(mask.sum()):,}; linear={int((~mask).sum()):,}", flush=True)
    configurations = [(n, seed) for n in (15, 30) for seed in (0, 1, 2)] if args.compare else [(30, 0)]
    features = data["topology_features"][mask]
    fits = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(configurations)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(fit_topology_axis, features, n, seed): (n, seed)
                   for n, seed in configurations}
        for future in as_completed(futures):
            key = futures[future]
            fits[key] = future.result()
            x_sub, meta = fits[key]
            np.savez_compressed(output_dir / f"topology_n{key[0]}_seed{key[1]}.npz",
                                row_index=np.flatnonzero(mask), topology_umap1=x_sub)
            print(f"Topology n={key[0]}, seed={key[1]} finished in {meta['seconds']:.1f}s", flush=True)
    main_x, main_meta = fits[(30, 0)]
    x = assemble_topology_x(mask, main_x)
    y = data["conformation_y"]
    padding = max(float(np.ptp(y)) * 0.025, 0.01)
    bins = np.linspace(float(y.min()) - padding, float(y.max()) + padding, args.bins + 1)
    histograms = render_main(data, x, output_dir, bins)
    if args.compare:
        render_comparison(data, [fits[key] for key in configurations], output_dir)
    write_tables(data, x, histograms, bins, output_dir)
    source_counts = {
        name: {"total": int(np.sum(data["source"] == name)),
               "constrained": int(np.sum(mask & (data["source"] == name))),
               "linear": int(np.sum(~mask & (data["source"] == name)))}
        for name in SOURCE_STYLE
    }
    summary = {
        "n_records": len(mask), "sources": source_counts,
        "partition_rule": "constrained iff cached extra-covalent-bond list is nonempty",
        "cache_root": str(args.cache_root.resolve()), "cache_sha256": data["cache_sha256"],
        "reused_conformation_axes": str(reuse_axes.resolve()),
        "reused_axes_sha256": data["reused_axes_sha256"],
        "topology_axis": "StandardScaler fit on all constrained rows pooled across sources, then UMAP(1)",
        "conformation_axis": f"Unchanged previous UMAP(1), pooled across all {len(mask)} rows, aligned by row_index",
        "identical_fingerprints": "unique=True; identical fingerprints have identical x; no jitter",
        "linear_topology_coordinate": "absent (NaN/blank), never artificially spread",
        "linear_histogram": "70 equal-width bins by default; density integrates to 1 within each source",
        "histogram_bins": bins.tolist(), "main_fit": main_meta,
        "configurations": [fits[key][1] for key in configurations],
        "workers": min(args.workers, len(configurations)),
        "threads_per_fit": 1, "seconds": time.monotonic() - started,
        "interpretation": "Exploratory separate one-dimensional embeddings; neither axis is a novelty or distance score. UMAP ordering, direction, and spacing are arbitrary; area is not coverage.",
        "reference_scope": "PDB-derived peptides, not a verified biosynthetic natural-only collection",
        "validity_scope": "Cached local backbone/bond geometry and typed chemical-graph consistency; no new stability or experimental validation",
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "matplotlib", "scikit-learn", "umap-learn", "numba")},
    }
    (output_dir / "split_linear_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote figures, coordinates, densities, and provenance to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
