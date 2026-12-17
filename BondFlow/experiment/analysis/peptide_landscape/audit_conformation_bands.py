"""Audit horizontal bands against original Cα coordinates, without changing UMAP.

Run with ``python -m BondFlow.experiment.analysis.peptide_landscape.audit_conformation_bands``.
All exhaustive comparisons use equal-length peptides. Kabsch comparisons retain
N-to-C residue order; cyclic starting positions are optimized only for pairs of
explicitly head-to-tail-cyclized peptides. These are conformation diagnostics,
not fold classifications or a coverage benchmark.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import time

import gemmi
import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.preprocessing import StandardScaler

from BondFlow.experiment.analysis.peptide_landscape.landscape import (
    AA3, _chain_geometry, _shape_vector, conformation_features_from_shape,
)
from BondFlow.experiment.analysis.peptide_landscape.split_linear import (
    SOURCE_STYLE, load_cache, plot_style, sha256,
)

CANONICAL_NAMES = dict(zip("ACDEFGHIKLMNPQRSTVWY",
                          "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split()))


def residue_diagnostics(names, expected_sequence):
    observed = "".join(AA3.get(name, "X") for name in names)
    noncanonical = [{"position": i, "name": name} for i, name in enumerate(names, 1)
                    if name not in set(CANONICAL_NAMES.values())]
    return {"observed_sequence": observed, "noncanonical_residues": noncanonical,
            "sequence_matches": observed == expected_sequence,
            "strict_standard": not noncanonical and observed == expected_sequence}


def superpose(reference, mobile):
    """Proper-rotation Kabsch fit of equal-length, residue-ordered coordinates."""
    reference, mobile = np.asarray(reference, float), np.asarray(mobile, float)
    if reference.shape != mobile.shape or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("Coordinates must have identical (n, 3) shapes")
    ref_mean, mob_mean = reference.mean(0), mobile.mean(0)
    ref, mob = reference - ref_mean, mobile - mob_mean
    u, _, vt = np.linalg.svd(mob.T @ ref)
    signs = np.eye(3)
    signs[-1, -1] = 1 if np.linalg.det(u @ vt) >= 0 else -1
    rotation = u @ signs @ vt
    aligned = mob @ rotation + ref_mean
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1))))
    return aligned, rmsd


def compare_equal_length(reference, mobile, cyclic=False):
    reference, mobile = np.asarray(reference, float), np.asarray(mobile, float)
    if reference.shape != mobile.shape:
        raise ValueError("Only equal-length comparisons are allowed")
    length = len(reference)
    best_shift, best_rmsd = 0, float("inf")
    for shift in range(length if cyclic else 1):
        _, rmsd = superpose(reference, np.roll(mobile, shift, axis=0))
        if rmsd < best_rmsd:
            best_shift, best_rmsd = shift, rmsd
    mobile = np.roll(mobile, best_shift, axis=0)
    ref_dist, mob_dist = squareform(pdist(reference)), squareform(pdist(mobile))
    i, j = np.triu_indices(length, 2)
    li, lj = np.triu_indices(length, 5)
    delta = ref_dist - mob_dist
    return {
        "ca_rmsd": best_rmsd, "best_shift": best_shift,
        "global_drmsd": float(np.sqrt(np.mean(delta[i, j] ** 2))) if len(i) else float("nan"),
        "long_range_drmsd": float(np.sqrt(np.mean(delta[li, lj] ** 2))) if len(li) else float("nan"),
        "contact_disagreement": float(np.mean((ref_dist[li, lj] < 8) != (mob_dist[li, lj] < 8)))
        if len(li) else float("nan"),
    }


def compare_length_group(job):
    """Exhaustive equal-length metrics in bounded batches; worker-safe."""
    row_index, coords, cyclic = job
    coords = np.asarray(coords, float)
    count, length, _ = coords.shape
    pi, pj = np.triu_indices(count, 1)
    result = {"row_i": np.asarray(row_index)[pi], "row_j": np.asarray(row_index)[pj],
              "best_shift": np.zeros(len(pi), dtype=np.int16)}
    for key in ("ca_rmsd", "global_drmsd", "long_range_drmsd", "contact_disagreement"):
        result[key] = np.full(len(pi), np.nan)
    centered = coords - coords.mean(1, keepdims=True)
    norms = np.sum(centered ** 2, axis=(1, 2))
    distances = np.stack([squareform(pdist(c)) for c in coords])
    gi, gj = np.triu_indices(length, 2)
    li, lj = np.triu_indices(length, 5)
    for start in range(0, len(pi), 1024):
        sl = slice(start, start + 1024)
        a, b = pi[sl], pj[sl]
        h = np.einsum("bni,bnj->bij", centered[b], centered[a])
        u, s, vt = np.linalg.svd(h)
        sign = np.where(np.linalg.det(u @ vt) >= 0, 1., -1.)
        sum_s = s[:, 0] + s[:, 1] + sign * s[:, 2]
        result["ca_rmsd"][sl] = np.sqrt(np.maximum(norms[a] + norms[b] - 2 * sum_s, 0) / length)
        delta = distances[a] - distances[b]
        if len(gi):
            result["global_drmsd"][sl] = np.sqrt(np.mean(delta[:, gi, gj] ** 2, axis=1))
        if len(li):
            result["long_range_drmsd"][sl] = np.sqrt(np.mean(delta[:, li, lj] ** 2, axis=1))
            result["contact_disagreement"][sl] = np.mean(
                (distances[a][:, li, lj] < 8) != (distances[b][:, li, lj] < 8), axis=1)
    for index in np.flatnonzero(np.asarray(cyclic)[pi] & np.asarray(cyclic)[pj]):
        metric = compare_equal_length(coords[pi[index]], coords[pj[index]], cyclic=True)
        for key, value in metric.items():
            result[key][index] = value
    return result


def extract_file(job):
    """One file per job; preserve mmCIF label chain/residue identifiers."""
    path, requests = job
    try:
        block = None
        if Path(path).suffix.lower() in {".cif", ".mmcif"}:
            block = gemmi.cif.read_file(path).sole_block()
            structure = gemmi.make_structure_from_block(block)
        else:
            structure = gemmi.read_structure(path)
        residue_map = defaultdict(list)
        if block is not None:
            for chain in structure[0]:
                for residue in chain:
                    residue_map[residue.subchain].append(residue)
        values, errors = [], []
        for index, record in requests:
            try:
                chain = record.get("chain_id") or record.get("peptide_chain")
                length = int(record["length"])
                ca, _, names = _chain_geometry(structure, chain, length, block, residue_map)
                if ca.shape != (length, 3):
                    raise ValueError(f"Chain/length mismatch: {chain}, {ca.shape}")
                diagnostics = residue_diagnostics(names, record["sequence"])
                values.append((index, ca, _shape_vector({"_ca_coords": ca}), diagnostics))
            except Exception as exc:
                errors.append({"row_index": index, "path": path, "error": str(exc)})
        return values, errors
    except Exception as exc:
        return [], [{"path": path, "error": str(exc)}]


def summary_stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0}
    return {"n": len(values), "q10": float(np.quantile(values, .1)),
            "median": float(np.median(values)), "q90": float(np.quantile(values, .9)),
            "max": float(values.max())}


def summarize_pairs(pairs, selected):
    result = {key: summary_stats(pairs[key][selected]) for key in
              ("delta_y", "descriptor_distance", "ca_rmsd", "global_drmsd", "long_range_drmsd")}
    result["n_pairs"] = int(selected.sum())
    for threshold in (1., 2., 3., 5.):
        result[f"ca_rmsd_above_{threshold:g}A_fraction"] = float(
            np.mean(pairs["ca_rmsd"][selected] > threshold)) if selected.any() else None
    return result


def choose_examples(data, pairs, close_mask):
    """Purposefully select illustrative extremes, separate from exhaustive counts."""
    records = data["records"]
    examples, used = [], set()
    ri, rj = pairs["row_i"], pairs["row_j"]

    def choose(label, selected, score, maximum=True):
        selected = selected & np.isfinite(score)
        candidates = np.flatnonzero(selected)
        if not len(candidates):
            return
        candidates = candidates[np.argsort(score[candidates])]
        if maximum:
            candidates = candidates[::-1]
        index = next((int(v) for v in candidates if int(v) not in used), None)
        if index is None:
            return
        used.add(index)
        examples.append({"label": label, "pair_index": index})

    choose("Exact y collision · control", pairs["delta_y"] == 0, pairs["ca_rmsd"], maximum=False)
    for lo, hi in ((1, 3), (7, 8), (14, 17)):
        band = close_mask & (data["conformation_y"][ri] >= lo) & (data["conformation_y"][ri] < hi)
        choose(f"Same band [{lo}, {hi}) · large difference", band, pairs["ca_rmsd"])
    cross = data["source"][ri] != data["source"][rj]
    choose("PDB / BondFlow · large difference", close_mask & cross, pairs["ca_rmsd"])
    # Similar high-dimensional descriptors but distinct full ordered conformations.
    choose("Close descriptors · large difference", close_mask & (pairs["descriptor_distance"] < 1),
           pairs["ca_rmsd"])
    for n, example in enumerate(examples, 1):
        k = example["pair_index"]
        example["example"] = n
        for key, values in pairs.items():
            example[key] = float(values[k]) if np.issubdtype(values.dtype, np.floating) else int(values[k])
        example["id_i"], example["id_j"] = records[ri[k]]["id"], records[rj[k]]["id"]
    return examples


def trace_label(record, row):
    label = record.get("pdb_id") or record.get("target_id") or ""
    return f"{SOURCE_STYLE[record['source']]['label']} · {label} · row {row}"


def render_examples(data, pairs, examples, coords, output, stem="same_y_structural_examples"):
    plt = plot_style()
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(13, 3.1 * len(examples)), layout="constrained")
    grid = fig.add_gridspec(len(examples), 3, width_ratios=(1.2, 1.2, 1))
    records = data["records"]
    for row, example in enumerate(examples):
        i, j = example["row_i"], example["row_j"]
        reference = coords[i]
        mobile = np.roll(coords[j], example["best_shift"], axis=0)
        aligned, _ = superpose(reference, mobile)
        center = reference.mean(0)
        reference, aligned = reference - center, aligned - center
        labels = (trace_label(records[i], i), trace_label(records[j], j))
        # Color by member here, allowing a clear overlay for same-source pairs.
        colors = ("#328D98", "#B754A6")
        for col, elev, azim in ((0, 20, 35), (1, 10, 125)):
            ax = fig.add_subplot(grid[row, col], projection="3d")
            for trace, color in zip((reference, aligned), colors):
                ax.plot(*trace.T, color=color, linewidth=2, alpha=.85)
                ax.scatter(*trace[0], color=color, s=18)
            extent = max(np.abs(np.vstack((reference, aligned))).max() * 1.1, 2)
            ax.set(xlim=(-extent, extent), ylim=(-extent, extent), zlim=(-extent, extent))
            ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
            if col == 0:
                ax.set_title(f"{example['example']}. {example['label']}\n"
                             f"L = {records[i]['length']} · Δy = {example['delta_y']:.5f}\n"
                             f"Cα RMSD = {example['ca_rmsd']:.2f} Å", fontsize=9, loc="left")
                ax.legend([Line2D([], [], color=c, lw=2) for c in colors], labels,
                          fontsize=7, loc="lower left", frameon=False)
            else:
                caption = "Same superposition · second view"
                if "tm_alignment" in example:
                    tm = example["tm_alignment"]
                    caption += (f"\nTM-align score = {tm['tm_score']:.3f} · "
                                f"{tm['aligned_residues']}/{records[i]['length']} residues aligned")
                ax.set_title(caption, fontsize=8)
        ax = fig.add_subplot(grid[row, 2])
        diff = squareform(pdist(mobile)) - squareform(pdist(coords[i]))
        limit = max(float(np.quantile(np.abs(diff), .98)), .2)
        im = ax.imshow(diff, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"Distance-map difference\nlong-range dRMSD = {example['long_range_drmsd']:.2f} Å", fontsize=9)
        ax.set_xlabel("Residue index"); ax.set_ylabel("Residue index")
        fig.colorbar(im, ax=ax, fraction=.05, pad=.03, label="Δ Cα distance (Å)")
    fig.suptitle("Same conformation-axis height: original-coordinate checks\n"
                 "Illustrative cases selected deliberately; full pair statistics are reported separately",
                 fontsize=13)
    fig.savefig(output / f"{stem}.png", dpi=180)
    fig.savefig(output / f"{stem}.pdf", dpi=180)
    plt.close(fig)


def render_diagnostics(data, pairs, close_mask, examples, output):
    plt = plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax = axes[0, 0]
    mask, y = data["constrained"], data["conformation_y"]
    for source, style in SOURCE_STYLE.items():
        selected = mask & (data["source"] == source)
        ax.scatter(data["topology_x"][selected], y[selected], s=5, alpha=.35,
                   c=style["color"], label=style["label"], rasterized=True)
    for example in examples:
        i, j = example["row_i"], example["row_j"]
        ax.scatter(data["topology_x"][[i, j]], y[[i, j]], s=65, facecolors="none", edgecolors="#333333")
        ax.annotate(str(example["example"]), (data["topology_x"][i], y[i]),
                    xytext=(5, 6), textcoords="offset points", fontsize=9, fontweight="bold")
    ax.set(xlabel="Topology UMAP 1", ylabel="Cα-conformation UMAP 1", title="a  Locations of inspected examples")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[0, 1]
    h = ax.hexbin(pairs["delta_y"], pairs["ca_rmsd"], gridsize=70, bins="log",
                  mincnt=1, cmap="viridis", rasterized=True)
    ax.set(xlabel="Absolute Δ conformation UMAP 1", ylabel="Ordered Cα RMSD (Å)",
           title="b  All equal-length pairs")
    fig.colorbar(h, ax=ax, label="Pairs")
    ax = axes[1, 0]
    h = ax.hexbin(pairs["delta_y"][close_mask], pairs["ca_rmsd"][close_mask],
                  gridsize=50, bins="log", mincnt=1, cmap="viridis", rasterized=True)
    ax.set(xlabel="Absolute Δ conformation UMAP 1", ylabel="Ordered Cα RMSD (Å)",
           title=f"c  Visually close pairs (Δy ≤ {data['tolerance']:g})")
    fig.colorbar(h, ax=ax, label="Pairs")
    ax = axes[1, 1]
    h = ax.hexbin(pairs["descriptor_distance"][close_mask], pairs["ca_rmsd"][close_mask],
                  gridsize=50, bins="log", mincnt=1, cmap="viridis", rasterized=True)
    ax.set(xlabel="Distance in standardized 67D descriptor", ylabel="Ordered Cα RMSD (Å)",
           title="d  Close-y pairs: descriptor vs original geometry")
    fig.colorbar(h, ax=ax, label="Pairs")
    fig.suptitle("Audit of conformation-axis bands · exhaustive equal-length comparisons", fontsize=14)
    fig.savefig(output / "conformation_band_diagnostics.png", dpi=200)
    fig.savefig(output / "conformation_band_diagnostics.pdf", dpi=200)
    plt.close(fig)


def export_examples(data, examples, coords, output):
    examples_dir = output / "example_ca_structures"
    examples_dir.mkdir(exist_ok=True)
    pml = ["reinitialize", "bg_color white"]
    for example in examples:
        k = example["example"]
        i, j = example["row_i"], example["row_j"]
        reference = coords[i]
        mobile, _ = superpose(reference, np.roll(coords[j], example["best_shift"], axis=0))
        for suffix, row, ca, color in (("a", i, reference, "teal"), ("b", j, mobile, "violetpurple")):
            record = data["records"][row]
            sequence = record["sequence"]
            if suffix == "b":
                sequence = "".join(np.roll(list(sequence), example["best_shift"]))
            lines = [f"REMARK C-alpha trace only; original global row {row}; example {k}{suffix}"]
            for n, (aa, xyz) in enumerate(zip(sequence, ca), 1):
                residue = CANONICAL_NAMES.get(aa, "UNK")
                lines.append(f"ATOM  {n:5d}  CA  {residue:3s} A{n:4d}    "
                             f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C")
            lines.extend(["TER", "END"])
            path = examples_dir / f"example_{k}{suffix}_row_{row}.pdb"
            path.write_text("\n".join(lines) + "\n")
            name = f"example_{k}{suffix}"
            pml += [f'load "{path.resolve()}", {name}', f"color {color}, {name}",
                    f"show ribbon, {name}"]
    pml += ["hide everything, all", "show ribbon, all", "set ribbon_trace_atoms, 1", "orient"]
    (output / "examples.pml").write_text("\n".join(pml) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[4] / "outputs/peptide_landscape_corrected_20261126"
    parser.add_argument("--cache-root", type=Path, default=default)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--y-tolerance", type=float, default=.1)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.y_tolerance < 0:
        parser.error("workers must be positive; y-tolerance must be nonnegative")
    root = args.cache_root
    output = args.output_dir or root / "conformation_band_audit"
    output.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    data = load_cache(root, root / "umap_separate_axes/axes_n30_seed0.npz")
    with np.load(root / "umap_split_linear/split_linear_coordinates.npz") as cache:
        np.testing.assert_array_equal(cache["row_index"], np.arange(len(data["records"])))
        np.testing.assert_array_equal(cache["conformation_umap1"], data["conformation_y"])
        data["topology_x"] = cache["topology_umap1"].copy()
    data["tolerance"] = args.y_tolerance
    with np.load(root / "topology_structure_axes_features.npz") as cache:
        conformation = cache["conformation_features"].copy()
    scaled = StandardScaler().fit_transform(conformation.astype(float))
    records, mask = data["records"], data["constrained"]
    indices = np.flatnonzero(mask)
    by_path = defaultdict(list)
    for index in indices:
        by_path[records[index]["structure_path"]].append((int(index), records[index]))
    coords, shapes, errors, residue_checks = {}, {}, [], {}
    print(f"Extracting {len(indices):,} constrained chains from {len(by_path):,} files with {args.workers} workers", flush=True)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(extract_file, item) for item in sorted(by_path.items())]
        for done, future in enumerate(as_completed(futures), 1):
            values, problems = future.result()
            errors.extend(problems)
            for index, ca, shape, diagnostics in values:
                coords[index], shapes[index] = ca, shape
                residue_checks[index] = diagnostics
            if done % 500 == 0 or done == len(futures):
                print(f"Extracted {done:,}/{len(futures):,} files", flush=True)
    (output / "extraction_errors.json").write_text(json.dumps(errors, indent=2) + "\n")
    if errors or len(coords) != len(indices):
        raise ValueError(f"Original-coordinate extraction failed; see {output / 'extraction_errors.json'}")
    flagged = [{"row_index": int(i), "id": records[i]["id"], "source": records[i]["source"],
                "expected_sequence": records[i]["sequence"], **residue_checks[i]}
               for i in indices if not residue_checks[i]["strict_standard"]]
    (output / "residue_identity_flags.json").write_text(json.dumps(flagged, indent=2) + "\n")
    strict = np.array([residue_checks[i]["strict_standard"] if i in residue_checks else False
                       for i in range(len(records))])
    full_shapes = np.stack([shapes[i] for i in indices])
    reconstructed = conformation_features_from_shape(full_shapes)
    max_error = float(np.max(np.abs(reconstructed - conformation[indices])))
    if max_error > 1e-6:
        raise ValueError(f"Re-extracted descriptors differ from the cache: max error {max_error}")
    offsets = np.r_[0, np.cumsum([len(coords[i]) for i in indices])]
    np.savez_compressed(output / "constrained_ca_coordinates.npz", row_index=indices,
                        offsets=offsets, coordinates=np.vstack([coords[i] for i in indices]),
                        full_shape_features=full_shapes)
    print(f"Cached geometry features reproduced (max error {max_error:.3g}); "
          f"{len(flagged)} chains flagged for residue identity", flush=True)
    length = np.array([r["length"] for r in records])
    cyclic = np.array([any(b["type"] == "head_tail" for b in r["bonds"]) for r in records])
    jobs = []
    for n in np.unique(length[indices]):
        ix = indices[length[indices] == n]
        if len(ix) > 1:
            jobs.append((ix, np.stack([coords[i] for i in ix]), cyclic[ix]))
    all_results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(compare_length_group, job) for job in jobs]
        for future in as_completed(futures):
            all_results.append(future.result())
    pairs = {key: np.concatenate([r[key] for r in all_results]) for key in all_results[0]}
    order = np.lexsort((pairs["row_j"], pairs["row_i"]))
    pairs = {k: v[order] for k, v in pairs.items()}
    ri, rj = pairs["row_i"], pairs["row_j"]
    pairs["delta_y"] = np.abs(data["conformation_y"][ri] - data["conformation_y"][rj])
    pairs["descriptor_distance"] = np.linalg.norm(scaled[ri] - scaled[rj], axis=1)
    pairs["length"] = length[ri]
    pairs["strict_standard_pair"] = strict[ri] & strict[rj]
    close = pairs["delta_y"] <= args.y_tolerance
    examples = choose_examples(data, pairs, close & pairs["strict_standard_pair"])
    np.savez_compressed(output / "all_equal_length_pair_metrics.npz", **pairs)
    fields = list(pairs) + ["source_i", "source_j", "id_i", "id_j"]
    with (output / "close_y_equal_length_pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for k in np.flatnonzero(close):
            row = {key: values[k].item() for key, values in pairs.items()}
            row.update(source_i=records[ri[k]]["source"], source_j=records[rj[k]]["source"],
                       id_i=records[ri[k]]["id"], id_j=records[rj[k]]["id"])
            writer.writerow(row)
    (output / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    render_diagnostics(data, pairs, close, examples, output)
    render_examples(data, pairs, examples, coords, output)
    export_examples(data, examples, coords, output)
    summaries = {"all_equal_length_pairs": summarize_pairs(pairs, np.ones(len(ri), bool)),
                 "close_y_equal_length_pairs": summarize_pairs(pairs, close),
                 "strict_standard_all_pairs": summarize_pairs(pairs, pairs["strict_standard_pair"]),
                 "strict_standard_close_y_pairs": summarize_pairs(pairs, close & pairs["strict_standard_pair"])}
    source_pairs = np.array(["/".join(sorted((a, b))) for a, b in zip(data["source"][ri], data["source"][rj])])
    for name in sorted(set(source_pairs)):
        summaries[f"close_y_{name}"] = summarize_pairs(pairs, close & (source_pairs == name))
    y_values, y_counts = np.unique(data["conformation_y"][indices], return_counts=True)
    summary = {
        "n_constrained": len(indices), "n_files": len(by_path), "workers": args.workers,
        "seconds": time.monotonic() - started, "cache_sha256": data["cache_sha256"],
        "old_axes_sha256": data["reused_axes_sha256"],
        "max_reextracted_feature_error": max_error,
        "distinct_y": len(y_values), "exact_y_duplicate_groups": int(np.sum(y_counts > 1)),
        "unique_67D_descriptors": len(np.unique(conformation[indices], axis=0)),
        "unique_local_histogram_blocks": len(np.unique(conformation[indices, :64], axis=0)),
        "strict_standard_residue_chains": int(strict.sum()),
        "residue_identity_flagged_chains": len(flagged),
        "sequence_mismatch_chains": sum(not r["sequence_matches"] for r in flagged),
        "descriptor_definition": "4x16-bin histograms of Cα distances for sequence gaps 1–4, normalized by Rg; plus 3 normalized covariance eigenvalues. No longer-range histogram blocks or residue-specific contact map.",
        "y_tolerance": args.y_tolerance, "summaries": summaries,
        "pair_metric_definition": "Equal length; N-to-C residue correspondence; proper-rotation Kabsch Cα RMSD. If both backbones are head-to-tail closed, choose the cyclic shift minimizing Kabsch RMSD. No reversal or sequence-independent local alignment.",
        "drmsd_definition": "RMS difference of unordered Cα pairwise distances in Å; global: sequence gap >=2; long-range: gap >=5, relative to the chosen correspondence; absent pairs yield NaN.",
        "contact_definition": "Fraction of gap>=5 pairs whose Cα distance<8Å contact indicator disagrees",
        "example_selection": "Deliberate illustrative extremes in specified y bands, one exact collision control and a cross-source comparison. Examples are not a random sample; population descriptions use all equal-length pairs.",
        "limitations": "Pair counts are correlated and weighted by dataset redundancy. Ordered RMSD measures whole-chain positional differences, not proof of a different fold. Short peptides and differing loop registers require additional interpretation. Close scalar coordinates do not certify structural equivalence. No axes or source structures are modified.",
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "gemmi", "matplotlib", "scikit-learn")},
    }
    (output / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"counts": {k: v['n_pairs'] for k, v in summaries.items()},
                      "close_y_ca_rmsd": summaries['close_y_equal_length_pairs']['ca_rmsd'],
                      "output": str(output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
