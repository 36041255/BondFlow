"""US-align precomputed conformation UMAP after whole-chain RMSD redundancy removal.

Run as a module. Uses only the audited constrained-coordinate cache; all previous
artifacts remain intact. US-align batches are checkpointed by complete provenance.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib.metadata
import inspect
import json
import multiprocessing
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from BondFlow.experiment.analysis.peptide_landscape.audit_conformation_bands import CANONICAL_NAMES
from BondFlow.experiment.analysis.peptide_landscape.landscape import topology_key, write_representative_montage
from BondFlow.experiment.analysis.peptide_landscape.split_linear import SOURCE_STYLE, load_cache, plot_style, sha256


def greedy_representatives(rmsd, threshold=.5):
    """Stable nontransitive clustering; every member is within its actual seed."""
    representatives = []
    assignment = np.empty(len(rmsd), dtype=int)
    for i in range(len(rmsd)):
        hits = [j for j in representatives if rmsd[i, j] < threshold]
        if hits:
            assignment[i] = min(hits, key=lambda j: (rmsd[i, j], j))
        else:
            representatives.append(i)
            assignment[i] = i
    return np.asarray(representatives, dtype=int), assignment


def joint_groups(records, row_index, representative_rows):
    groups = {}
    for row, representative in zip(row_index, representative_rows):
        record = records[row]
        key = (record["source"], int(representative), topology_key(record))
        if key not in groups:
            groups[key] = {"source": record["source"], "representative_row": int(representative),
                           "topology_signature": repr(key[2]), "row_index": int(row),
                           "independent_cycle_rank": independent_cycle_rank(record), "members": []}
        groups[key]["members"].append(int(row))
    return list(groups.values())


def independent_cycle_rank(record):
    """Return the residue-level first Betti number of a peptide covalent graph.

    The sequential peptide backbone is included as ``length - 1`` edges. Extra
    bonds are added as chemically distinct edges, including a head-to-tail bond
    between adjacent residues in a short cyclic peptide. Repeated declarations
    of the same atom-to-atom bond are counted once.
    """
    length = int(record.get("length") or len(record.get("sequence", "")))
    if length <= 0:
        return 0

    parent = list(range(length + 1))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        left, right = find(left), find(right)
        if left == right:
            return False
        parent[right] = left
        return True

    # The sequential backbone connects all residues of a complete chain.
    edge_count = max(0, length - 1)
    component_count = length
    for residue in range(1, length):
        if union(residue, residue + 1):
            component_count -= 1

    seen_bonds = set()
    for bond in record.get("bonds") or []:
        try:
            left = int(bond["res1"])
            right = int(bond["res2"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid covalent bond in record: {bond!r}") from error
        if not (1 <= left <= length and 1 <= right <= length) or left == right:
            raise ValueError(f"Covalent bond endpoints outside peptide: {bond!r}")
        atom_left = str(bond.get("atom1", "")).upper()
        atom_right = str(bond.get("atom2", "")).upper()
        endpoint_left = (left, atom_left)
        endpoint_right = (right, atom_right)
        identity = tuple(sorted((endpoint_left, endpoint_right)))
        # Synthetic records may omit atom names; in that case residue endpoints
        # are the strongest available identity for duplicate declarations.
        if not atom_left and not atom_right:
            identity = (min(left, right), max(left, right))
        if identity in seen_bonds:
            continue
        seen_bonds.add(identity)
        edge_count += 1
        if union(left, right):
            component_count -= 1
    return int(edge_count - length + component_count)


def structural_distance(tm1, tm2):
    tm1, tm2 = np.asarray(tm1), np.asarray(tm2)
    if tm1.shape != tm2.shape or tm1.ndim != 2 or tm1.shape[0] != tm1.shape[1]:
        raise ValueError("TM matrices must be square and have the same shape")
    if not np.isfinite(tm1).all() or not np.isfinite(tm2).all():
        raise ValueError("Nonfinite or missing US-align scores")
    distance = np.asarray(1 - (tm1 + tm2) / 2, dtype=np.float32)
    if distance.min() < -1e-6 or distance.max() > 1.000001 or not np.allclose(distance, distance.T):
        raise ValueError("US-align dissimilarity must be symmetric and in [0, 1]")
    np.fill_diagonal(distance, 0)
    return np.clip(distance, 0, 1)


def parse_alignment_table(text):
    rows = []
    for line in text.splitlines():
        if not line or line.startswith(("#", "@")):
            continue
        fields = line.split()
        if len(fields) != 11:
            raise ValueError(f"Unexpected US-align output line: {line[:180]}")
        rows.append({"name1": fields[0], "name2": fields[1], "tm1": float(fields[2]),
                     "tm2": float(fields[3]), "rmsd": float(fields[4]),
                     "length1": int(fields[8]), "length2": int(fields[9]), "lali": int(fields[10])})
    return rows


def write_ca(path, coords, sequence):
    lines = ["REMARK Isolated peptide C-alpha trace for US-align"]
    for k, (aa, xyz) in enumerate(zip(sequence, coords), 1):
        lines.append(f"ATOM  {k:5d}  CA  {CANONICAL_NAMES[aa]:3s} A{k:4d}    "
                     f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C")
    path.write_text("\n".join(lines + ["TER", "END"]) + "\n")


def load_inputs(root, threshold):
    audit = root / "conformation_band_audit"
    data = load_cache(root, root / "umap_separate_axes/axes_n30_seed0.npz")
    flags = {r["row_index"] for r in json.loads((audit / "residue_identity_flags.json").read_text())}
    with np.load(audit / "constrained_ca_coordinates.npz") as a:
        coords = {int(i): a["coordinates"][start:stop].copy()
                  for i, start, stop in zip(a["row_index"], a["offsets"][:-1], a["offsets"][1:])}
    rows = np.array(sorted(set(coords) - flags))
    # Only audited standard chains are included. Uncompared (different-length)
    # pairs are infinity, so they cannot merge under a whole-chain criterion.
    local_index = np.full(len(data["records"]), -1, dtype=int)
    local_index[rows] = np.arange(len(rows))
    rmsd = np.full((len(rows), len(rows)), np.inf, dtype=np.float64)
    np.fill_diagonal(rmsd, 0)
    with np.load(audit / "all_equal_length_pair_metrics.npz") as a:
        keep = (local_index[a["row_i"]] >= 0) & (local_index[a["row_j"]] >= 0)
        i, j = local_index[a["row_i"][keep]], local_index[a["row_j"][keep]]
        rmsd[i, j] = a["ca_rmsd"][keep]; rmsd[j, i] = a["ca_rmsd"][keep]
    reps, assignment = greedy_representatives(rmsd, threshold)
    data.update(rows=rows, coords=coords, representative_rows=rows[reps],
                assigned_rows=rows[assignment], member_rmsd=rmsd[np.arange(len(rows)), assignment])
    data["groups"] = joint_groups(data["records"], rows, rows[assignment])
    with np.load(root / "umap_split_linear/split_linear_coordinates.npz") as a:
        np.testing.assert_array_equal(a["row_index"], np.arange(len(data["records"])))
        data["topology_x"] = a["topology_umap1"].copy()
    data["source_hashes"] = {str(p.relative_to(root)): sha256(p) for p in
                             (audit / "constrained_ca_coordinates.npz",
                              audit / "all_equal_length_pair_metrics.npz",
                              audit / "residue_identity_flags.json",
                              root / "umap_split_linear/split_linear_coordinates.npz")}
    return data


def run_batch(job):
    binary, ca_dir, batch_dir, signature, batch_index, mode, pairs = job
    path = Path(batch_dir) / f"batch_{batch_index:06d}_mm{mode}.npz"
    if path.is_file():
        with np.load(path) as a:
            if str(a["signature"].item()) != signature:
                raise ValueError(f"Checkpoint provenance mismatch: {path}")
            if not np.array_equal(a["pairs"], pairs):
                raise ValueError(f"Checkpoint pair mismatch: {path}")
        return {"path": str(path), "n": len(pairs), "cached": True}
    listing = path.with_suffix(".pairs")
    listing.write_text("".join(f"row_{i}.pdb\trow_{j}.pdb\n" for i, j in pairs))
    command = [binary, "-dirpair", str(Path(ca_dir).resolve()) + "/", str(listing.resolve()),
               "-outfmt", "2", "-mol", "prot", "-mm", str(mode)]
    start = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if result.returncode:
        raise RuntimeError(f"US-align failed: {result.stderr[-1000:]} {result.stdout[-1000:]}")
    rows = parse_alignment_table(result.stdout)
    if len(rows) != len(pairs):
        raise ValueError(f"US-align returned {len(rows)} of {len(pairs)} rows; {result.stderr[-500:]}")
    for (i, j), row in zip(pairs, rows):
        names = [int(re.search(r"row_(\d+)\.pdb", row[name]).group(1)) for name in ("name1", "name2")]
        if names != [int(i), int(j)]:
            raise ValueError("US-align output order disagrees with input pair list")
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, signature=signature, pairs=pairs,
                        tm1=np.array([r["tm1"] for r in rows], dtype=np.float32),
                        tm2=np.array([r["tm2"] for r in rows], dtype=np.float32),
                        rmsd=np.array([r["rmsd"] for r in rows], dtype=np.float32),
                        length1=np.array([r["length1"] for r in rows], dtype=np.int16),
                        length2=np.array([r["length2"] for r in rows], dtype=np.int16),
                        lali=np.array([r["lali"] for r in rows], dtype=np.int16),
                        seconds=time.monotonic() - start)
    temporary.replace(path)
    listing.unlink()
    if result.stderr.strip():
        path.with_suffix(".stderr").write_text(result.stderr)
    return {"path": str(path), "n": len(pairs), "cached": False}


def make_jobs(data, binary, output, signature, batch_size):
    rows, records = data["representative_rows"], data["records"]
    i, j = np.triu_indices(len(rows), 1)
    cyclic = np.array([any(b["type"] == "head_tail" for b in records[r]["bonds"]) for r in rows])
    modes = np.where(cyclic[i] & cyclic[j], 3, 0)
    jobs = []
    for mode in (0, 3):
        selected = np.flatnonzero(modes == mode)
        for start in range(0, len(selected), batch_size):
            ix = selected[start:start + batch_size]
            pairs = np.column_stack((rows[i[ix]], rows[j[ix]]))
            jobs.append((str(binary), str(output / "ca_structures"), str(output / "batches"),
                         signature, len(jobs), mode, pairs))
    return jobs


def assemble_matrices(data, jobs):
    rows = data["representative_rows"]
    indices = {int(row): i for i, row in enumerate(rows)}
    score = np.full((len(rows), len(rows)), np.nan, dtype=np.float32)
    coverage = np.zeros((len(rows), len(rows)), dtype=np.int16)
    np.fill_diagonal(score, 1)
    for job in jobs:
        _, _, folder, signature, index, mode, pairs = job
        with np.load(Path(folder) / f"batch_{index:06d}_mm{mode}.npz") as a:
            if str(a["signature"].item()) != signature or not np.array_equal(a["pairs"], pairs):
                raise ValueError("Invalid checkpoint at assembly")
            i = np.array([indices[int(r)] for r in pairs[:, 0]])
            j = np.array([indices[int(r)] for r in pairs[:, 1]])
            expected1 = [data["records"][r]["length"] for r in pairs[:, 0]]
            expected2 = [data["records"][r]["length"] for r in pairs[:, 1]]
            if not np.array_equal(a["length1"], expected1) or not np.array_equal(a["length2"], expected2):
                raise ValueError("US-align read a different length than the audited coordinate chain")
            score[i, j] = a["tm1"]; score[j, i] = a["tm2"]
            coverage[i, j] = a["lali"]; coverage[j, i] = a["lali"]
    return structural_distance(score, score.T), score, coverage


def neighbor_retention(distance, axis):
    from sklearn.neighbors import NearestNeighbors
    # Explicitly remove self; score ties may otherwise rank another row first.
    high = np.stack([np.argsort(np.where(np.arange(len(distance)) == i, np.inf, row),
                                    kind="stable")[:15] for i, row in enumerate(distance)])
    low = NearestNeighbors(n_neighbors=15).fit(axis[:, None]).kneighbors(return_distance=False)
    return float(np.mean([len(set(a) & set(b)) / 15 for a, b in zip(high, low)]))


def fit_axis(distance, seed):
    import umap
    params = {"n_components": 1, "metric": "precomputed", "n_neighbors": 30,
              "min_dist": .1, "random_state": seed, "init": "random", "n_jobs": 1}
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        params["compatibility_layout"] = True
    axis = umap.UMAP(**params).fit_transform(distance)[:, 0]
    return axis, neighbor_retention(distance, axis)


def export_and_plot(data, axes, retention, output, threshold):
    plt = plot_style()
    from matplotlib.colors import BoundaryNorm
    from matplotlib.lines import Line2D
    representative_index = {int(r): i for i, r in enumerate(data["representative_rows"])}
    groups = data["groups"]
    for group in groups:
        group["topology_umap1"] = float(data["topology_x"][group["row_index"]])
        group["conformation_umap1"] = float(axes[0][representative_index[group["representative_row"]]])
        group["independent_cycle_rank"] = int(group["independent_cycle_rank"])
        group["member_count"] = len(group["members"])
    (output / "joint_groups.json").write_text(json.dumps(groups, indent=2) + "\n")
    cluster_counts = Counter(int(r) for r in data["assigned_rows"])
    fields = ["row_index", "id", "source", "target_id", "length", "topology_type", "representative_row",
              "ca_rmsd_to_representative", "cluster_size", "independent_cycle_rank",
              "topology_umap1", "conformation_umap1", "structure_path"]
    with (output / "all_members.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row, rep, rmsd in zip(data["rows"], data["assigned_rows"], data["member_rmsd"]):
            record = data["records"][row]
            values = {key: record.get(key, "") for key in fields}
            values.update(row_index=int(row), representative_row=int(rep), ca_rmsd_to_representative=float(rmsd),
                          cluster_size=cluster_counts[int(rep)], topology_umap1=float(data["topology_x"][row]),
                          conformation_umap1=float(axes[0][representative_index[int(rep)]]),
                          independent_cycle_rank=independent_cycle_rank(record))
            writer.writerow(values)
    x = np.array([g["topology_umap1"] for g in groups])
    source = np.array([g["source"] for g in groups])
    y = np.array([g["conformation_umap1"] for g in groups])
    cycle_rank = np.array([g["independent_cycle_rank"] for g in groups], dtype=int)
    order = np.random.default_rng(0).permutation(len(groups))
    colors = [SOURCE_STYLE[s]["color"] for s in source[order]]
    fig, ax = plt.subplots(figsize=(10.5, 7), layout="constrained")
    minimum_cycle_rank = int(cycle_rank.min()) if len(cycle_rank) else 0
    maximum_cycle_rank = int(cycle_rank.max()) if len(cycle_rank) else 0
    cycle_cmap = plt.get_cmap("viridis", maximum_cycle_rank - minimum_cycle_rank + 1)
    cycle_norm = BoundaryNorm(np.arange(minimum_cycle_rank - .5, maximum_cycle_rank + 1.5, 1),
                              cycle_cmap.N)
    source_markers = {"natural": "o", "bondflow": "^"}
    mappable = None
    for source_name in SOURCE_STYLE:
        indices = np.array([i for i in order if source[i] == source_name], dtype=int)
        if not len(indices):
            continue
        mappable = ax.scatter(x[indices], y[indices], c=cycle_rank[indices], cmap=cycle_cmap,
                              norm=cycle_norm, marker=source_markers[source_name], s=20,
                              alpha=.72, linewidths=0, rasterized=True)
    ax.set(xlabel="Covalent topology · UMAP 1", ylabel="US-align conformation · UMAP 1")
    ax.set_title("Topology–conformation landscape after structural redundancy removal", fontweight="bold", pad=18)
    if mappable is not None:
        colorbar = fig.colorbar(mappable, ax=ax, pad=.02,
                                ticks=np.arange(minimum_cycle_rank, maximum_cycle_rank + 1))
        colorbar.set_label("Independent cycle rank (β1)")
    handles = [Line2D([], [], marker="o", linestyle="", color=s["color"], markersize=6,
                      label=f"{s['label']} · {int(np.sum(source == name)):,} combinations",
                      markerfacecolor="#777777", markeredgewidth=0)
               for name, s in SOURCE_STYLE.items()]
    for handle, name in zip(handles, SOURCE_STYLE):
        handle.set_marker(source_markers[name])
    ax.legend(handles=handles, fontsize=9, frameon=False)
    ax.grid(color="#E5E9EB", lw=.5); ax.set_axisbelow(True)
    fig.savefig(output / "topology_usalign_landscape.png", dpi=240)
    fig.savefig(output / "topology_usalign_landscape.pdf", dpi=240)
    fig.savefig(output / "topology_usalign_landscape_beta1.png", dpi=240)
    fig.savefig(output / "topology_usalign_landscape_beta1.pdf", dpi=240)
    plt.close(fig)
    fig, axs = plt.subplots(1, len(axes), figsize=(5.2 * len(axes), 5), layout="constrained")
    for seed, (ax, values) in enumerate(zip(np.atleast_1d(axs), axes)):
        group_y = np.array([values[representative_index[g["representative_row"]]] for g in groups])
        ax.scatter(x[order], group_y[order], c=colors, s=9, alpha=.5, linewidths=0, rasterized=True)
        ax.set(xlabel="Topology UMAP 1", ylabel="US-align conformation UMAP 1",
               title=f"Seed {seed} · 15-NN retention {retention[seed]:.1%}")
    fig.suptitle("Conformation-axis seed comparison · identical topology coordinates")
    fig.savefig(output / "usalign_seed_comparison.png", dpi=180); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    old_y = np.array([data["conformation_y"][g["row_index"]] for g in groups])
    for ax, values, title in zip(axs, (old_y, y), ("Previous 67D descriptor → UMAP 1", "US-align dissimilarity → UMAP 1")):
        ax.scatter(x[order], values[order], c=colors, s=10, alpha=.5, linewidths=0, rasterized=True)
        ax.set(xlabel="Topology UMAP 1", ylabel="Conformation UMAP 1", title=title)
    fig.suptitle("Same deduplicated combinations · independently fitted conformation axes")
    fig.savefig(output / "old_vs_usalign.png", dpi=200); plt.close(fig)
    return {name: int(np.sum(source == name)) for name in SOURCE_STYLE}


def export_regions(data, axes, output):
    """Exploratory labelled regions and actual retained member structures."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    plt = plot_style()
    groups = data["groups"]
    values = np.array([[g["topology_umap1"], g["conformation_umap1"]] for g in groups])
    scaled = StandardScaler().fit_transform(values)
    labels = KMeans(n_clusters=6, random_state=0, n_init=10).fit_predict(scaled)
    representatives = []
    exports = []
    fig, ax = plt.subplots(figsize=(10.5, 7), layout="constrained")
    for source, style in SOURCE_STYLE.items():
        ix = np.array([k for k, group in enumerate(groups) if group["source"] == source])
        ax.scatter(*values[ix].T, c=style["color"], s=12, alpha=.5, linewidths=0,
                   label=style["label"], rasterized=True)
    for region in range(6):
        members = np.flatnonzero(labels == region)
        center = scaled[members].mean(0)
        plot_center = values[members].mean(0)
        ax.text(*plot_center, f"R{region+1}", fontsize=12, fontweight="bold",
                bbox={"boxstyle": "round,pad=.2", "facecolor": "white", "alpha": .9, "edgecolor": "#888888"})
        for source in SOURCE_STYLE:
            candidates = [k for k in members if groups[k]["source"] == source]
            if not candidates:
                continue
            index = min(candidates, key=lambda k: float(np.linalg.norm(scaled[k] - center)))
            group = groups[index]; row = group["row_index"]; record = data["records"][row]
            representatives.append((region, row, source))
            exports.append({"region": region+1, "row_index": row, "source": source, "id": record["id"],
                            "target_id": record.get("target_id", ""), "sequence": record["sequence"],
                            "length": record["length"], "topology_type": record["topology_type"],
                            "independent_cycle_rank": group["independent_cycle_rank"],
                            "topology_umap1": group["topology_umap1"],
                            "conformation_umap1": group["conformation_umap1"],
                            "structure_path": record["structure_path"], "bonds": json.dumps(record["bonds"])})
            ax.scatter(*values[index], s=80, facecolors="none", edgecolors="#222222", linewidths=1)
    ax.set(xlabel="Topology UMAP 1", ylabel="US-align conformation UMAP 1",
           title="Exploratory regions and representative peptide structures")
    ax.legend(frameon=False); fig.savefig(output / "usalign_regions.png", dpi=220); plt.close(fig)
    with (output / "representative_structures.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(exports[0])); writer.writeheader(); writer.writerows(exports)
    write_representative_montage(data["records"], representatives, output)
    np.savez_compressed(output / "joint_region_labels.npz", region=labels+1,
                        row_index=np.array([g["row_index"] for g in groups]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[4] / "outputs/peptide_landscape_corrected_20261126"
    parser.add_argument("--cache-root", type=Path, default=default)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--usalign", type=Path,
                        help="US-align executable; required unless --replot is used")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--rmsd-threshold", type=float, default=.5)
    parser.add_argument("--pilot", type=int, default=0, help="Run only this many full-size batches, then stop")
    parser.add_argument("--replot", action="store_true",
                        help="Reuse saved US-align matrices and UMAP axes to regenerate figures")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.batch_size < 1 or args.rmsd_threshold <= 0 or args.pilot < 0:
        parser.error("Invalid worker, batch, threshold or pilot setting")
    if not args.replot and args.usalign is None:
        parser.error("--usalign is required unless --replot is used")
    output = args.output_dir or args.cache_root / "usalign_rmsd05"
    output.mkdir(parents=True, exist_ok=True)
    if args.usalign is not None:
        args.usalign = args.usalign.resolve()
    for subdir in ("ca_structures", "batches"):
        (output / subdir).mkdir(exist_ok=True)
    started = time.monotonic()
    data = load_inputs(args.cache_root, args.rmsd_threshold)
    if args.replot:
        axes_path = output / "usalign_umap_axes.npz"
        matrix_path = output / "usalign_matrices.npz"
        if not axes_path.is_file() or not matrix_path.is_file():
            parser.error(f"--replot requires {axes_path} and {matrix_path}")
        with np.load(axes_path) as saved_axes, np.load(matrix_path) as saved_matrix:
            if not np.array_equal(saved_axes["row_index"], data["representative_rows"]):
                raise ValueError("Saved UMAP rows do not match the current audited representatives")
            if not np.array_equal(saved_matrix["row_index"], data["representative_rows"]):
                raise ValueError("Saved US-align rows do not match the current audited representatives")
            axes = [saved_axes["axes"][:, index].copy() for index in range(saved_axes["axes"].shape[1])]
            distance = saved_matrix["distance"].copy()
        retention = [neighbor_retention(distance, axis) for axis in axes]
        counts = export_and_plot(data, axes, retention, output, args.rmsd_threshold)
        export_regions(data, axes, output)
        cycle_rank_counts = dict(sorted(Counter(
            int(group["independent_cycle_rank"]) for group in data["groups"]).items()))
        summary_path = output / "usalign_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text())
            summary.update({"independent_cycle_rank_counts": cycle_rank_counts,
                            "main_figure_encoding": "Point color is the residue-level independent cycle rank beta1 = E - V + C; marker shape is source."})
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"joint_combination_counts": counts,
                          "independent_cycle_rank_counts": cycle_rank_counts,
                          "replotted": True}, indent=2), flush=True)
        return
    for row in data["representative_rows"]:
        write_ca(output / "ca_structures" / f"row_{row}.pdb", data["coords"][row], data["records"][row]["sequence"])
    provenance = {"source_hashes": data["source_hashes"], "cache_sha256": data["cache_sha256"],
                  "binary_sha256": sha256(args.usalign),
                  "binary_version": subprocess.run([str(args.usalign), "-v"], capture_output=True, text=True).stdout.strip(),
                  "representative_rows": data["representative_rows"].tolist(),
                  "threshold": args.rmsd_threshold, "batch_size": args.batch_size,
                  "flags": "-dirpair -outfmt 2 -mol prot -mm 0; -mm 3 only when both representatives are head-to-tail closed; no fast, mirror or flexible fitting"}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())["signature"] != signature:
        raise ValueError("Output directory belongs to different inputs/parameters; choose a new --output-dir")
    manifest_path.write_text(json.dumps({"signature": signature, **provenance}, indent=2) + "\n")
    jobs = make_jobs(data, args.usalign, output, signature, args.batch_size)
    total = sum(len(job[-1]) for job in jobs)
    np.savez_compressed(output / "structural_clusters.npz", row_index=data["rows"],
                        representative_rows=data["representative_rows"], assigned_rows=data["assigned_rows"],
                        ca_rmsd_to_representative=data["member_rmsd"])
    print(f"Strict constrained chains={len(data['rows']):,}; structure representatives={len(data['representative_rows']):,}; "
          f"joint combinations={len(data['groups']):,}; US-align pairs={total:,}; batches={len(jobs):,}", flush=True)
    todo = jobs[:args.pilot] if args.pilot else jobs
    completed, cached = 0, 0
    start_align = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_batch, job) for job in todo]
        for future in as_completed(futures):
            result = future.result(); completed += result["n"]; cached += int(result["cached"])
            if completed % (args.batch_size * 50) == 0 or completed == sum(len(j[-1]) for j in todo):
                print(f"US-align completed {completed:,}/{sum(len(j[-1]) for j in todo):,} pairs; "
                      f"elapsed={time.monotonic()-start_align:.1f}s; cached batches={cached}", flush=True)
    if args.pilot:
        print(f"Pilot completed {completed:,} pairs in {time.monotonic()-start_align:.1f}s", flush=True)
        return
    distance, scores, coverage = assemble_matrices(data, jobs)
    np.savez_compressed(output / "usalign_matrices.npz", row_index=data["representative_rows"],
                        distance=distance, tm_normalized_by_row_length=scores,
                        aligned_residues=coverage)
    axes, retention = [], []
    for seed in (0, 1, 2):
        axis, keep = fit_axis(distance, seed); axes.append(axis); retention.append(keep)
        print(f"UMAP seed={seed}; 15-NN retention={keep:.3%}", flush=True)
    np.savez_compressed(output / "usalign_umap_axes.npz", row_index=data["representative_rows"],
                        axes=np.column_stack(axes))
    counts = export_and_plot(data, axes, retention, output, args.rmsd_threshold)
    export_regions(data, axes, output)
    cycle_rank_counts = Counter(int(group["independent_cycle_rank"]) for group in data["groups"])
    summary = {"n_input": len(data["rows"]), "n_structure_representatives": len(data["representative_rows"]),
               "source_input_counts": dict(Counter(data["records"][r]["source"] for r in data["rows"])),
               "joint_combination_counts": counts, "n_usalign_pairs": total,
               "independent_cycle_rank_counts": dict(sorted(cycle_rank_counts.items())),
               "main_figure_encoding": "Point color is the residue-level independent cycle rank beta1 = E - V + C; marker shape is source.",
               "clustering": "Greedy by original row order, equal-length full-chain proper-rotation RMSD strictly < threshold; no transitive chaining. Cyclic shifts only for two explicitly head-to-tail-closed members. Closest existing representative chosen.",
               "rmsd_threshold_A": args.rmsd_threshold,
               "maximum_member_rmsd_A": float(data["member_rmsd"].max()),
               "distance_definition": "1 - mean of US-align TM scores normalized by each full chain length. Pair is computed once and mirrored as symmetric dissimilarity; not guaranteed to be a mathematical metric.",
               "matrix_sha256": sha256(output / "usalign_matrices.npz"),
               "neighbors_retention_k15": retention,
               "previous_axis_retention_against_same_usalign_neighbors_k15": neighbor_retention(
                   distance, data["conformation_y"][data["representative_rows"]]),
               "representative_source_counts": dict(Counter(
                   data["records"][r]["source"] for r in data["representative_rows"])),
               "topology_coordinate": "Reused constrained topology UMAP from split-linear figure; no refit",
               "linear_panel": "Not included: new constrained-only US-align y is not the old pooled conformation coordinate",
               "joint_dedup": "One displayed point per source / typed topology signature / structural representative; all memberships exported",
               "structure_scope": "Only the 3130 audited constrained chains with standard observed residue names; no corpus rescan or new validity claims",
               "interpretation": "1D UMAP can still overlap distinct conformations; arbitrary spacing/order/direction and area are not a coverage statistic. Scores on short chains require coverage and length context.",
               "workers": args.workers, "seconds": time.monotonic()-started,
               "signature": signature,
               "packages": {name: importlib.metadata.version(name) for name in ("numpy", "umap-learn", "scikit-learn", "matplotlib")}}
    (output / "usalign_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
