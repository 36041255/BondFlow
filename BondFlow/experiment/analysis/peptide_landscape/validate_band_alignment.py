"""Supplement the band audit using sequence-independent TM-align correspondence.

Run after audit_conformation_bands. This addresses the limitation that ordered
whole-chain RMSD also measures changes in residue correspondence. The random
sample is stratified by source pair, with far-y controls matched in length and
source pair. No universal protein TM-score threshold is applied to short peptides.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import importlib.metadata
import json
import multiprocessing
from pathlib import Path

import numpy as np

from BondFlow.experiment.analysis.peptide_landscape.audit_conformation_bands import render_examples, summary_stats
from BondFlow.experiment.analysis.peptide_landscape.split_linear import load_cache, sha256


def align_pair(job):
    from tmtools import tm_align

    index, ca, cb, sa, sb, cyclic = job
    best = None
    for shift in range(len(cb) if cyclic else 1):
        mobile = np.ascontiguousarray(np.roll(cb, shift, axis=0), dtype=np.float64)
        sequence = "".join(np.roll(list(sb), shift))
        result = tm_align(np.ascontiguousarray(ca, dtype=np.float64), mobile, sa, sequence)
        score = float(min(result.tm_norm_chain1, result.tm_norm_chain2))
        aligned = sum(a != "-" and b != "-" for a, b in zip(result.seqxA, result.seqyA))
        values = {"pair_index": index, "tm_score": score,
                  "aligned_rmsd": float(result.rmsd), "aligned_residues": aligned,
                  "aligned_fraction": aligned / len(ca), "best_shift": shift}
        if best is None or (score, aligned) > (best["tm_score"], best["aligned_residues"]):
            best = values
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[4] / "outputs/peptide_landscape_corrected_20261126"
    parser.add_argument("--cache-root", type=Path, default=default)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--samples-per-source-pair", type=int, default=200)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.samples_per_source_pair < 1:
        parser.error("workers and samples-per-source-pair must be positive")
    root, output = args.cache_root, args.cache_root / "conformation_band_audit"
    records = [json.loads(line) for line in (root / "topology_structure_axes_records.jsonl").open()]
    summary = json.loads((output / "audit_summary.json").read_text())
    for filename, digest in summary["cache_sha256"].items():
        if sha256(root / filename) != digest:
            raise ValueError(f"Source cache changed: {filename}")
    with np.load(output / "constrained_ca_coordinates.npz") as a:
        coords = {int(i): a["coordinates"][start:stop].copy()
                  for i, start, stop in zip(a["row_index"], a["offsets"][:-1], a["offsets"][1:])}
    with np.load(output / "all_equal_length_pair_metrics.npz") as a:
        pairs = {key: a[key].copy() for key in a.files}
    ri, rj = pairs["row_i"], pairs["row_j"]
    group = np.array(["/".join(sorted((records[i]["source"], records[j]["source"]))) for i, j in zip(ri, rj)])
    tolerance = summary["y_tolerance"]
    eligible = pairs["strict_standard_pair"] & (pairs["length"] >= 5)
    rng = np.random.default_rng(20261130)
    selected = []
    for name in sorted(set(group)):
        close = np.flatnonzero(eligible & (group == name) & (pairs["delta_y"] <= tolerance))
        sample = rng.choice(close, min(len(close), args.samples_per_source_pair), replace=False)
        for index in sample:
            selected.append((int(index), "random_close_y", name))
            far = np.flatnonzero(eligible & (group == name) & (pairs["length"] == pairs["length"][index])
                                 & (pairs["delta_y"] > tolerance))
            if len(far):
                selected.append((int(rng.choice(far)), "matched_length_far_y", name))
    examples = json.loads((output / "examples.json").read_text())
    selected += [(e["pair_index"], "illustrative_example", group[e["pair_index"]]) for e in examples]
    jobs = []
    for index in sorted(set(v[0] for v in selected)):
        i, j = int(ri[index]), int(rj[index])
        a, b = records[i], records[j]
        cyclic = all(any(bond["type"] == "head_tail" for bond in r["bonds"]) for r in (a, b))
        jobs.append((index, coords[i], coords[j], a["sequence"], b["sequence"], cyclic))
    print(f"TM-align: {len(jobs)} unique pairs, {args.workers} workers; cyclic shifts where applicable", flush=True)
    metrics = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(align_pair, job) for job in jobs]
        for future in as_completed(futures):
            values = future.result()
            metrics[values["pair_index"]] = values
    fields = ["section", "source_pair", "pair_index", "row_i", "row_j", "length", "delta_y",
              "ordered_ca_rmsd", "tm_score", "aligned_rmsd", "aligned_residues", "aligned_fraction", "best_shift"]
    rows = []
    for index, section, name in selected:
        row = {"section": section, "source_pair": str(name), **metrics[index],
               "row_i": int(ri[index]), "row_j": int(rj[index]), "length": int(pairs["length"][index]),
               "delta_y": float(pairs["delta_y"][index]), "ordered_ca_rmsd": float(pairs["ca_rmsd"][index])}
        rows.append(row)
    with (output / "tm_align_validation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    stats = {}
    for section in ("random_close_y", "matched_length_far_y"):
        for name in sorted(set(group)):
            chosen = [r for r in rows if r["section"] == section and r["source_pair"] == name]
            stats[f"{section}:{name}"] = {key: summary_stats([r[key] for r in chosen]) for key in
                                        ("tm_score", "aligned_rmsd", "aligned_fraction", "ordered_ca_rmsd")}
    result = {
        "selection": f"seed=20261130; up to {args.samples_per_source_pair} random close-y pairs per source pair; each far-y control sampled with replacement at the same length and source pair; no 4-residue cases",
        "n_unique_pairs": len(jobs), "n_comparisons_with_repeated_controls": len(rows),
        "tmtools_version": importlib.metadata.version("tmtools"), "workers": args.workers,
        "source_sample_size_requested": args.samples_per_source_pair, "statistics": stats,
        "examples": [{**e, "tm_alignment": metrics[e["pair_index"]]} for e in examples],
        "interpretation": "TM-align optimizes structural correspondence and can align a subset. Always interpret TM-score together with aligned fraction and length; no universal short-peptide fold threshold is assumed.",
        "inputs_sha256": {filename: sha256(output / filename) for filename in
                          ("constrained_ca_coordinates.npz", "all_equal_length_pair_metrics.npz", "audit_summary.json")},
    }
    (output / "tm_align_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    data = load_cache(root, root / "umap_separate_axes/axes_n30_seed0.npz")
    render_examples(data, pairs, result["examples"], coords, output)
    if len(result["examples"]) >= 4:
        render_examples(data, pairs, [result["examples"][i] for i in (0, 1, 3)],
                        coords, output, stem="same_y_three_examples")
    print(json.dumps({"n_unique_pairs": len(jobs), "statistics": stats}, indent=2), flush=True)


if __name__ == "__main__":
    main()
