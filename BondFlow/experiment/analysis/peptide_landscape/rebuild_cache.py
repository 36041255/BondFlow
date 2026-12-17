"""Rebuild peptide axis caches with correct mmCIF label/auth chain mapping."""

import argparse
import json
from pathlib import Path
import time

from .landscape import (deduplicate_records, filter_axis_records, scan_cif_root,
                        write_jsonl, write_separate_axis_landscape)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--natural-root", type=Path,
                        default=Path("/data/xjt/BondFlow/ALL_MMCIF/ASSEMBLY_ALL_DATASET"))
    parser.add_argument("--saved-root", type=Path, required=True,
                        help="Existing records.jsonl provides the original BondFlow cohort")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--max-files", type=int)
    args = parser.parse_args(argv)
    if args.output_root.resolve() == args.saved_root.resolve():
        parser.error("Use a new output-root to preserve historical artifacts")
    start = time.monotonic()
    natural, errors = scan_cif_root(args.natural_root, workers=args.workers,
                                    min_length=4, max_length=60, min_standard_fraction=1.0,
                                    max_files=args.max_files, progress=True)
    raw_natural_count = len(natural)
    natural = deduplicate_records(natural)
    generated = [json.loads(line) for line in (args.saved_root / "records.jsonl").open()
                 if line.strip()]
    generated = [record for record in generated if record.get("source") == "bondflow"]
    records = natural + generated
    selected, counts = filter_axis_records(records)
    if any(record.get("coordinates_n") != record["length"] for record in selected
           if record.get("source") == "natural"):
        raise ValueError("A valid natural chain has a C-alpha/sequence length mismatch")
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, args.output_root / "records.jsonl")
    write_jsonl(records, args.output_root / "records_with_embedding.jsonl")
    write_jsonl(errors, args.output_root / "scan_errors.jsonl")
    axis_summary = write_separate_axis_landscape(selected, args.output_root, workers=args.workers)
    summary = {**counts, **axis_summary, "raw_natural_candidate_chains": raw_natural_count,
               "geometry_extraction_version": 2, "natural_chain_id_namespace": "label_asym_id",
               "geometry_mapping": "Gemmi residue.subchain and label_seq; sequence-ordered C-alpha sites",
               "natural_root": str(args.natural_root.resolve()), "saved_root": str(args.saved_root.resolve()),
               "max_files": args.max_files, "workers": args.workers, "n_scan_errors": len(errors),
               "sample_budget_or_length_matching": False, "seconds": time.monotonic() - start}
    (args.output_root / "topology_structure_axes_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
