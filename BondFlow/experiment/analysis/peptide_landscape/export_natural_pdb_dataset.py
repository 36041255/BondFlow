"""Export the filtered PDB-derived natural-peptide subset as a self-contained dataset."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil

import numpy as np


def _copy_one(source_destination):
    source, destination = source_destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination.stat().st_size


def export(input_root, output_root, workers=32):
    input_root = Path(input_root).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    structures_root = output_root / "structures"
    structures_root.mkdir()

    records_path = input_root / "topology_structure_axes_records.jsonl"
    feature_path = input_root / "topology_structure_axes_features.npz"
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    natural = [record for record in records if record.get("source") == "natural"]
    if len(natural) != 13930:
        raise ValueError(f"Expected 13,930 filtered natural records, found {len(natural)}")

    source_paths = []
    for record in natural:
        source = Path(record["structure_path"]).resolve()
        if not source.is_file() or source.parent != Path("/data/xjt/BondFlow/ALL_MMCIF/ASSEMBLY_ALL_DATASET"):
            raise ValueError(f"Unexpected or missing PDB source path: {source}")
        source_paths.append(source)
    unique_paths = sorted(set(source_paths))
    if len(unique_paths) != 9438:
        raise ValueError(f"Expected 9,438 unique PDB files, found {len(unique_paths)}")

    destinations = {source: structures_root / source.name for source in unique_paths}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = [pool.submit(_copy_one, (source, destinations[source])) for source in unique_paths]
        copied_bytes = 0
        for future in as_completed(futures):
            copied_bytes += future.result()

    with np.load(feature_path) as features:
        ids = features["ids"].astype(str)
        natural_ids = [record["id"] for record in natural]
        index_by_id = {value: index for index, value in enumerate(ids)}
        try:
            row_indices = np.asarray([index_by_id[value] for value in natural_ids], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"Natural record missing from feature cache: {error.args[0]}") from error
        np.savez_compressed(
            output_root / "topology_structure_features.npz",
            ids=ids[row_indices],
            original_row_index=row_indices,
            topology_features=features["topology_features"][row_indices],
            conformation_features=features["conformation_features"][row_indices],
            axes=features["axes"][row_indices],
        )

    manifest_path = output_root / "manifest.jsonl"
    with manifest_path.open("w") as handle:
        for record, source in zip(natural, source_paths):
            exported = dict(record)
            exported["source_structure_path"] = str(source)
            exported["structure_path"] = str(Path("structures") / source.name)
            handle.write(json.dumps(exported, ensure_ascii=True, allow_nan=False) + "\n")

    summary = {
        "dataset_name": "PDB-derived natural peptide chains",
        "n_records": len(natural),
        "n_unique_mmcif_files": len(unique_paths),
        "copied_bytes": copied_bytes,
        "source_root": str(Path("/data/xjt/BondFlow/ALL_MMCIF/ASSEMBLY_ALL_DATASET")),
        "input_cache": str(input_root),
        "selection": {
            "chain_source": "mmCIF _entity_poly polypeptide entities and their chains",
            "length_min": 4,
            "length_max": 60,
            "standard_amino_acid_fraction_min": 1.0,
            "validity": "known topology, complete contiguous C-alpha/backbone geometry, all declared bonds geometrically valid, and chemically valid endpoints",
            "deduplication": "the exported 13,930 rows are the corrected valid natural records; no additional sequence/topology/structure deduplication is applied here",
        },
        "files": {
            "manifest": "manifest.jsonl",
            "features": "topology_structure_features.npz",
            "structures": "structures/",
        },
    }
    (output_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output_root / "README.md").write_text(
        "# PDB-derived natural peptide dataset\n\n"
        "This directory contains the 13,930 natural-source peptide chains used in the corrected BondFlow landscape. "
        "The term natural here means PDB-derived reference chain; it does not certify biosynthetic origin.\n\n"
        "Each row in `manifest.jsonl` is one peptide chain. The corresponding original mmCIF files are in `structures/`; "
        "multiple chains can reference the same file. `topology_structure_features.npz` contains the cached 209D topology "
        "and 67D C-alpha feature blocks and the two original axes in the same row order as the manifest. See `dataset_summary.json` "
        "for the exact selection rules.\n"
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path,
                        default=Path("/home/xjt/BondFlow/outputs/peptide_landscape_corrected_20261126"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("/data/xjt/BondFlow/peptide_fromPDB_20261202"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    print(json.dumps(export(args.input_root, args.output_root, args.workers), indent=2))


if __name__ == "__main__":
    main()
