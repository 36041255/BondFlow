#!/usr/bin/env python3
"""
Keep only the first MODEL block from multi-model PDB files.

Rule:
- if "MODEL" and "ENDMDL" exist: keep lines from the first MODEL to the first ENDMDL (inclusive),
  then append "END".
- otherwise: keep original content unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple


def _collect_pdb_files(input_path: Path, recursive: bool) -> List[Path]:
    p = input_path.resolve()
    if p.is_file():
        if p.suffix.lower() != ".pdb":
            raise ValueError(f"Input file is not a .pdb file: {p}")
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {p}")
    if recursive:
        return sorted(p.rglob("*.pdb"))
    return sorted(p.glob("*.pdb"))


def _extract_first_model(lines: List[str]) -> Tuple[List[str], bool]:
    model_start = None
    endmdl = None
    for i, line in enumerate(lines):
        tag = line[:6].strip().upper()
        if model_start is None and tag == "MODEL":
            model_start = i
            continue
        if model_start is not None and tag == "ENDMDL":
            endmdl = i
            break

    if model_start is None or endmdl is None:
        return lines, False

    out = lines[model_start : endmdl + 1]
    if not out or out[-1].strip().upper() != "END":
        out.append("END\n")
    return out, True


def _write_output(input_file: Path, out_file: Path) -> bool:
    text = input_file.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines(keepends=True)
    trimmed, changed = _extract_first_model(lines)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("".join(trimmed), encoding="utf-8")
    return changed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract only MODEL 1 ... first ENDMDL from PDB files."
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Input .pdb file or directory containing .pdb files.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search for .pdb files when input is a directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output root directory. If unset, use in-place mode.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_model1",
        help="Suffix added to filename when not writing in-place and output_dir is unset.",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Overwrite source files in-place.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path).resolve()
    files = _collect_pdb_files(input_path, recursive=bool(args.recursive))
    if not files:
        raise FileNotFoundError(f"No .pdb files found under: {input_path}")

    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    n_changed = 0
    n_total = len(files)

    for src in files:
        if args.inplace:
            dst = src
        elif output_dir is not None:
            if input_path.is_dir():
                rel = src.relative_to(input_path)
                dst = output_dir / rel
            else:
                dst = output_dir / src.name
        else:
            dst = src.with_name(f"{src.stem}{args.suffix}{src.suffix}")

        changed = _write_output(src, dst)
        if changed:
            n_changed += 1

    print(f"Processed files: {n_total}")
    print(f"Trimmed to first MODEL: {n_changed}")
    print(f"Unchanged (no MODEL/ENDMDL): {n_total - n_changed}")


if __name__ == "__main__":
    main()

