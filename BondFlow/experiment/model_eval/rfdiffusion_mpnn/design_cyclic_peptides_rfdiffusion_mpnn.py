#!/usr/bin/env python3
"""
RFdiffusion + ProteinMPNN(LigandMPNN repo) baseline for cyclic peptide binder design.

Pipeline per benchmark target:
1) Infer ligand length from input complex PDB (shortest peptide/protein chain).
2) Run RFdiffusion binder design conditioned on benchmark complex.
   Hotspots are inferred on receptor chains by ligand contacts.
3) Run LigandMPNN in protein_mpnn mode on each RFdiffusion backbone.
4) Collect designed PDBs into:
      <out_root>/<benchmark_name>/
          design_001_seedXXXX.pdb
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from Bio.PDB import NeighborSearch, PDBParser, is_aa

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from BondFlow.experiment.model_eval.benchmark_gpu_pool import run_gpu_pool


@dataclass(frozen=True)
class CaseInfo:
    name: str
    pdb_path: Path
    ligand_chain: str
    ligand_length: int
    target_chains: Tuple[str, ...]
    target_chain_segments: Tuple[Tuple[str, Tuple[Tuple[int, int], ...]], ...]
    hotspot_tokens: Tuple[str, ...]


def _collect_input_pdbs(input_dir: Path, recursive: bool) -> List[Path]:
    if recursive:
        files = sorted([p for p in input_dir.rglob("*.pdb") if p.is_file()])
    else:
        files = sorted([p for p in input_dir.glob("*.pdb") if p.is_file()])
    return files


def _load_case_metadata(path):
    """Read {target_stem: {peptide_chain, receptor_chains}} overrides."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict) or any(not isinstance(case, dict) for case in metadata.values()):
        raise ValueError("Case chain metadata must map target stems to objects")
    return metadata


def _choose_ligand_chain(model, peptide_chain=None) -> Tuple[str, Dict[str, int]]:
    chain_lengths: Dict[str, int] = {}
    for chain in model:
        aa_len = sum(1 for res in chain if is_aa(res, standard=False))
        if aa_len > 0:
            chain_lengths[chain.id] = aa_len
    if len(chain_lengths) < 2:
        raise ValueError("Need at least 2 peptide/protein chains for binder design.")
    if peptide_chain is not None and peptide_chain not in chain_lengths:
        raise ValueError(f"Explicit peptide chain missing protein residues: {peptide_chain}")
    ligand_chain = peptide_chain if peptide_chain is not None else min(chain_lengths.items(), key=lambda x: x[1])[0]
    return ligand_chain, chain_lengths


def _heavy_atoms(residue) -> List:
    atoms = []
    for atom in residue.get_atoms():
        element = (atom.element or "").upper().strip()
        if element == "H":
            continue
        name = atom.get_name().upper()
        if name.startswith("H"):
            continue
        atoms.append(atom)
    return atoms


def _score_target_chains(model, ligand_chain_id: str, contact_dist: float) -> Tuple[Dict[str, float], Dict[str, Dict[int, float]]]:
    chain_map = {c.id: c for c in model.get_chains()}
    ligand_chain = chain_map[ligand_chain_id]
    ligand_atoms = []
    for res in ligand_chain:
        if is_aa(res, standard=False):
            ligand_atoms.extend(_heavy_atoms(res))
    if not ligand_atoms:
        raise ValueError(f"Ligand chain {ligand_chain_id} has no heavy atoms.")
    ns = NeighborSearch(ligand_atoms)

    chain_scores: Dict[str, float] = {}
    residue_scores: Dict[str, Dict[int, float]] = {}
    for chain_id, chain in chain_map.items():
        if chain_id == ligand_chain_id:
            continue
        per_res_score: Dict[int, float] = {}
        total = 0.0
        for res in chain:
            if not is_aa(res, standard=False):
                continue
            rid = int(res.id[1])
            score = 0.0
            for atom in _heavy_atoms(res):
                neighbors = ns.search(atom.coord, contact_dist, level="A")
                score += float(len(neighbors))
            if score > 0:
                per_res_score[rid] = per_res_score.get(rid, 0.0) + score
                total += score
        chain_scores[chain_id] = total
        residue_scores[chain_id] = per_res_score
    return chain_scores, residue_scores


def _select_target_chains(
    chain_scores: Dict[str, float],
    chain_lengths: Dict[str, int],
    ligand_chain: str,
    ratio: float,
    min_contacts: float,
    receptor_chains=None,
) -> List[str]:
    if receptor_chains is not None:
        if not isinstance(receptor_chains, (list, tuple)) or not receptor_chains:
            raise ValueError("Explicit receptor_chains must be a nonempty list of chain IDs")
        if len(set(receptor_chains)) != len(receptor_chains):
            raise ValueError("Explicit receptor chains contain duplicates")
        if ligand_chain in receptor_chains:
            raise ValueError("Peptide chain overlaps explicit receptor chains")
        missing = [chain for chain in receptor_chains if chain not in chain_lengths]
        if missing:
            raise ValueError(f"Explicit receptor chains missing protein residues: {missing}")
        return list(receptor_chains)
    non_ligand = [c for c in chain_scores.keys() if c != ligand_chain]
    if not non_ligand:
        raise ValueError("No receptor chains available.")
    max_score = max(chain_scores[c] for c in non_ligand)
    selected = [
        c for c in non_ligand
        if chain_scores[c] >= (max_score * ratio) and chain_scores[c] >= min_contacts
    ]
    if selected:
        return sorted(selected)
    if max_score > 0:
        best = max(non_ligand, key=lambda c: chain_scores[c])
    else:
        best = max(non_ligand, key=lambda c: chain_lengths.get(c, 0))
    return [best]


def _pick_hotspots(
    residue_scores: Dict[str, Dict[int, float]],
    target_chains: Sequence[str],
    max_total: int,
) -> List[str]:
    scored_all: List[Tuple[str, int, float]] = []
    for c in target_chains:
        for rid, score in residue_scores.get(c, {}).items():
            scored_all.append((c, int(rid), float(score)))
    scored_all.sort(key=lambda x: x[2], reverse=True)
    out = [f"{c}{rid}" for c, rid, _ in scored_all[: max_total]]
    return out


def _chain_contiguous_segments(model, chain_id: str) -> Tuple[Tuple[int, int], ...]:
    chain_map = {c.id: c for c in model.get_chains()}
    if chain_id not in chain_map:
        raise ValueError(f"Chain {chain_id} not found in model.")
    ids: List[int] = []
    for res in chain_map[chain_id]:
        if is_aa(res, standard=False):
            ids.append(int(res.id[1]))
    if not ids:
        raise ValueError(f"Chain {chain_id} has no peptide/protein residues.")
    ids = sorted(set(ids))
    segs: List[Tuple[int, int]] = []
    s = ids[0]
    prev = ids[0]
    for x in ids[1:]:
        if x == prev + 1:
            prev = x
            continue
        segs.append((int(s), int(prev)))
        s = x
        prev = x
    segs.append((int(s), int(prev)))
    return tuple(segs)


def _build_contig_for_binder(target_chain_segments: Sequence[Tuple[str, Tuple[Tuple[int, int], ...]]], ligand_length: int) -> str:
    # RFdiffusion binder style in docs:
    #   [<receptor segments>/0 <binder_len-range>]
    # Important: there is a SPACE after "/0", not another slash.
    receptor_parts: List[str] = []
    for c, segs in target_chain_segments:
        for r0, r1 in segs:
            receptor_parts.append(f"{c}{r0}-{r1}")
    receptor_str = "/".join(receptor_parts)
    contig = f"{receptor_str}/0 {ligand_length}-{ligand_length}"
    return f"[{contig}]"


def _extract_case_info(pdb_path: Path, chain_select_ratio: float, hotspot_max_total: int, contact_dist: float, case_metadata=None) -> CaseInfo:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    model = structure[0]
    metadata = case_metadata or {}
    ligand_chain, chain_lengths = _choose_ligand_chain(model, peptide_chain=metadata.get("peptide_chain"))
    ligand_length = int(chain_lengths[ligand_chain])
    chain_scores, residue_scores = _score_target_chains(model, ligand_chain, contact_dist=contact_dist)
    target_chains = _select_target_chains(
        chain_scores=chain_scores,
        chain_lengths=chain_lengths,
        ligand_chain=ligand_chain,
        ratio=chain_select_ratio,
        min_contacts=1.0,
        receptor_chains=metadata.get("receptor_chains"),
    )
    # RFdiffusion binder contig parsing is fragile for mixed-chain fragmented receptor
    # blocks. Restrict heuristic selection to the top contact receptor chain;
    # explicit benchmark receptor chains must all remain in contigs/hotspots.
    if len(target_chains) > 1 and metadata.get("receptor_chains") is None:
        best_chain = max(target_chains, key=lambda c: chain_scores.get(c, 0.0))
        target_chains = [best_chain]
    hotspots = _pick_hotspots(residue_scores, target_chains, max_total=hotspot_max_total)
    target_chain_segments = tuple((c, _chain_contiguous_segments(model, c)) for c in target_chains)
    return CaseInfo(
        name=pdb_path.stem,
        pdb_path=pdb_path,
        ligand_chain=ligand_chain,
        ligand_length=ligand_length,
        target_chains=tuple(target_chains),
        target_chain_segments=target_chain_segments,
        hotspot_tokens=tuple(hotspots),
    )


def _build_cases(input_dir: Path, recursive: bool, chain_select_ratio: float, hotspot_max_total: int, contact_dist: float, case_metadata=None) -> List[CaseInfo]:
    files = _collect_input_pdbs(input_dir, recursive=recursive)
    if not files:
        raise FileNotFoundError(f"No .pdb files found under: {input_dir}")
    out: List[CaseInfo] = []
    metadata = _load_case_metadata(case_metadata)
    for p in files:
        out.append(_extract_case_info(p, chain_select_ratio, hotspot_max_total, contact_dist, metadata.get(p.stem)))
    return out


def _run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> None:
    print(f"[CMD] {' '.join(shlex.quote(x) for x in cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _find_rfdiff_outputs(rf_case_dir: Path, case_name: str) -> List[Path]:
    # RFdiffusion typically writes: <prefix>_0.pdb, <prefix>_1.pdb, ...
    pattern = f"{case_name}_*.pdb"
    return sorted([p for p in rf_case_dir.glob(pattern) if p.is_file()])


def _collect_mpnn_designed_pdbs(mpnn_out_dir: Path, prefer_packed: bool) -> List[Path]:
    packed_dir = mpnn_out_dir / "packed"
    backbones_dir = mpnn_out_dir / "backbones"
    packed = sorted([p for p in packed_dir.glob("*.pdb") if p.is_file()]) if packed_dir.is_dir() else []
    backbones = sorted([p for p in backbones_dir.glob("*.pdb") if p.is_file()]) if backbones_dir.is_dir() else []

    if prefer_packed and packed:
        return packed
    if backbones:
        return backbones
    return packed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run RFdiffusion + ProteinMPNN baseline and export BondFlow-compatible artifacts."
    )
    p.add_argument("--input_dir", type=str, required=True, help="Benchmark complex PDB directory.")
    p.add_argument("--out_root", type=str, required=True, help="Output root.")
    p.add_argument("--rfdiff_repo", type=str, default="/home/public/RFdiffusion", help="RFdiffusion repo path.")
    p.add_argument("--ligandmpnn_repo", type=str, default="/home/public/LigandMPNN", help="LigandMPNN repo path.")
    p.add_argument("--rfdiff_env", type=str, default="rfdiff_env", help="Conda env for RFdiffusion.")
    p.add_argument("--mpnn_env", type=str, default="ligandmpnn_env", help="Conda env for LigandMPNN.")
    p.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU ids, e.g. 0,1,2,3.")
    p.add_argument("--num_designs_per_target", type=int, default=8, help="Designs per benchmark target.")
    p.add_argument("--mpnn_batch_size", type=int, default=1, help="LigandMPNN batch size.")
    p.add_argument("--mpnn_number_of_batches", type=int, default=1, help="LigandMPNN number_of_batches per backbone.")
    p.add_argument(
        "--mpnn_pack_side_chains",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run LigandMPNN sidechain packing and prefer packed outputs. Default: true.",
    )
    p.add_argument(
        "--mpnn_packs_per_design",
        type=int,
        default=1,
        help="LigandMPNN --number_of_packs_per_design when sidechain packing is enabled.",
    )
    p.add_argument(
        "--mpnn_checkpoint_path_sc",
        type=str,
        default=None,
        help="Optional LigandMPNN --checkpoint_path_sc.",
    )
    p.add_argument(
        "--mpnn_pack_with_ligand_context",
        type=int,
        default=0,
        help="LigandMPNN --pack_with_ligand_context (0/1), default 0 for protein_mpnn baseline.",
    )
    p.add_argument("--seed", type=int, default=2026, help="Global seed.")
    p.add_argument("--recursive_input", action="store_true", help="Recursively find .pdb files under input_dir.")
    p.add_argument("--diffuser_T", type=int, default=50, help="RFdiffusion diffuser.T.")
    p.add_argument("--rf_config_name", type=str, default="base", help="RFdiffusion --config-name value.")
    p.add_argument("--rf_ckpt_override_path", type=str, default=None, help="Optional RF checkpoint override path.")
    p.add_argument(
        "--rf-cyclic",
        dest="rf_cyclic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable RFpeptides macrocycle mode (inference.cyclic=True). Default: true.",
    )
    p.add_argument(
        "--rf-cyc-chains",
        dest="rf_cyc_chains",
        type=str,
        default="a",
        help="RFdiffusion inference.cyc_chains string, e.g. 'a'.",
    )
    p.add_argument("--chain_select_ratio", type=float, default=0.25, help="Receptor chain selection ratio vs max contact score.")
    p.add_argument("--hotspot_max_total", type=int, default=6, help="Max hotspot residues per case.")
    p.add_argument("--contact_dist", type=float, default=5.0, help="Heavy-atom contact cutoff (A) for hotspot scoring.")
    p.add_argument(
        "--max_parallel_cases",
        type=int,
        default=None,
        help="Max number of benchmark cases to run in parallel (default: number of GPUs).",
    )
    p.add_argument("--skip_existing", action="store_true", help="Skip case if output folder already has enough designs.")
    p.add_argument("--case_metadata", "--case-metadata", help="JSON mapping target stems to explicit peptide/receptor chains")
    return p.parse_args()


def design_jobs(cases: Sequence[CaseInfo], num_designs: int):
    if type(num_designs) is not int or num_designs < 1:
        raise ValueError('num_designs_per_target must be a positive integer')
    return [(case_idx, case, design_index)
            for design_index in range(num_designs)
            for case_idx, case in enumerate(cases)]


def _run_single_case(case: CaseInfo, case_idx: int, design_index: int,
                     gpu: str, args: argparse.Namespace) -> Dict[str, str]:
    case_out_dir = Path(args.out_root).resolve() / case.name
    case_out_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed + case_idx * 1000 + design_index
    output_path = case_out_dir / f"design_{design_index + 1:03d}_seed{seed}.pdb"
    if args.skip_existing and output_path.is_file():
        print(f"[SKIP] {case.name} design={design_index:03d}: existing {output_path.name}")
        return {'pdb_id': case.name, 'design_index': str(design_index), 'seed': str(seed),
                'output_pdb': str(output_path), 'status': 'ok', 'error': ''}

    print("=" * 80)
    print(
        f"[CASE] {case.name} | ligand_chain={case.ligand_chain} | "
        f"ligand_len={case.ligand_length} | target_chains={','.join(case.target_chains)} "
        f"| hotspots={','.join(case.hotspot_tokens) if case.hotspot_tokens else '<none>'} | gpu={gpu}"
    )

    rfdiff_repo = Path(args.rfdiff_repo).resolve()
    ligandmpnn_repo = Path(args.ligandmpnn_repo).resolve()

    with tempfile.TemporaryDirectory(prefix=f"rfdiff_mpnn_{case.name}_") as tmpdir:
        tmp = Path(tmpdir)
        rf_case_dir = tmp / "rf"
        mpnn_root = tmp / "mpnn"
        rf_case_dir.mkdir(parents=True, exist_ok=True)
        mpnn_root.mkdir(parents=True, exist_ok=True)

        rf_prefix = rf_case_dir / case.name
        rf_seed = seed
        contig = _build_contig_for_binder(case.target_chain_segments, case.ligand_length)
        rf_cmd = [
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            args.rfdiff_env,
            "python",
            str(rfdiff_repo / "scripts" / "run_inference.py"),
            "--config-name",
            str(args.rf_config_name),
            f"inference.input_pdb={str(case.pdb_path)}",
            f"contigmap.contigs={contig}",
            f"inference.output_prefix={str(rf_prefix)}",
            "inference.num_designs=1",
            f"inference.deterministic=True",
            f"inference.final_step=1",
            f"diffuser.T={args.diffuser_T}",
            # RFdiffusion's deterministic loop seeds RNGs with the design index;
            # inference.seed is ignored. Fresh per-task folders otherwise all use 0.
            f"inference.design_startnum={rf_seed}",
        ]
        if args.rf_cyclic:
            rf_cmd.append("inference.cyclic=True")
            rf_cmd.append(f"inference.cyc_chains={args.rf_cyc_chains}")
        if case.hotspot_tokens:
            rf_cmd.append("ppi.hotspot_res=[" + ",".join(case.hotspot_tokens) + "]")
        if args.rf_ckpt_override_path:
            rf_cmd.append(f"inference.ckpt_override_path={args.rf_ckpt_override_path}")
        env_rf = os.environ.copy()
        env_rf["CUDA_VISIBLE_DEVICES"] = gpu
        _run_cmd(rf_cmd, cwd=rfdiff_repo, env=env_rf)

        rf_pdbs = _find_rfdiff_outputs(rf_case_dir, case.name)
        if not rf_pdbs:
            raise RuntimeError(f"No RFdiffusion outputs found for case={case.name} under {rf_case_dir}")

        design_counter = 0
        for rf_i, rf_pdb in enumerate(rf_pdbs):
            if design_counter >= 1:
                break
            mpnn_out = mpnn_root / f"{rf_pdb.stem}_mpnn"
            mpnn_seed = rf_seed + rf_i

            mpnn_cmd = [
                "conda",
                "run",
                "--no-capture-output",
                "-n",
                args.mpnn_env,
                "python",
                str(ligandmpnn_repo / "run.py"),
                "--model_type",
                "protein_mpnn",
                "--seed",
                str(mpnn_seed),
                "--pdb_path",
                str(rf_pdb),
                "--out_folder",
                str(mpnn_out),
                "--batch_size",
                str(args.mpnn_batch_size),
                "--number_of_batches",
                str(args.mpnn_number_of_batches),
            ]
            if args.mpnn_pack_side_chains:
                mpnn_cmd.extend(
                    [
                        "--pack_side_chains",
                        "1",
                        "--number_of_packs_per_design",
                        str(args.mpnn_packs_per_design),
                        "--pack_with_ligand_context",
                        str(args.mpnn_pack_with_ligand_context),
                    ]
                )
                if args.mpnn_checkpoint_path_sc:
                    mpnn_cmd.extend(["--checkpoint_path_sc", str(args.mpnn_checkpoint_path_sc)])
            env_mpnn = os.environ.copy()
            env_mpnn["CUDA_VISIBLE_DEVICES"] = gpu
            _run_cmd(mpnn_cmd, cwd=ligandmpnn_repo, env=env_mpnn)

            designed_pdbs = _collect_mpnn_designed_pdbs(
                mpnn_out_dir=mpnn_out,
                prefer_packed=bool(args.mpnn_pack_side_chains),
            )
            for dpdb in designed_pdbs:
                if design_counter >= 1:
                    break
                design_counter += 1
                shutil.copy2(dpdb, output_path)

        if design_counter == 0:
            raise RuntimeError(f"No ProteinMPNN-designed structure produced for case={case.name} design={design_index}")
        print(f"[DONE] {case.name} design={design_index:03d}: exported {output_path}")
        return {'pdb_id': case.name, 'design_index': str(design_index), 'seed': str(seed),
                'output_pdb': str(output_path), 'status': 'ok', 'error': ''}


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    input_dir = Path(args.input_dir).resolve()
    out_root = Path(args.out_root).resolve()
    rfdiff_repo = Path(args.rfdiff_repo).resolve()
    ligandmpnn_repo = Path(args.ligandmpnn_repo).resolve()

    if not input_dir.is_dir():
        raise NotADirectoryError(f"input_dir is not a directory: {input_dir}")
    if not rfdiff_repo.is_dir():
        raise NotADirectoryError(f"rfdiff_repo is not a directory: {rfdiff_repo}")
    if not ligandmpnn_repo.is_dir():
        raise NotADirectoryError(f"ligandmpnn_repo is not a directory: {ligandmpnn_repo}")

    gpu_ids = [x.strip() for x in args.gpus.split(",") if x.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must not be empty")

    cases = _build_cases(
        input_dir=input_dir,
        recursive=bool(args.recursive_input),
        chain_select_ratio=float(args.chain_select_ratio),
        hotspot_max_total=int(args.hotspot_max_total),
        contact_dist=float(args.contact_dist),
        case_metadata=args.case_metadata,
    )
    print(f"[INFO] Cases found: {len(cases)}")

    out_root.mkdir(parents=True, exist_ok=True)

    max_parallel_designs = args.max_parallel_cases if args.max_parallel_cases is not None else len(gpu_ids)
    max_parallel_designs = max(1, min(int(max_parallel_designs), len(gpu_ids)))
    print(f"[INFO] Parallel single-design workers: {max_parallel_designs} (GPUs={','.join(gpu_ids)})")
    selected_gpus = gpu_ids[:max_parallel_designs]

    def run_case(job, gpu_id):
        case_idx, case, design_index = job
        return _run_single_case(case, case_idx, design_index, gpu_id, args)

    outcomes = run_gpu_pool(design_jobs(cases, args.num_designs_per_target), selected_gpus, run_case)
    summary_rows = []
    failures: List[Tuple[str, str]] = []
    for outcome in outcomes:
        if outcome.error:
            case_idx, case, design_index = outcome.job
            seed = args.seed + case_idx * 1000 + design_index
            failure = {'pdb_id': case.name, 'design_index': str(design_index), 'seed': str(seed),
                       'output_pdb': '', 'status': 'failed', 'error': str(outcome.error)}
            failures.append((case.name, str(outcome.error)))
            summary_rows.append({**failure, 'runtime_sec': f'{outcome.elapsed_seconds:.4f}'})
            print(f"[ERROR] Design failed: {case.name}#{design_index:03d} | {outcome.error}")
        else:
            summary_rows.append({**outcome.result, 'runtime_sec': f'{outcome.elapsed_seconds:.4f}'})
            print(f"[INFO] Completed design={outcome.result['pdb_id']}#{outcome.result['design_index']}")
    if failures:
        fail_names = ",".join(name for name, _ in failures)
        print(f"[WARN] Failed design tasks: {len(failures)} ({fail_names}). Continue with completed outputs.")

    with (out_root / "_design_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ['pdb_id', 'design_index', 'seed', 'output_pdb', 'status', 'runtime_sec', 'error']
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("[ALL DONE] RFdiffusion+ProteinMPNN baseline generation completed.")


if __name__ == "__main__":
    main()

