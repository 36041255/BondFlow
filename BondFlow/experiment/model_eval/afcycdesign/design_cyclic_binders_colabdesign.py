#!/usr/bin/env python3
"""
Design cyclic peptide binders for benchmark complexes using ColabDesign AfDesign.

Pipeline:
1) parse each complex PDB and pick the shortest peptide/protein chain as ligand;
2) infer receptor chains and hotspot residues around ligand contacts;
3) run AfDesign binder protocol with binder_len = ligand length;
4) enforce cyclic binder topology via cyclic residue-index offset;
5) run multi-GPU parallel workers (one process per GPU) across design tasks.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from Bio import PDB
from Bio.PDB import NeighborSearch
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_TASK_QUEUE = None
_GPU_QUEUE = None
_WORKER_ID = None
_GPU_ID = None


@dataclass(frozen=True)
class CaseInfo:
    pdb_id: str
    pdb_path: str
    ligand_chain: str
    ligand_length: int
    target_chains: Tuple[str, ...]
    hotspot_tokens: Tuple[str, ...]


@dataclass(frozen=True)
class DesignTask:
    pdb_id: str
    pdb_path: str
    ligand_chain: str
    ligand_length: int
    target_chains: Tuple[str, ...]
    hotspot_tokens: Tuple[str, ...]
    design_index: int
    seed: int


def _is_peptide_residue(residue: PDB.Residue.Residue) -> bool:
    return PDB.is_aa(residue, standard=False)


def _get_chain_residues(chain: PDB.Chain.Chain) -> List[PDB.Residue.Residue]:
    return [res for res in chain.get_residues() if _is_peptide_residue(res)]


def _heavy_atoms(residue: PDB.Residue.Residue) -> List[PDB.Atom.Atom]:
    atoms: List[PDB.Atom.Atom] = []
    for atom in residue.get_atoms():
        element = (atom.element or "").upper().strip()
        if element == "H":
            continue
        name = atom.get_name().upper()
        if name.startswith("H"):
            continue
        atoms.append(atom)
    return atoms


def _load_structure(pdb_path: Path) -> PDB.Structure.Structure:
    parser = PDB.PDBParser(QUIET=True)
    return parser.get_structure(pdb_path.stem, str(pdb_path))


def _load_case_metadata(path):
    """Read {target_stem: {peptide_chain, receptor_chains}} overrides."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict) or any(not isinstance(case, dict) for case in metadata.values()):
        raise ValueError("Case chain metadata must map target stems to objects")
    return metadata


def _choose_ligand_chain(model: PDB.Model.Model, peptide_chain=None) -> Tuple[str, Dict[str, int]]:
    chain_lengths: Dict[str, int] = {}
    for chain in model.get_chains():
        n = len(_get_chain_residues(chain))
        if n > 0:
            chain_lengths[chain.id] = n
    if len(chain_lengths) < 2:
        raise ValueError("Need at least 2 peptide/protein chains.")
    if peptide_chain is not None and peptide_chain not in chain_lengths:
        raise ValueError(f"Explicit peptide chain missing protein residues: {peptide_chain}")
    ligand_chain = peptide_chain if peptide_chain is not None else min(chain_lengths.items(), key=lambda x: x[1])[0]
    return ligand_chain, chain_lengths


def _score_target_chains(
    model: PDB.Model.Model,
    ligand_chain_id: str,
    contact_dist: float,
) -> Tuple[Dict[str, float], Dict[str, Dict[int, float]]]:
    chain_map = {c.id: c for c in model.get_chains()}
    ligand_chain = chain_map[ligand_chain_id]
    ligand_atoms: List[PDB.Atom.Atom] = []
    for res in _get_chain_residues(ligand_chain):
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
        for res in _get_chain_residues(chain):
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
        c
        for c in non_ligand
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
    for chain_id in target_chains:
        for rid, score in residue_scores.get(chain_id, {}).items():
            scored_all.append((chain_id, rid, float(score)))
    scored_all.sort(key=lambda x: x[2], reverse=True)
    hotspots: List[str] = []
    seen = set()
    for chain_id, rid, _ in scored_all:
        token = f"{chain_id}{rid}"
        if token in seen:
            continue
        seen.add(token)
        hotspots.append(token)
        if len(hotspots) >= max_total:
            break
    return hotspots


def _parse_gpu_ids(gpus: str) -> List[str]:
    out: List[str] = []
    for x in gpus.split(","):
        t = x.strip()
        if not t:
            continue
        if t.startswith("cuda:"):
            t = t.split(":", 1)[1]
        out.append(t)
    if not out:
        raise ValueError("No valid GPUs provided. Example: --gpus 0,1,2,3")
    return out


def _add_cyclic_offset(model, offset_type: int = 2) -> None:
    """Inject cyclic offset to connect binder N- and C-termini."""

    def cyclic_offset(L: int) -> np.ndarray:
        i = np.arange(L)
        ij = np.stack([i, i + L], -1)
        offset = i[:, None] - i[None, :]
        c_offset = np.abs(ij[:, None, :, None] - ij[None, :, None, :]).min((2, 3))
        if offset_type >= 2:
            a = c_offset < np.abs(offset)
            c_offset[a] = -c_offset[a]
        if offset_type == 3:
            idx = np.abs(c_offset) > 2
            c_offset[idx] = (32 * c_offset[idx]) / np.abs(c_offset[idx])
        return c_offset * np.sign(offset)

    idx = model._inputs["residue_index"]
    offset = np.array(idx[:, None] - idx[None, :])
    if model.protocol == "binder":
        c_offset = cyclic_offset(model._binder_len)
        offset[model._target_len :, model._target_len :] = c_offset
    model._inputs["offset"] = offset


def _collect_pdb_files(input_path: Path, recursive: bool = False) -> List[Path]:
    """Collect PDB files from either a single file path or a directory."""
    resolved = input_path.resolve()
    if resolved.is_file():
        if resolved.suffix.lower() != ".pdb":
            raise ValueError(f"Input file must be a .pdb file: {resolved}")
        return [resolved]
    if not resolved.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {resolved}")
    if recursive:
        return sorted(resolved.rglob("*.pdb"))
    return sorted(resolved.glob("*.pdb"))


def _make_cases(args: argparse.Namespace) -> List[CaseInfo]:
    input_path = Path(args.input_path).resolve()
    pdb_files = _collect_pdb_files(input_path, recursive=bool(args.recursive_input))
    if not pdb_files:
        raise FileNotFoundError(f"No PDB files found under: {input_path}")

    cases: List[CaseInfo] = []
    case_metadata = _load_case_metadata(getattr(args, "case_metadata", None))
    for pdb_path in pdb_files:
        metadata = case_metadata.get(pdb_path.stem, {})
        structure = _load_structure(pdb_path)
        model = structure[0]
        ligand_chain, chain_lengths = _choose_ligand_chain(model, peptide_chain=metadata.get("peptide_chain"))
        ligand_length = int(chain_lengths[ligand_chain])
        chain_scores, residue_scores = _score_target_chains(
            model=model,
            ligand_chain_id=ligand_chain,
            contact_dist=args.contact_dist,
        )
        target_chains = _select_target_chains(
            chain_scores=chain_scores,
            chain_lengths=chain_lengths,
            ligand_chain=ligand_chain,
            ratio=args.chain_select_ratio,
            min_contacts=args.min_chain_contacts,
            receptor_chains=metadata.get("receptor_chains"),
        )
        hotspots = _pick_hotspots(
            residue_scores=residue_scores,
            target_chains=target_chains,
            max_total=args.hotspot_max_total,
        )
        cases.append(
            CaseInfo(
                pdb_id=pdb_path.stem,
                pdb_path=str(pdb_path.resolve()),
                ligand_chain=ligand_chain,
                ligand_length=ligand_length,
                target_chains=tuple(target_chains),
                hotspot_tokens=tuple(hotspots),
            )
        )
    return cases


def _run_worker(
    worker_id: int,
    gpu_id: str,
    tasks: Iterable[DesignTask],
    cfg: dict,
) -> List[Dict[str, str]]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

    colabdesign_root = cfg.get("colabdesign_root")
    if colabdesign_root:
        root = str(Path(colabdesign_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)

    from colabdesign import clear_mem, mk_afdesign_model

    out_root = Path(cfg["out_root"]).resolve()
    rows: List[Dict[str, str]] = []

    current_key: Optional[str] = None
    model = None
    model_kwargs = {
        "protocol": "binder",
        "data_dir": cfg["af_params_dir"],
        "use_multimer": bool(cfg["use_multimer"]),
        "num_recycles": int(cfg["num_recycles"]),
        "recycle_mode": "sample",
    }

    for task in tasks:
        task_started = time.perf_counter()
        row_base = {
            "worker_id": str(worker_id),
            "gpu_id": str(gpu_id),
            "pdb_id": task.pdb_id,
            "pdb_path": task.pdb_path,
            "design_index": str(task.design_index),
            "seed": str(task.seed),
            "ligand_chain": task.ligand_chain,
            "ligand_length": str(task.ligand_length),
            "target_chains": ",".join(task.target_chains),
            "hotspots": ",".join(task.hotspot_tokens),
        }
        try:
            case_key = task.pdb_path
            if case_key != current_key:
                clear_mem()
                model = mk_afdesign_model(**model_kwargs)
                prep_kwargs = {
                    "pdb_filename": task.pdb_path,
                    "chain": ",".join(task.target_chains),
                    "ignore_missing": False,
                }
                if cfg["position_mode"] == "redesign":
                    prep_kwargs["binder_chain"] = task.ligand_chain
                else:
                    prep_kwargs["binder_len"] = int(task.ligand_length)
                    if task.hotspot_tokens:
                        prep_kwargs["hotspot"] = ",".join(task.hotspot_tokens)

                model.prep_inputs(**prep_kwargs)
                _add_cyclic_offset(model, offset_type=int(cfg["cyclic_offset_type"]))
                model.set_optimizer(
                    optimizer=cfg["gd_method"],
                    learning_rate=float(cfg["learning_rate"]),
                    norm_seq_grad=bool(cfg["norm_seq_grad"]),
                )
                if cfg.get("weights"):
                    model.set_weights(**cfg["weights"])
                current_key = case_key

            assert model is not None
            models = model._model_names
            num_models = int(cfg["num_models"])
            if num_models > 0:
                models = models[: min(num_models, len(models))]
            flags = {
                "num_recycles": int(cfg["num_recycles"]),
                "models": models,
                "dropout": bool(cfg["dropout"]),
            }

            model.restart(seed=int(task.seed))

            if cfg["optimizer"] == "pssm_semigreedy":
                model.design_pssm_semigreedy(
                    int(cfg["soft_iters"]),
                    int(cfg["hard_iters"]),
                    tries=int(cfg["tries"]),
                    **flags,
                )
            elif cfg["optimizer"] == "3stage":
                model.design_3stage(
                    int(cfg["soft_iters"]),
                    int(cfg["mid_iters"]),
                    int(cfg["hard_iters"]),
                    **flags,
                )
            else:
                raise ValueError(f"Unsupported optimizer: {cfg['optimizer']}")

            case_dir = out_root / task.pdb_id
            case_dir.mkdir(parents=True, exist_ok=True)
            tag = f"design_{task.design_index:03d}_seed{task.seed}"
            pdb_out = case_dir / f"{tag}.pdb"
            model.save_pdb(filename=str(pdb_out), get_best=True)

            seqs = model.get_seqs(get_best=True)
            binder_seq = seqs[0] if seqs else ""
            best_aux = model._tmp.get("best", {}).get("aux", {})
            best_log = best_aux.get("log", {})
            row = {
                **row_base,
                "status": "ok",
                "binder_len_model": str(getattr(model, "_binder_len", "")),
                "binder_seq": binder_seq,
                "output_pdb": str(pdb_out),
                "loss": str(best_log.get("loss", "")),
                "plddt_loss": str(best_log.get("plddt", "")),
                "i_pae": str(best_log.get("i_pae", "")),
                "i_con": str(best_log.get("i_con", "")),
                "runtime_sec": f"{time.perf_counter() - task_started:.4f}",
                "error": "",
            }
            rows.append(row)
        except Exception as exc:  # pylint: disable=broad-except
            rows.append(
                {
                    **row_base,
                    "status": "failed",
                    "binder_len_model": "",
                    "binder_seq": "",
                    "output_pdb": "",
                    "loss": "",
                    "plddt_loss": "",
                    "i_pae": "",
                    "i_con": "",
                    "runtime_sec": f"{time.perf_counter() - task_started:.4f}",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            err_dir = Path(cfg["out_root"]).resolve() / task.pdb_id
            err_dir.mkdir(parents=True, exist_ok=True)
            err_file = err_dir / f"design_{task.design_index:03d}_seed{task.seed}.error.txt"
            with open(err_file, "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())
    return rows


def _initialize_task_worker(task_queue, gpu_queue):
    global _TASK_QUEUE, _GPU_QUEUE, _WORKER_ID, _GPU_ID
    _TASK_QUEUE = task_queue
    _GPU_QUEUE = gpu_queue
    _WORKER_ID, _GPU_ID = _GPU_QUEUE.get()


def _run_queued_worker(cfg):
    def queued_tasks():
        while True:
            task = _TASK_QUEUE.get()
            if task is None:
                return
            yield task

    return _run_worker(_WORKER_ID, _GPU_ID, queued_tasks(), cfg)


def _build_tasks(cases: Sequence[CaseInfo], args: argparse.Namespace) -> List[DesignTask]:
    tasks: List[DesignTask] = []
    task_idx = 0
    for case in cases:
        for design_idx in range(args.num_designs_per_target):
            seed = int(args.seed_base) + task_idx
            tasks.append(
                DesignTask(
                    pdb_id=case.pdb_id,
                    pdb_path=case.pdb_path,
                    ligand_chain=case.ligand_chain,
                    ligand_length=case.ligand_length,
                    target_chains=case.target_chains,
                    hotspot_tokens=case.hotspot_tokens,
                    design_index=design_idx,
                    seed=seed,
                )
            )
            task_idx += 1
    return tasks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Design cyclic binders for benchmark complexes with ColabDesign."
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default="/data/public/BondFlow/Highfold_cycpep_benchmark/clean_pdbs/",
        help="Input .pdb file or a directory containing .pdb files.",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Deprecated alias of --input_path.",
    )
    parser.add_argument(
        "--recursive_input",
        action="store_true",
        help="Recursively find .pdb files when --input_path is a directory.",
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default="/data/public/BondFlow/Highfold_cycpep_benchmark/colabdesign_cyclic_binders",
        help="Output root directory.",
    )
    parser.add_argument(
        "--af_params_dir",
        type=str,
        default="/data/public/AF2/params/",
        help="AlphaFold params directory used by ColabDesign (data_dir).",
    )
    parser.add_argument(
        "--colabdesign_root",
        type=str,
        default=os.environ.get("BONDFLOW_SHARED_ROOT", "/home/public/BondFlow") + "/ColabDesign-main",
        help="Local ColabDesign repo root (added to PYTHONPATH in workers).",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="Comma-separated GPU ids, e.g. '0,1,2,3' or 'cuda:0,cuda:1'.",
    )
    parser.add_argument(
        "--num_designs_per_target",
        "--num_designs_per_structure",
        dest="num_designs_per_target",
        type=int,
        default=8,
        help="Number of cyclic binder designs per input structure.",
    )
    parser.add_argument(
        "--position_mode",
        type=str,
        choices=["hotspot", "redesign"],
        default="hotspot",
        help="hotspot: de novo binder at ligand site; redesign: redesign ligand chain.",
    )
    parser.add_argument(
        "--contact_dist",
        type=float,
        default=6.0,
        help="Heavy-atom distance cutoff for receptor scoring/hotspots.",
    )
    parser.add_argument(
        "--chain_select_ratio",
        type=float,
        default=0.25,
        help="Select receptor chain if score >= max_score * ratio.",
    )
    parser.add_argument(
        "--min_chain_contacts",
        type=float,
        default=3.0,
        help="Minimum receptor chain contact score.",
    )
    parser.add_argument(
        "--hotspot_max_total",
        type=int,
        default=6,
        help="Maximum hotspot residues per complex.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["pssm_semigreedy", "3stage"],
        default="pssm_semigreedy",
        help="Design optimizer.",
    )
    parser.add_argument("--soft_iters", type=int, default=120, help="Soft-stage iterations.")
    parser.add_argument("--mid_iters", type=int, default=60, help="Middle-stage iterations (3stage).")
    parser.add_argument("--hard_iters", type=int, default=32, help="Hard-stage iterations.")
    parser.add_argument("--tries", type=int, default=10, help="Semigreedy mutation tries.")
    parser.add_argument("--num_models", type=int, default=2, help="AF model count per step.")
    parser.add_argument("--num_recycles", type=int, default=0, help="Recycles per step.")
    parser.add_argument("--use_multimer", action="store_true", help="Use AF-multimer.")
    parser.add_argument("--dropout", action="store_true", help="Enable dropout during design.")
    parser.add_argument("--gd_method", type=str, default="sgd", help="Optax optimizer name.")
    parser.add_argument("--learning_rate", type=float, default=0.1, help="Learning rate.")
    parser.add_argument("--norm_seq_grad", action="store_true", help="Enable sequence grad norm.")
    parser.add_argument("--seed_base", type=int, default=0, help="Base random seed.")
    parser.add_argument(
        "--cyclic_offset_type",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="Cyclic offset mode from af_cyc_design example.",
    )
    parser.add_argument(
        "--plddt_weight",
        type=float,
        default=0.1,
        help="Weight for pLDDT loss term (protocol=binder).",
    )
    parser.add_argument(
        "--i_con_weight",
        type=float,
        default=1.0,
        help="Weight for interface contact loss term.",
    )
    parser.add_argument(
        "--i_pae_weight",
        type=float,
        default=0.1,
        help="Weight for interface PAE loss term.",
    )
    parser.add_argument(
        "--con_weight",
        type=float,
        default=0.0,
        help="Weight for intra-binder contact loss term.",
    )
    parser.add_argument("--case_metadata", "--case-metadata", help="JSON mapping target stems to explicit peptide/receptor chains")
    args = parser.parse_args()
    if args.input_dir:
        args.input_path = args.input_dir
    return args


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cases = _make_cases(args)
    tasks = _build_tasks(cases, args)
    gpu_ids = _parse_gpu_ids(args.gpus)

    cfg = {
        "out_root": str(out_root),
        "af_params_dir": str(Path(args.af_params_dir).resolve()),
        "colabdesign_root": args.colabdesign_root,
        "position_mode": args.position_mode,
        "optimizer": args.optimizer,
        "soft_iters": args.soft_iters,
        "mid_iters": args.mid_iters,
        "hard_iters": args.hard_iters,
        "tries": args.tries,
        "num_models": args.num_models,
        "num_recycles": args.num_recycles,
        "use_multimer": args.use_multimer,
        "dropout": args.dropout,
        "gd_method": args.gd_method,
        "learning_rate": args.learning_rate,
        "norm_seq_grad": args.norm_seq_grad,
        "cyclic_offset_type": args.cyclic_offset_type,
        "weights": {
            "plddt": args.plddt_weight,
            "i_con": args.i_con_weight,
            "i_pae": args.i_pae_weight,
            "con": args.con_weight,
        },
    }

    all_rows: List[Dict[str, str]] = []
    worker_count = min(len(gpu_ids), len(tasks))
    if worker_count:
        ctx = mp.get_context('spawn')
        task_queue = ctx.Queue()
        gpu_queue = ctx.SimpleQueue()
        for task in tasks:
            task_queue.put(task)
        for _ in range(worker_count):
            task_queue.put(None)
        for worker_id, gpu_id in enumerate(gpu_ids[:worker_count]):
            gpu_queue.put((worker_id, gpu_id))
        try:
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=ctx,
                initializer=_initialize_task_worker,
                initargs=(task_queue, gpu_queue),
            ) as executor:
                futures = [executor.submit(_run_queued_worker, cfg) for _ in range(worker_count)]
                for fut in as_completed(futures):
                    all_rows.extend(fut.result())
        finally:
            task_queue.close()
            task_queue.join_thread()

    summary_csv = out_root / "_design_summary.csv"
    fieldnames = [
        "worker_id",
        "gpu_id",
        "pdb_id",
        "pdb_path",
        "design_index",
        "seed",
        "ligand_chain",
        "ligand_length",
        "target_chains",
        "hotspots",
        "status",
        "binder_len_model",
        "binder_seq",
        "output_pdb",
        "loss",
        "plddt_loss",
        "i_pae",
        "i_con",
        "runtime_sec",
        "error",
    ]
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    case_csv = out_root / "_case_summary.csv"
    with open(case_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pdb_id",
                "pdb_path",
                "ligand_chain",
                "ligand_length",
                "target_chains",
                "hotspots",
            ],
        )
        writer.writeheader()
        for case in cases:
            d = asdict(case)
            writer.writerow(
                {
                    "pdb_id": d["pdb_id"],
                    "pdb_path": d["pdb_path"],
                    "ligand_chain": d["ligand_chain"],
                    "ligand_length": d["ligand_length"],
                    "target_chains": ",".join(d["target_chains"]),
                    "hotspots": ",".join(d["hotspot_tokens"]),
                }
            )

    n_ok = sum(1 for r in all_rows if r.get("status") == "ok")
    n_fail = len(all_rows) - n_ok
    print(f"Cases: {len(cases)}")
    print(f"Tasks: {len(tasks)}")
    print(f"Success: {n_ok}, Failed: {n_fail}")
    print(f"Case summary: {case_csv}")
    print(f"Design summary: {summary_csv}")


if __name__ == "__main__":
    main()

