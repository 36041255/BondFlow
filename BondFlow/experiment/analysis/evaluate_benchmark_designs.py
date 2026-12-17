#!/usr/bin/env python3
import argparse
import csv
import itertools
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from Bio import PDB
from Bio.PDB import DSSP, MMCIFParser, PDBIO, PDBParser, Select
from Bio.PDB.Polypeptide import PPBuilder, is_aa, protein_letters_3to1

try:
    from .TMalign import run_usalign
except ImportError:
    from TMalign import run_usalign

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from BondFlow.experiment.model_eval.benchmark_cpu_pool import CPUJob, run_cpu_pool
from BondFlow.experiment.model_eval.benchmark_state import atomic_json


AA20 = list("ACDEFGHIKLMNPQRSTVWY")
SS3 = ["H", "E", "C"]
STRUCT_EXTS = {".pdb", ".cif", ".mmcif"}
BOND_TYPES = ["disulfide", "isopeptide", "lactone", "head_tail", "other"]
EVAL_SOURCES = {"bondflow", "afcycdesign", "apcyc", "cp_composer", "rfdiffusion_mpnn", "diffpepbuilder", "boltzgen"}
SUPPORTED_CLOSURE_TYPES = frozenset({"disulfide", "isopeptide", "lactone", "head_tail"})


def _compact_error_message(msg: object) -> str:
    text = "" if msg is None else str(msg)
    text = text.replace("\r", " ").replace("\n", " | ").strip()
    while "  " in text:
        text = text.replace("  ", " ")
    return text


class _OneChainSelect(Select):
    def __init__(self, chain_id: str):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id


def _get_parser_by_ext(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".cif", ".mmcif"]:
        return MMCIFParser(QUIET=True)
    return PDBParser(QUIET=True)


def _collect_structure_files(folder: str) -> List[str]:
    out = []
    root = Path(folder)
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in STRUCT_EXTS:
            out.append(str(p))
    return sorted(out)


def _filter_design_files_by_subdir(design_files: List[str], design_root: str, subdir_keyword: str) -> List[str]:
    """
    Keep only design files whose relative path contains the target subdir keyword,
    e.g. subdir_keyword='post_refine' keeps paths like */post_refine/*.pdb
    """
    key = (subdir_keyword or "").strip().strip("/\\")
    if not key:
        return design_files

    out = []
    for fp in design_files:
        rel = os.path.relpath(fp, design_root)
        parts = rel.replace("\\", "/").split("/")
        if key in parts:
            out.append(fp)
    return sorted(out)


def _parse_csv_list_arg(text: Optional[str]) -> set:
    if not text:
        return set()
    return {x.strip() for x in str(text).split(",") if x.strip()}


def _parse_task_types_arg(text: Optional[str]) -> set:
    if not text:
        return {"all"}
    parsed = {x.strip().lower() for x in str(text).split(",") if x.strip()}
    if not parsed:
        return {"all"}
    valid = {"all", "tm", "bond", "energy", "composition"}
    invalid = parsed - valid
    if invalid:
        raise ValueError(f"Invalid task types: {sorted(invalid)}; valid={sorted(valid)}")
    if "all" in parsed and len(parsed) > 1:
        return {"all"}
    return parsed


def _task_key_from_task(task: Dict) -> Tuple[str, str]:
    return str(task["benchmark_name"]), str(task["design_path"])


def _task_key_from_row(row: pd.Series) -> Tuple[str, str]:
    return str(row.get("Benchmark", "")), str(row.get("Design_Path", ""))


def _load_existing_design_metrics(design_csv: Path, logger: logging.Logger) -> Tuple[Optional[pd.DataFrame], set]:
    if not design_csv.exists():
        return None, set()
    try:
        existing_df = pd.read_csv(design_csv)
    except Exception as e:
        logger.warning("Failed to load existing design metrics: %s", e)
        return None, set()

    if "Benchmark" not in existing_df.columns or "Design_Path" not in existing_df.columns:
        logger.warning("Existing design metrics missing Benchmark/Design_Path; ignore reuse.")
        return None, set()

    keys = set(zip(existing_df["Benchmark"].astype(str), existing_df["Design_Path"].astype(str)))
    logger.info("Loaded existing design metrics rows=%d", len(existing_df))
    return existing_df, keys


def _select_tasks_to_run(
    tasks: List[Dict],
    reuse_existing: bool,
    existing_keys: set,
    rerun_benchmarks: set,
    rerun_task_types: set,
) -> List[Dict]:
    selected = []
    rerun_all_existing_by_task_type = (rerun_task_types != {"all"}) and (not rerun_benchmarks)
    for t in tasks:
        key = _task_key_from_task(t)
        bname = str(t["benchmark_name"])
        must_rerun = False
        if rerun_benchmarks:
            must_rerun = (bname in rerun_benchmarks)
        elif rerun_all_existing_by_task_type:
            # If user requests partial task-type rerun (e.g., energy only) without specifying
            # benchmarks, default to rerun those task types for all mapped benchmarks.
            must_rerun = True
        if must_rerun:
            selected.append(t)
            continue
        if reuse_existing:
            if key not in existing_keys:
                selected.append(t)
        else:
            selected.append(t)
    return selected


def _merge_results_with_existing(
    existing_df: Optional[pd.DataFrame],
    run_df: pd.DataFrame,
    all_tasks: List[Dict],
) -> pd.DataFrame:
    key_cols = ["Benchmark", "Design_Path"]

    if existing_df is None or existing_df.empty:
        out = run_df.copy()
    else:
        existing = existing_df.copy()
        if run_df is not None and not run_df.empty:
            run_idx = run_df.set_index(key_cols)
            existing_idx = existing.set_index(key_cols)

            # Add any new columns from run output first.
            for c in run_idx.columns:
                if c not in existing_idx.columns:
                    existing_idx[c] = np.nan

            # Overwrite rerun rows column-by-column (including NaN when rerun produced NaN).
            shared_idx = run_idx.index.intersection(existing_idx.index)
            for c in run_idx.columns:
                # Ensure destination dtype can hold source values (avoid pandas FutureWarning on mixed dtypes).
                src_dtype = run_idx[c].dtype
                dst_dtype = existing_idx[c].dtype
                if src_dtype == object and dst_dtype != object:
                    existing_idx[c] = existing_idx[c].astype(object)
                existing_idx.loc[shared_idx, c] = run_idx.loc[shared_idx, c]

            # Append brand new rows.
            new_idx = run_idx.index.difference(existing_idx.index)
            if len(new_idx) > 0:
                existing_idx = pd.concat([existing_idx, run_idx.loc[new_idx]], axis=0, sort=False)

            out = existing_idx.reset_index()
        else:
            out = existing

    # Keep only rows that belong to current mapping.
    task_keys = {_task_key_from_task(t) for t in all_tasks}
    if not out.empty and "Benchmark" in out.columns and "Design_Path" in out.columns:
        out = out[out.apply(lambda r: _task_key_from_row(r) in task_keys, axis=1)].reset_index(drop=True)
    return out


def _find_bonds_txt_for_structure(struct_path: str) -> Optional[str]:
    d = os.path.dirname(struct_path)
    base = os.path.splitext(os.path.basename(struct_path))[0]
    candidates = [
        os.path.join(d, f"{base}.txt"),
        os.path.join(d, f"{base}_bonds.txt"),
        os.path.join(d, f"bonds_{base}.txt"),
    ]
    if base.startswith("partial_"):
        clean = base.replace("partial_", "")
        candidates.append(os.path.join(d, f"bonds_{clean}.txt"))
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def _safe_name(path: str) -> str:
    return path.replace("/", "__").replace("\\", "__")


def _pick_shortest_chain(struct_path: str) -> Tuple[Optional[str], int]:
    parser = _get_parser_by_ext(struct_path)
    structure = parser.get_structure("struct", struct_path)
    model = structure[0]
    best_chain = None
    best_len = None
    for chain in model:
        aa_len = sum(1 for r in chain if is_aa(r, standard=True))
        if aa_len <= 0:
            continue
        if best_len is None or aa_len < best_len:
            best_chain = chain.id
            best_len = aa_len
    if best_chain is None:
        return None, 0
    return str(best_chain), int(best_len)


def _pick_ligand_chain(struct_path: str, eval_source: str, peptide_chain=None) -> Tuple[Optional[str], int]:
    if peptide_chain is None:
        return _pick_shortest_chain(struct_path)
    structure = _get_parser_by_ext(struct_path).get_structure("struct", struct_path)
    if peptide_chain not in structure[0]:
        raise ValueError(f"Requested peptide chain {peptide_chain} is missing in {struct_path}")
    length = sum(1 for r in structure[0][peptide_chain] if is_aa(r, standard=False))
    if length == 0:
        raise ValueError(f"Requested peptide chain {peptide_chain} has no amino acids")
    return peptide_chain, length


def _manifest_bonds_csv(row, output_path):
    """Translate peptide-local manifest positions to this structure's author IDs."""
    if 'bonds' not in row or row.get('topology_status') != 'known':
        return None
    structure = _get_parser_by_ext(row['structure_path']).get_structure('design', row['structure_path'])
    chain = row['peptide_chain']
    residues = [r for r in structure[0][chain] if is_aa(r, standard=False)]
    columns = ['res1_chain', 'res1_idx', 'res1_type', 'atom1_name',
               'res2_chain', 'res2_idx', 'res2_type', 'atom2_name']
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for bond in row['bonds']:
            output = {}
            for i in (1, 2):
                position = int(bond[f'res{i}'])
                if not 1 <= position <= len(residues):
                    raise ValueError('Manifest bond position is outside peptide length')
                residue = residues[position - 1]
                output.update({f'res{i}_chain': chain,
                               f'res{i}_idx': str(residue.id[1]) + residue.id[2].strip(),
                               f'res{i}_type': residue.resname, f'atom{i}_name': bond[f'atom{i}']})
            writer.writerow(output)
    return str(output_path)


def _extract_chain_to_pdb(input_path: str, chain_id: str, output_pdb: str) -> bool:
    parser = _get_parser_by_ext(input_path)
    structure = parser.get_structure("struct", input_path)
    model = structure[0]
    has_chain = any(ch.id == chain_id for ch in model)
    if not has_chain:
        return False
    # Defensive: recreate parent dir in case temporary/output folders were removed mid-run.
    Path(output_pdb).parent.mkdir(parents=True, exist_ok=True)
    io = PDBIO()
    io.set_structure(structure)
    io.save(output_pdb, select=_OneChainSelect(chain_id))
    return True


def _dssp8_to_ss3(ss8: str) -> str:
    if not ss8 or ss8 == " ":
        return "C"
    if ss8 in {"H", "G", "I"}:
        return "H"
    if ss8 in {"E", "B"}:
        return "E"
    return "C"


def _phi_psi_to_ss3(phi, psi) -> str:
    if phi is None or psi is None:
        return "C"
    phi_deg = np.degrees(phi)
    psi_deg = np.degrees(psi)
    if -160.0 <= phi_deg <= -30.0 and -100.0 <= psi_deg <= 20.0:
        return "H"
    if -180.0 <= phi_deg <= -40.0 and (70.0 <= psi_deg <= 180.0 or -180.0 <= psi_deg <= -140.0):
        return "E"
    return "C"


def _sanitize_pdb_for_dssp_if_needed(struct_path: str) -> str:
    """
    Some generated PDBs include non-standard REMARK lines like:
      REMARK AtomGroup Unnamed
    which makes mkdssp fail with "Not a valid integer in PDB record".
    For DSSP only, create a cleaned temporary PDB that drops malformed REMARK lines.
    """
    ext = os.path.splitext(struct_path)[1].lower()
    if ext != ".pdb":
        return struct_path
    try:
        with open(struct_path, "r", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return struct_path

    changed = False
    out_lines: List[str] = []
    for line in lines:
        if line.startswith("REMARK"):
            # Standard PDB REMARK has integer remark number around cols 8-10.
            # Drop malformed lines (e.g., "REMARK AtomGroup Unnamed").
            if len(line) < 10 or (not line[7:10].strip().isdigit()):
                changed = True
                continue
        out_lines.append(line)

    if not changed:
        return struct_path

    tmp_dir = Path(tempfile.gettempdir()) / "bondflow_dssp_clean"
    tmp_path = str(tmp_dir / f"{Path(struct_path).stem}__dssp_clean_{os.getpid()}_{uuid.uuid4().hex}.pdb")
    try:
        Path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        with open(tmp_path, "w") as f:
            f.writelines(out_lines)
        return tmp_path
    except Exception:
        return struct_path


def _extract_chain_aa_ss_counts(struct_path: str, chain_id: str, prefer_dssp: bool = True) -> Tuple[Counter, Counter]:
    parser = _get_parser_by_ext(struct_path)
    structure = parser.get_structure("struct", struct_path)
    model = structure[0]
    if chain_id not in model:
        return Counter(), Counter()
    chain = model[chain_id]

    aa_counter = Counter()
    for residue in chain:
        if not is_aa(residue, standard=True):
            continue
        res_name = residue.get_resname().upper()
        if res_name in protein_letters_3to1:
            aa = protein_letters_3to1[res_name]
            if aa in AA20:
                aa_counter[aa] += 1

    ss_counter = Counter()
    if prefer_dssp:
        dssp_input = struct_path
        try:
            dssp_input = _sanitize_pdb_for_dssp_if_needed(struct_path)
            dssp = DSSP(model, dssp_input)
            for key in dssp.keys():
                if key[0] != chain_id:
                    continue
                ss_counter[_dssp8_to_ss3(dssp[key][2])] += 1
        except Exception:
            pass
        finally:
            if dssp_input != struct_path:
                try:
                    os.remove(dssp_input)
                except Exception:
                    pass

    if sum(ss_counter.values()) == 0:
        print("No DSSP or phi/psi data found, using peptide builder")
        ppb = PPBuilder()
        peptides = ppb.build_peptides(chain)
        if peptides:
            for pep in peptides:
                for phi, psi in pep.get_phi_psi_list():
                    ss_counter[_phi_psi_to_ss3(phi, psi)] += 1
        else:
            for residue in chain:
                if is_aa(residue, standard=True):
                    ss_counter["C"] += 1

    return aa_counter, ss_counter


def _to_freq(counter: Counter, keys: List[str]) -> Dict[str, float]:
    total = float(sum(counter.values()))
    if total <= 0:
        return {k: 0.0 for k in keys}
    return {k: float(counter.get(k, 0)) / total for k in keys}


def _divergence_metrics(freq_design: Dict[str, float], freq_ref: Dict[str, float], keys: List[str]) -> Dict[str, float]:
    p = np.array([freq_design[k] for k in keys], dtype=float)
    q = np.array([freq_ref[k] for k in keys], dtype=float)
    eps = 1e-12
    p_safe = np.clip(p, eps, 1.0)
    q_safe = np.clip(q, eps, 1.0)
    p_safe = p_safe / p_safe.sum()
    q_safe = q_safe / q_safe.sum()
    m = 0.5 * (p_safe + q_safe)
    kl_pq = float(np.sum(p_safe * np.log2(p_safe / q_safe)))
    kl_qp = float(np.sum(q_safe * np.log2(q_safe / p_safe)))
    js = float(0.5 * np.sum(p_safe * np.log2(p_safe / m)) + 0.5 * np.sum(q_safe * np.log2(q_safe / m)))
    l1 = float(np.sum(np.abs(p - q)))
    l2 = float(np.sqrt(np.sum((p - q) ** 2)))
    return {
        "L1_Distance": l1,
        "L2_Distance": l2,
        "KL_Design_to_Ref": kl_pq,
        "KL_Ref_to_Design": kl_qp,
        "JS_Divergence": js,
    }


def _first_model_pdb_text(pdb_text: str) -> Optional[str]:
    """Return only the first PDB MODEL block, or None for single-model input."""
    lines = pdb_text.splitlines(keepends=True)
    if not any(line[:6].strip().upper() == 'MODEL' for line in lines):
        return None

    output = []
    model_started = False
    model_finished = False
    post_model_records = {'CONECT', 'LINK', 'SSBOND', 'MASTER', 'END'}
    for line in lines:
        record = line[:6].strip().upper()
        if record == 'MODEL':
            if model_started:
                model_finished = True
            else:
                model_started = True
            continue
        if record == 'ENDMDL':
            if model_started:
                model_finished = True
            continue
        if not model_started:
            if record not in {'ATOM', 'HETATM', 'ANISOU', 'TER'}:
                output.append(line)
        elif not model_finished:
            output.append(line)
        elif record in post_model_records:
            output.append(line)

    if not any(line[:6].strip().upper() == 'END' for line in output):
        output.append('END\n')
    return ''.join(output)


def _compute_binding_energy_for_ligand_chain(
    struct_path: str,
    ligand_chain_id: str,
    bonds_path: Optional[str],
    relax: bool,
    extra_res_fa_paths: Optional[List[str]] = None,
) -> Tuple[float, str]:
    temporary_structure_path = None
    try:
        from energy import _extra_res_fa_paths, apply_custom_bonds, apply_pdb_links
        import pyrosetta
        from pyrosetta import rosetta
        from pyrosetta import pose_from_file
        from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

        def _recover_chain_endings_from_pdb_info(pose) -> int:
            """
            Some cleaned PDBs are loaded with Rosetta chain topology that does not
            fully reflect PDB chain IDs (e.g., multiple PDB chain letters merged
            into one Rosetta chain). Recover topology by inserting chain endings
            at PDB chain-letter transitions that are not already Rosetta chain ends.
            """
            if pose.total_residue() < 2:
                return 0
            pdb_info = pose.pdb_info()
            if not pdb_info:
                return 0

            existing_chain_ends = {int(pose.chain_end(c)) for c in range(1, pose.num_chains())}
            cuts = []
            prev_chain = pdb_info.chain(1)
            for i in range(2, pose.total_residue() + 1):
                cur_chain = pdb_info.chain(i)
                cut = i - 1
                if (
                    cur_chain
                    and prev_chain
                    and cur_chain != prev_chain
                    and cut not in existing_chain_ends
                ):
                    cuts.append(cut)
                prev_chain = cur_chain

            if not cuts:
                return 0
            for cut in sorted(set(cuts), reverse=True):
                pose.conformation().insert_chain_ending(int(cut))
            return len(cuts)

        if not rosetta.basic.was_init_called():
            flags = "-ignore_unrecognized_res true -mute all -multithreading:total_threads 1"
            for p in _extra_res_fa_paths():
                if os.path.exists(p):
                    flags += f" -extra_res_fa {p}"
            for p in (extra_res_fa_paths or []):
                if p and os.path.exists(p):
                    flags += f" -extra_res_fa {p}"
            pyrosetta.init(flags)

        struct_path_loaded = struct_path
        if os.path.splitext(struct_path)[1].lower() == '.pdb':
            with open(struct_path, 'r', errors='ignore') as handle:
                first_model_text = _first_model_pdb_text(handle.read())
            if first_model_text is not None:
                fd, temporary_structure_path = tempfile.mkstemp(prefix='bondflow_first_model_', suffix='.pdb')
                os.close(fd)
                Path(temporary_structure_path).write_text(first_model_text)
                struct_path_loaded = temporary_structure_path
        pose = pose_from_file(struct_path_loaded)
        scorefxn = pyrosetta.rosetta.core.scoring.get_score_function()
        apply_pdb_links(pose, struct_path_loaded, strict=True)
        if bonds_path:
            apply_custom_bonds(pose, bonds_path, strict=True)
        _recover_chain_endings_from_pdb_info(pose)

        if relax:
            from pyrosetta.rosetta.protocols.relax import FastRelax

            relaxer = FastRelax()
            relaxer.set_scorefxn(scorefxn)
            relaxer.apply(pose)

        chain_ids = []
        if pose.pdb_info():
            for chain_num in range(1, pose.num_chains() + 1):
                c_start = pose.chain_begin(chain_num)
                c_id = pose.pdb_info().chain(c_start)
                if c_id not in chain_ids:
                    chain_ids.append(c_id)
            # Some cleaned PDBs are represented as a single Rosetta chain while
            # still preserving multiple original PDB chain IDs in pdb_info.
            # Include all unique chain letters from residue-level pdb_info to
            # avoid false "monomer" detection.
            for i in range(1, pose.total_residue() + 1):
                c_id = pose.pdb_info().chain(i)
                if c_id and c_id not in chain_ids:
                    chain_ids.append(c_id)
        if not chain_ids:
            chain_ids = [chr(64 + i) for i in range(1, pose.num_chains() + 1)]
        if len(chain_ids) < 2:
            return float("nan"), "monomer"

        lig = ligand_chain_id if ligand_chain_id in chain_ids else chain_ids[0]
        others = "".join([c for c in chain_ids if c != lig])
        if not others:
            return float("nan"), "no_receptor"

        iam = InterfaceAnalyzerMover(f"{lig}_{others}", False, scorefxn)
        iam.set_pack_rounds(1)
        iam.set_pack_input(True)
        iam.set_compute_packstat(False)
        iam.set_pack_separated(True)
        iam.apply(pose)
        return float(iam.get_interface_dG()), ""
    except Exception as e:
        return float("nan"), _compact_error_message(e)
    finally:
        if temporary_structure_path:
            try:
                os.unlink(temporary_structure_path)
            except OSError:
                pass


def _pair_in_bond_scope(i: int, j: int, pdb_idx: List[Tuple[str, str]], ligand_chain: str, bond_scope: str) -> bool:
    if i < 0 or j < 0 or i >= len(pdb_idx) or j >= len(pdb_idx):
        return False
    ci = str(pdb_idx[i][0])
    cj = str(pdb_idx[j][0])
    if bond_scope == "all":
        return True
    if bond_scope == "ligand_internal":
        return ci == ligand_chain and cj == ligand_chain
    # ligand_related: ligand-ligand + ligand-receptor
    return ci == ligand_chain or cj == ligand_chain


def _chain_terminal_masks(pdb_idx):
    head = torch.zeros(len(pdb_idx), dtype=torch.bool)
    tail = torch.zeros(len(pdb_idx), dtype=torch.bool)
    by_chain = defaultdict(list)
    active = list(range(len(pdb_idx)))
    if len(active) >= 2 and pdb_idx[0] == pdb_idx[1]:
        active.pop(0)
    if len(active) >= 2 and pdb_idx[-1] == pdb_idx[-2]:
        active.pop()
    for i in active:
        chain, _ = pdb_idx[i]
        by_chain[chain].append(i)
    for indices in by_chain.values():
        head[indices[0]] = True
        tail[indices[-1]] = True
    return head, tail


def _has_cyclization(prf):
    """Return whether structure geometry supports a recognized cyclic bond."""
    for bond_type in ("disulfide", "isopeptide", "lactone", "head_tail"):
        values = prf.get(bond_type, (0.0, 0.0, 0.0, 0, 0, 0, 0))
        if int(values[5]) > 0:
            return True
    return False


def _has_cyclization_true_positive(prf):
    """Ignore unclassified covalent links when reporting cyclization success."""
    for bond_type in ("disulfide", "isopeptide", "lactone", "head_tail"):
        values = prf.get(bond_type, (0.0, 0.0, 0.0, 0, 0, 0, 0))
        if int(values[3]) > 0:
            return True
    return False


def _supported_closure_edges(edges):
    """Keep only recognized cyclic edges for closure success accounting."""
    return [edge for edge in (edges or [])
            if str(edge.get('type', '')).strip().lower() in SUPPORTED_CLOSURE_TYPES]


def _all_declared_cyclization_edges_pass(edges):
    """A design closes only when every declared supported cyclic edge passes."""
    supported = _supported_closure_edges(edges)
    return bool(supported) and all(bool(edge.get('closure_pass')) for edge in supported)


def _eval_bonds_scoped(
    struct_path: str,
    bonds_path: str,
    link_csv: str,
    ligand_chain: str,
    bond_scope: str,
    declared_bonds: Optional[List[Dict]] = None,
) -> Tuple[Dict, Dict[str, Tuple[float, float, float, int, int, int, int]], List[Dict]]:
    from BondFlow.data.link_utils import get_valid_links
    from eval_bonds import (
        _compute_chain_terminals,
        _load_structure_and_feats,
        auc_from_scores,
        compute_prf_per_type,
        compute_scores_for_pairs,
        read_bonds_txt,
    )

    seq, coords, pdb_idx = _load_structure_and_feats(struct_path)
    L = len(seq)
    head_mask, tail_mask = _chain_terminal_masks(pdb_idx)

    pred_pairs_all = read_bonds_txt(bonds_path, pdb_idx)
    ones = torch.ones((L, L), dtype=torch.float32)
    ones.fill_diagonal_(0.0)
    reports_all = get_valid_links(
        seq,
        coords,
        ones,
        link_csv,
        head_mask=head_mask,
        tail_mask=tail_mask,
        include_invalid=True,
    )

    reports = []
    for rep in reports_all:
        i = int(rep["i"])
        j = int(rep["j"])
        if _pair_in_bond_scope(i, j, pdb_idx, ligand_chain=ligand_chain, bond_scope=bond_scope):
            reports.append(rep)

    pred_pairs = set()
    for i, j in pred_pairs_all:
        if _pair_in_bond_scope(int(i), int(j), pdb_idx, ligand_chain=ligand_chain, bond_scope=bond_scope):
            pred_pairs.add((int(i), int(j)))

    terminals = _compute_chain_terminals(pdb_idx)
    score_map = compute_scores_for_pairs(reports)
    scores_all = [v[0] for v in score_map.values()]
    labels_all = [v[1] for v in score_map.values()]
    auc = auc_from_scores(scores_all, labels_all) if score_map else float("nan")

    prf = compute_prf_per_type(reports, pred_pairs, terminals, pdb_idx)
    prec_all, rec_all, f1_all, tp_all, fp_all, fn_all, tn_all = prf.get(
        "all", (0.0, 0.0, 0.0, 0, 0, 0, 0)
    )
    struct_name = os.path.splitext(os.path.basename(struct_path))[0]
    summary = {
        "Structure": struct_name,
        "TP": tp_all,
        "FP": fp_all,
        "FN": fn_all,
        "TN": tn_all,
        "AUC": auc,
        "Precision_all": prec_all,
        "Recall_all": rec_all,
        "F1_all": f1_all,
    }
    # Keep a per-edge closure record.  The bond evaluator's PRF summary is
    # intentionally aggregate; topology metrics need the individual declared
    # edge and the unified geometry decision for that edge.
    report_by_pair = {}
    for report in reports:
        i, j = sorted((int(report['i']), int(report['j'])))
        report_by_pair[(i, j)] = report
    author_positions = {}
    for index, key in enumerate(pdb_idx):
        key = (str(key[0]), str(key[1]))
        # _load_structure_and_feats adds duplicate terminal sentinels. Prefer
        # the interior residue index when a key occurs more than once.
        author_positions.setdefault(key, []).append(index)

    def interior_position(key):
        values = author_positions.get((str(key[0]), str(key[1])), [])
        interior = [value for value in values if value not in {0, len(pdb_idx) - 1}]
        return interior[0] if interior else (values[0] if values else None)

    closure_edges = []
    declared_bonds = declared_bonds if isinstance(declared_bonds, list) else []
    try:
        with open(bonds_path, newline='') as handle:
            sidecar_rows = list(csv.DictReader(handle))
    except (OSError, csv.Error):
        sidecar_rows = []
    for index, sidecar in enumerate(sidecar_rows):
        left = (sidecar.get('res1_chain', ''), sidecar.get('res1_idx', ''))
        right = (sidecar.get('res2_chain', ''), sidecar.get('res2_idx', ''))
        i, j = interior_position(left), interior_position(right)
        pair = tuple(sorted((i, j))) if i is not None and j is not None and i != j else None
        report = report_by_pair.get(pair) if pair is not None else None
        declared = dict(declared_bonds[index]) if index < len(declared_bonds) else {}
        declared_atoms = {
            str(sidecar.get('atom1_name', '')).strip().upper(),
            str(sidecar.get('atom2_name', '')).strip().upper(),
        }
        report_atoms = {
            str(report.get('atom1_name', '')).strip().upper(),
            str(report.get('atom2_name', '')).strip().upper(),
        } if report is not None else set()
        atom_match = bool(report and declared_atoms == report_atoms)
        closure_pass = bool(report and report.get('is_valid', False) and atom_match)
        edge = {
            **declared,
            'closure_pass': closure_pass,
            'closure_status': 'passed' if closure_pass else 'failed',
            'closure_pair': list(pair) if pair is not None else None,
            'closure_atom_match': atom_match,
        }
        if report is not None:
            for key in ('distance', 'distance_ref', 'distance_ok', 'angle_i_ok',
                        'angle_j_ok', 'dihedral_1_ok', 'dihedral_2_ok', 'reason'):
                if key in report:
                    edge['closure_' + key] = report[key]
        closure_edges.append(edge)
    return summary, prf, closure_edges


def _infer_bonds_scoped_from_structure(
    struct_path: str,
    link_csv: str,
    ligand_chain: str,
    bond_scope: str,
) -> Dict[str, Tuple[float, float, float, int, int, int, int]]:
    """
    当设计缺少 bonds*.txt 时，用结构几何 + link.csv 规则推断“结构中是否存在”允许的键类型。

    实现方式：把所有 residue-pair 都当作候选（bond_mat=ones），然后用 get_valid_links 计算每对 (i,j)
    的 is_valid 标签；由于没有 pred_pairs，这里把 pred_pairs 设为空集合，让 compute_prf_per_type 的
    FN 对应于“结构里存在但未被 bonds*.txt 预测出来”的有效键数量。
    """
    from BondFlow.data.link_utils import get_valid_links
    from eval_bonds import (
        _compute_chain_terminals,
        _load_structure_and_feats,
        compute_prf_per_type,
    )

    seq, coords, pdb_idx = _load_structure_and_feats(struct_path)
    L = len(seq)
    head_mask, tail_mask = _chain_terminal_masks(pdb_idx)

    ones = torch.ones((L, L), dtype=torch.float32)
    ones.fill_diagonal_(0.0)
    reports_all = get_valid_links(
        seq,
        coords,
        ones,
        link_csv,
        head_mask=head_mask,
        tail_mask=tail_mask,
        include_invalid=True,
    )

    reports = []
    for rep in reports_all:
        i = int(rep["i"])
        j = int(rep["j"])
        if _pair_in_bond_scope(i, j, pdb_idx, ligand_chain=ligand_chain, bond_scope=bond_scope):
            reports.append(rep)

    pred_pairs: set[tuple[int, int]] = set()
    terminals = _compute_chain_terminals(pdb_idx)
    prf = compute_prf_per_type(reports, pred_pairs, terminals, pdb_idx)
    return prf


def _match_designs_for_benchmark(
    benchmark_stem: str,
    design_root: str,
    all_design_files: List[str],
) -> List[str]:
    root = Path(design_root)
    subdir = root / benchmark_stem
    subdir_prefix = str(subdir) + os.sep
    from_subdir = [f for f in all_design_files if f.startswith(subdir_prefix)]
    if from_subdir:
        return sorted(from_subdir)

    prefix_hits = [
        f for f in all_design_files if os.path.splitext(os.path.basename(f))[0].startswith(benchmark_stem)
    ]
    if prefix_hits:
        return sorted(prefix_hits)

    contains_hits = []
    for f in all_design_files:
        rel = os.path.relpath(f, design_root)
        stem = os.path.splitext(os.path.basename(f))[0]
        if benchmark_stem in rel or benchmark_stem in stem:
            contains_hits.append(f)
    return sorted(contains_hits)


def _evaluate_design_task(task: Dict) -> Dict:
    benchmark_name = task["benchmark_name"]
    benchmark_ligand_pdb = task["benchmark_ligand_pdb"]
    design_path = task["design_path"]
    tmp_dir = task["tmp_dir"]
    usalign_path = task["usalign_path"]
    link_csv = task["link_csv"]
    prefer_dssp = bool(task["prefer_dssp"])
    compute_energy = bool(task["compute_energy"])
    energy_relax = bool(task["energy_relax"])
    bond_scope = str(task["bond_scope"])
    benchmark_ref_dg = task.get("benchmark_ref_dg", float("nan"))
    benchmark_ref_energy_err = task.get("benchmark_ref_energy_err", "")
    eval_source = str(task.get("eval_source", "bondflow")).strip().lower()
    extra_res_fa_paths = [p for p in task.get("extra_res_fa_paths", []) if isinstance(p, str) and p]
    task_types = set(task.get("task_types", {"all"}))
    do_all = "all" in task_types
    do_tm = do_all or ("tm" in task_types)
    do_bond = do_all or ("bond" in task_types)
    do_energy = (do_all or ("energy" in task_types)) and compute_energy
    do_comp = do_all or ("composition" in task_types)

    design_name = os.path.splitext(os.path.basename(design_path))[0]
    out = {
        "Benchmark": benchmark_name,
        "Design_Path": design_path,
        "Design_Name": design_name,
        "Eval_Source": eval_source,
    }

    try:
        ligand_chain = task.get("peptide_chain")
        ligand_len = None
        if ligand_chain is not None and task.get("prepared_ligand_pdb"):
            ligand_len = task.get("prepared_ligand_length")
        else:
            ligand_chain, ligand_len = _pick_ligand_chain(
                design_path, eval_source=eval_source, peptide_chain=ligand_chain,
            )
        if ligand_chain is None:
            out["Error"] = "No amino-acid chain found"
            return out
        out["Ligand_Chain"] = ligand_chain
        out["Ligand_Length"] = ligand_len

        ligand_pdb = task.get("prepared_ligand_pdb") or os.path.join(tmp_dir, f"{_safe_name(design_path)}__ligand.pdb")
        os.makedirs(tmp_dir, exist_ok=True)
        if not os.path.isfile(ligand_pdb) and not _extract_chain_to_pdb(design_path, ligand_chain, ligand_pdb):
            out["Error"] = f"Failed to extract ligand chain {ligand_chain}"
            return out
        out["Ligand_PDB"] = ligand_pdb

        declared_bonds = []
        design_record = task.get('design_record') or {}
        if isinstance(design_record.get('bonds'), list):
            declared_bonds = [dict(bond) for bond in design_record['bonds']]
        out['declared_bonds'] = declared_bonds
        out['declared_topology_type'] = str(design_record.get('topology_type', 'unknown'))

        if do_tm:
            _, _, _, tm1, tm2 = run_usalign(ligand_pdb, benchmark_ligand_pdb, usalign_path=usalign_path)
            out["TMscore_DesignNorm"] = tm1
            out["TMscore_RefNorm"] = tm2
            out["TMscore_Mean"] = np.nanmean([tm1, tm2]) if (tm1 is not None or tm2 is not None) else float("nan")

        if do_comp:
            aa_counter, ss_counter = _extract_chain_aa_ss_counts(design_path, ligand_chain, prefer_dssp=prefer_dssp)
            aa_freq = _to_freq(aa_counter, AA20)
            ss_freq = _to_freq(ss_counter, SS3)
            for aa in AA20:
                out[f"AA_Count_{aa}"] = int(aa_counter.get(aa, 0))
                out[f"AA_Freq_{aa}"] = float(aa_freq[aa])
            for s in SS3:
                out[f"SS_Count_{s}"] = int(ss_counter.get(s, 0))
                out[f"SS_Freq_{s}"] = float(ss_freq[s])

        bonds_path = task.get('bonds_path') or _find_bonds_txt_for_structure(design_path)

        if do_bond:
            out["Bonds_Txt"] = bonds_path if bonds_path else ""
            out["Bond_Scope"] = bond_scope
            if bonds_path:
                try:
                    summary, prf, closure_edges = _eval_bonds_scoped(
                        struct_path=design_path,
                        bonds_path=bonds_path,
                        link_csv=link_csv,
                        ligand_chain=ligand_chain,
                        bond_scope=bond_scope,
                        declared_bonds=declared_bonds,
                    )
                    out['closure_edges'] = closure_edges
                    supported_edges = _supported_closure_edges(closure_edges)
                    passed_edges = [edge for edge in supported_edges
                                    if edge.get('closure_pass')]
                    out['Closure_Edge_Passed'] = len(passed_edges)
                    out['Closure_Edge_Total'] = len(supported_edges)
                    out['Closure_Edge_Pass_Rate'] = (
                        len(passed_edges) / len(supported_edges)
                        if supported_edges else np.nan
                    )
                    out['realized_bonds'] = [
                        {key: value for key, value in edge.items()
                         if key in {'res1', 'atom1', 'res2', 'atom2', 'type'}}
                        for edge in closure_edges
                        if edge.get('closure_pass')
                        and str(edge.get('type', '')).strip().lower() in SUPPORTED_CLOSURE_TYPES
                        and all(
                            key in edge for key in ('res1', 'atom1', 'res2', 'atom2'))
                    ]
                    out['realized_topology_status'] = 'known' if closure_edges else 'known_empty'
                    out["Bond_TP"] = int(summary.get("TP", 0))
                    out["Bond_FP"] = int(summary.get("FP", 0))
                    out["Bond_FN"] = int(summary.get("FN", 0))
                    out["Bond_TN"] = int(summary.get("TN", 0))
                    out["Bond_AUC"] = float(summary.get("AUC", np.nan))
                    out["Bond_Precision"] = float(summary.get("Precision_all", np.nan))
                    out["Bond_Recall"] = float(summary.get("Recall_all", np.nan))
                    out["Bond_F1"] = float(summary.get("F1_all", np.nan))
                    out["Cyclization_Success"] = int(
                        _all_declared_cyclization_edges_pass(closure_edges)
                    )
                    for bt in BOND_TYPES:
                        vals = prf.get(bt, (0.0, 0.0, 0.0, 0, 0, 0, 0))
                        out[f"BondType_{bt}_TP"] = int(vals[3])
                        out[f"BondType_{bt}_F1"] = float(vals[2])
                        out[f"BondType_{bt}_Has"] = 1 if int(vals[3]) > 0 else 0
                except Exception as e:
                    out["Bond_TP"] = np.nan
                    out["Bond_FP"] = np.nan
                    out["Bond_FN"] = np.nan
                    out["Bond_TN"] = np.nan
                    out["Bond_AUC"] = np.nan
                    out["Bond_Precision"] = np.nan
                    out["Bond_Recall"] = np.nan
                    out["Bond_F1"] = np.nan
                    out["Cyclization_Success"] = np.nan
                    out["Bond_Eval_Error"] = _compact_error_message(e)
                    out['closure_edges'] = []
                    out['realized_bonds'] = []
                    out['realized_topology_status'] = 'unavailable'
                    out['Closure_Edge_Passed'] = np.nan
                    out['Closure_Edge_Total'] = np.nan
                    out['Closure_Edge_Pass_Rate'] = np.nan
                    for bt in BOND_TYPES:
                        out[f"BondType_{bt}_TP"] = np.nan
                        out[f"BondType_{bt}_F1"] = np.nan
                        out[f"BondType_{bt}_Has"] = np.nan
            else:
                # No bonds*.txt: infer cyclization presence directly from structure geometry using link.csv rules.
                out["Bond_TP"] = np.nan
                out["Bond_FP"] = np.nan
                out["Bond_FN"] = np.nan
                out["Bond_TN"] = np.nan
                out["Bond_AUC"] = np.nan
                out["Bond_Precision"] = np.nan
                out["Bond_Recall"] = np.nan
                out["Bond_F1"] = np.nan
                out["Bond_Eval_Error"] = "bonds_txt_missing; inferred from structure"
                try:
                    prf = _infer_bonds_scoped_from_structure(
                        struct_path=design_path,
                        link_csv=link_csv,
                        ligand_chain=ligand_chain,
                        bond_scope=bond_scope,
                    )
                    for bt in BOND_TYPES:
                        vals = prf.get(bt, (0.0, 0.0, 0.0, 0, 0, 0, 0))
                        # compute_prf_per_type returns (prec, rec, f1, tp, fp, fn, tn); with pred_pairs empty, fn>0 means structure contains that link type.
                        fn_cnt = int(vals[5])
                        has = 1 if fn_cnt > 0 else 0
                        out[f"BondType_{bt}_TP"] = 0
                        out[f"BondType_{bt}_F1"] = np.nan
                        out[f"BondType_{bt}_Has"] = has
                    out["Cyclization_Success"] = int(_has_cyclization(prf))
                    # No declared sidecar means there is no per-edge prediction
                    # to validate. Preserve an explicit empty realized set and
                    # mark it unavailable instead of treating the structure as
                    # a verified linear peptide.
                    out['closure_edges'] = []
                    out['realized_bonds'] = []
                    out['realized_topology_status'] = 'unavailable'
                    out['Closure_Edge_Passed'] = np.nan
                    out['Closure_Edge_Total'] = np.nan
                    out['Closure_Edge_Pass_Rate'] = np.nan
                except Exception as e:
                    out["Cyclization_Success"] = np.nan
                    out["Bond_Eval_Error"] = _compact_error_message(e)
                    out['closure_edges'] = []
                    out['realized_bonds'] = []
                    out['realized_topology_status'] = 'unavailable'
                    out['Closure_Edge_Passed'] = np.nan
                    out['Closure_Edge_Total'] = np.nan
                    out['Closure_Edge_Pass_Rate'] = np.nan
                    for bt in BOND_TYPES:
                        out[f"BondType_{bt}_TP"] = np.nan
                        out[f"BondType_{bt}_F1"] = np.nan
                        out[f"BondType_{bt}_Has"] = np.nan

        if do_energy:
            dg, energy_err = _compute_binding_energy_for_ligand_chain(
                struct_path=design_path,
                ligand_chain_id=ligand_chain,
                bonds_path=bonds_path,
                relax=energy_relax,
                extra_res_fa_paths=extra_res_fa_paths,
            )
            out["Binding_Energy_dG"] = dg
            out["Binding_Energy_Error"] = energy_err
            out["Benchmark_Binding_Energy_dG"] = benchmark_ref_dg
            out["Benchmark_Binding_Energy_Error"] = benchmark_ref_energy_err
            if np.isfinite(dg) and np.isfinite(benchmark_ref_dg):
                out["Binding_Energy_Delta_vs_Ref"] = float(dg - benchmark_ref_dg)
                out["Binding_Energy_Better_Than_Ref"] = 1 if float(dg) < float(benchmark_ref_dg) else 0
            else:
                out["Binding_Energy_Delta_vs_Ref"] = np.nan
                out["Binding_Energy_Better_Than_Ref"] = np.nan
        elif do_all and compute_energy:
            out["Binding_Energy_dG"] = np.nan
            out["Binding_Energy_Error"] = ""
            out["Benchmark_Binding_Energy_dG"] = benchmark_ref_dg
            out["Benchmark_Binding_Energy_Error"] = benchmark_ref_energy_err
            out["Binding_Energy_Delta_vs_Ref"] = np.nan
            out["Binding_Energy_Better_Than_Ref"] = np.nan
        elif do_all and not compute_energy:
            out["Binding_Energy_dG"] = np.nan
            out["Binding_Energy_Error"] = ""
            out["Benchmark_Binding_Energy_dG"] = np.nan
            out["Benchmark_Binding_Energy_Error"] = ""
            out["Binding_Energy_Delta_vs_Ref"] = np.nan
            out["Binding_Energy_Better_Than_Ref"] = np.nan

        return out
    except Exception as e:
        out["Error"] = str(e)
        return out


def _score_reference_energy(meta):
    return _compute_binding_energy_for_ligand_chain(
        struct_path=meta["Benchmark_Path"], ligand_chain_id=meta["Benchmark_Ligand_Chain"],
        bonds_path=meta["Benchmark_Bonds_Txt"], relax=meta["Energy_Relax"],
        extra_res_fa_paths=meta["Extra_Res_Fa_Paths"],
    )


def _prepare_design_ligand(task):
    path = task["design_path"]
    chain, length = _pick_ligand_chain(
        path, eval_source=task["eval_source"], peptide_chain=task.get("peptide_chain"),
    )
    if chain is None:
        raise ValueError("No amino-acid chain found")
    os.makedirs(task["tmp_dir"], exist_ok=True)
    ligand_path = os.path.join(task["tmp_dir"], f"{_safe_name(path)}__ligand.pdb")
    if not _extract_chain_to_pdb(path, chain, ligand_path):
        raise ValueError(f"Failed to extract ligand chain {chain}")
    return {"peptide_chain": chain, "ligand_length": length, "ligand_path": ligand_path}


def _energy_bond_endpoints(bond):
    return tuple((int(bond[f'res{i}']), bond[f'atom{i}'].upper()) for i in (1, 2))


def _valid_energy_bonds(record, link_csv):
    """Resolve broken or conflicting declarations using observed bond distances."""
    structure = _get_parser_by_ext(record['structure_path']).get_structure('design', record['structure_path'])
    residues = [r for r in structure[0][record['peptide_chain']] if is_aa(r, standard=False)]
    with open(link_csv, newline='') as handle:
        rules = list(csv.DictReader(handle))
    supported = []
    for bond in record['bonds']:
        endpoints = _energy_bond_endpoints(bond)
        if any(not 1 <= position <= len(residues) for position, _ in endpoints):
            raise ValueError('Manifest bond position is outside peptide length')
        (p1, a1), (p2, a2) = endpoints
        r1, r2 = residues[p1 - 1], residues[p2 - 1]
        if a1 not in r1 or a2 not in r2:
            raise ValueError(f'Missing atom in declared energy bond {bond}')
        distance = float(r1[a1] - r2[a2])
        for first, second, atom1, atom2 in ((r1, r2, a1, a2), (r2, r1, a2, a1)):
            refs = [float(rule['avg_distance']) for rule in rules
                    if rule['atom1'] == atom1 and rule['atom2'] == atom2
                    and rule['res1'].upper() in (first.resname, 'ALL')
                    and rule['res2'].upper() in (second.resname, 'ALL') and rule['avg_distance']]
            if any(abs(distance - ref) <= 0.2 for ref in refs):
                supported.append(bond)
                break
    return supported


def _score_design_energy(task):
    path = task["design_path"]
    chain, _ = _pick_ligand_chain(path, eval_source=task["eval_source"], peptide_chain=task.get("peptide_chain"))
    if chain is None:
        return float("nan"), "No amino-acid chain found", 'unknown'
    bonds_path = task.get('bonds_path') or _find_bonds_txt_for_structure(path)
    record = task.get('design_record') or {}
    bonds = record.get('bonds', [])
    scope = 'declared' if record.get('topology_status') == 'known' else 'unverified'
    endpoints = Counter(e for bond in bonds for e in _energy_bond_endpoints(bond))
    conflict = any(count > 1 for count in endpoints.values())
    open_candidate = record.get('structure_stage') == 'closure_failed_candidate'
    if conflict or open_candidate:
        valid = _valid_energy_bonds(record, task['link_csv'])
        counts = Counter(e for bond in valid for e in _energy_bond_endpoints(bond))
        if any(counts[e] != 1 for e, count in endpoints.items() if count > 1):
            return float('nan'), 'Cannot resolve conflicting bond endpoints from structure', 'ambiguous'
        if valid != bonds:
            # A coordinate-only precursor can be rescored without reintroducing its
            # failed bond. Reject other files if annotations could reintroduce it.
            structure_path = Path(path)
            if structure_path.suffix.lower() != '.pdb':
                return float('nan'), 'Cannot override bonded annotations in this structure format', 'ambiguous'
            with structure_path.open() as handle:
                if any((line.startswith('LINK  ') and chain in (line[21:22], line[51:52])) or
                       (line.startswith('SSBOND') and chain in (line[15:16], line[29:30])) or
                       line.startswith('CONECT') for line in handle):
                    return float('nan'), 'Conflicting covalent annotations in design PDB', 'ambiguous'
            bonds_path = _manifest_bonds_csv({**record, 'bonds': valid},
                                            Path(task['tmp_dir']) / (_safe_name(path) + '_energy_bonds.csv'))
            scope = 'geometry_resolved' if valid else 'open_candidate'
    dg, error = _compute_binding_energy_for_ligand_chain(
        struct_path=path, ligand_chain_id=chain, relax=task["energy_relax"],
        bonds_path=bonds_path,
        extra_res_fa_paths=task.get("extra_res_fa_paths"),
    )
    return dg, error, scope


def _score_novelty_job(job):
    from BondFlow.experiment.model_eval.benchmark_metrics import search_novelty

    return search_novelty(job["record"], job["options"], job["directory"])


def _score_pooled(tasks_to_run, all_tasks, existing_df, benchmark_meta, *, workers,
                  pair_workers, usalign, compute_energy, pairwise, novelty_jobs):
    """Schedule CPU work as soon as its inputs are available."""
    by_target = defaultdict(list)
    for task in all_tasks:
        by_target[task["benchmark_name"]].append(task)
    design_scores = defaultdict(dict)
    energy_scores = {}
    pair_scores = defaultdict(list)
    prepared = {_task_key_from_task(task): task for task in tasks_to_run}
    ready_ligands = defaultdict(set)
    queued_pairs = set()
    queues = {
        "reference": [
            CPUJob(target, _score_reference_energy, (benchmark_meta[target],))
            for target in by_target if compute_energy
        ],
        "extract": [CPUJob(key, _prepare_design_ligand, (task,))
                    for key, task in prepared.items()],
        "geometry": [],
        "energy": [],
        "novelty": [
            CPUJob(job["receipt"], _score_novelty_job, (job,), slots=job["options"]["threads"])
            for job in novelty_jobs
        ],
        "pair": [],
    }
    logger = logging.getLogger("benchmark_eval")
    completed_count = [0]
    for task in tasks_to_run:
        key = _task_key_from_task(task)
        if task["compute_energy"] and {"all", "energy"}.intersection(task["task_types"]):
            queues["energy"].append(CPUJob(key, _score_design_energy, (task,)))

    def queue_ready_pairs(target, path):
        if not pairwise:
            return
        for other in sorted(ready_ligands[target]):
            pair = tuple(sorted((path, other)))
            if path == other or pair in queued_pairs:
                continue
            queued_pairs.add(pair)
            queues["pair"].append(CPUJob((target, *pair), run_usalign, (*pair, usalign)))
        ready_ligands[target].add(path)

    rerun_keys = set(prepared)
    if pairwise and existing_df is not None and not existing_df.empty:
        valid_existing = existing_df
        if "Error" in valid_existing:
            valid_existing = valid_existing[valid_existing["Error"].isna()]
        for _, row in valid_existing.iterrows():
            key = (str(row.get("Benchmark", "")), str(row.get("Design_Path", "")))
            path = row.get("Ligand_PDB")
            if (key not in rerun_keys and key[0] in by_target and isinstance(path, str)
                    and os.path.isfile(path)):
                queue_ready_pairs(key[0], path)

    def completed(kind, key, future):
        completed_count[0] += 1
        try:
            result = future.result()
        except Exception as exc:
            error = _compact_error_message(exc)
            if kind in {"extract", "geometry"}:
                result = {"Benchmark": key[0], "Design_Path": key[1], "Error": error}
            elif kind == "novelty":
                result = {"status": "error", "error": error, "max_qtm": None, "novelty": None}
            elif kind == "pair":
                result = (key[1], key[2], None, None, None)
            elif kind == "energy":
                result = (float("nan"), error, 'unverified')
            else:
                result = (float("nan"), error)
        if kind == "reference":
            benchmark_meta[key].update(Benchmark_Binding_Energy_dG=result[0],
                                       Benchmark_Binding_Energy_Error=result[1])
        elif kind == "extract":
            target, path = key
            task = prepared[key]
            if result.get("Error"):
                design_scores[target][path] = result
            else:
                geometry_task = {
                    **task, "peptide_chain": result["peptide_chain"],
                    "prepared_ligand_pdb": result["ligand_path"],
                    "prepared_ligand_length": result["ligand_length"], "compute_energy": False,
                }
                queues["geometry"].append(
                    CPUJob(key, _evaluate_design_task, (geometry_task,))
                )
                queue_ready_pairs(target, result["ligand_path"])
        elif kind == "geometry":
            target, path = key
            design_scores[target][path] = result
        elif kind == "energy":
            energy_scores[key] = result
        elif kind == "novelty":
            atomic_json(key, result)
        elif kind == "pair":
            target, a, b = key
            tm1, tm2 = result[-2:]
            tm_mean = np.nanmean([tm1 if tm1 is not None else np.nan,
                                  tm2 if tm2 is not None else np.nan]) if tm1 is not None or tm2 is not None else np.nan
            pair_scores[target].append(dict(Benchmark=target, Ligand_A=a, Ligand_B=b,
                                            TMscore_A_to_B=tm1, TMscore_B_to_A=tm2, TMscore_Mean=tm_mean))
        if completed_count[0] % 20 == 0:
            logger.info("CPU pool progress: %d tasks completed", completed_count[0])

    run_cpu_pool(queues, workers, pair_workers, completed)
    logger.info("CPU pool complete: %d tasks", completed_count[0])
    rows = []
    for task in tasks_to_run:
        target, path = key = _task_key_from_task(task)
        row = design_scores[target][path]
        if key in energy_scores:
            dg, error, scope = energy_scores[key]
            ref = benchmark_meta[target].get("Benchmark_Binding_Energy_dG", np.nan)
            ref_error = benchmark_meta[target].get("Benchmark_Binding_Energy_Error", "")
            comparable = np.isfinite(dg) and np.isfinite(ref)
            row.update(Binding_Energy_dG=dg, Binding_Energy_Error=error,
                       Binding_Energy_Topology=scope,
                       Binding_Energy_Status=('ok' if np.isfinite(dg) else
                                              'unsupported' if ('variant' in error and 'SIDECHAIN_CONJUGATION' in error
                                                                and 'Unable to find desired residue' in error) else 'error'),
                       Benchmark_Binding_Energy_dG=ref, Benchmark_Binding_Energy_Error=ref_error,
                       Binding_Energy_Delta_vs_Ref=float(dg - ref) if comparable else np.nan,
                       Binding_Energy_Better_Than_Ref=int(dg < ref) if comparable else np.nan)
        rows.append(row)
    return rows, pair_scores


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate benchmark complexes vs BondFlow designs at design-level, benchmark-level, and global-level."
    )
    parser.add_argument("--benchmark_dir", required=True, help="Benchmark structures directory")
    parser.add_argument("--design_dir", required=True, help="Design structures root directory")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument(
        "--eval_source",
        type=str,
        default="bondflow",
        choices=sorted(EVAL_SOURCES),
        help="Model source label; explicit manifest peptide chain takes priority.",
    )
    parser.add_argument("--design_manifest", help="Canonical JSONL manifest with target_id, structure_path and peptide_chain")
    parser.add_argument("--reference_chains", help="JSON mapping target ID to reference peptide chain")
    parser.add_argument("--task_types", default="all", help="Metrics for new rows: all,tm,bond,energy,composition")
    parser.add_argument("--usalign_path", default="USalign", help="USalign/TMalign executable path")
    parser.add_argument(
        "--link_csv",
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config", "link.csv")),
        help="BondFlow link.csv path used by eval_bonds",
    )
    parser.add_argument("--num_workers", type=int, default=8, help="Process count for design-level evaluation")
    parser.add_argument("--pair_workers", type=int, default=8, help="Maximum pairwise TM jobs in the CPU pool")
    parser.add_argument("--skip_pairwise_tm", action="store_true",
                        help="Compute design-to-reference TM but omit design-design pairwise TM")
    parser.add_argument("--novelty_jobs", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--design_subdir",
        type=str,
        default=None,
        help="Only evaluate design files under this subdirectory name (e.g., post_refine)",
    )
    parser.add_argument(
        "--bond_scope",
        type=str,
        default="ligand_internal",
        choices=["all", "ligand_internal", "ligand_related"],
        help="Bond analysis scope: all bonds, ligand internal only, or bonds involving ligand chain",
    )
    parser.add_argument(
        "--reuse_existing_design_metrics",
        action="store_true",
        help="Reuse existing design_level_metrics.csv and only recompute selected/missing tasks",
    )
    parser.add_argument(
        "--rerun_benchmarks",
        type=str,
        default=None,
        help="Comma-separated benchmark names to force recomputation (e.g., 4k1e,6n7q)",
    )
    parser.add_argument(
        "--rerun_task_types",
        type=str,
        default="all",
        help="Comma-separated task types to recompute: all,tm,bond,energy,composition",
    )
    parser.add_argument("--prefer_dssp", action="store_true", help="Use DSSP first for secondary structure")
    parser.add_argument("--compute_energy", action="store_true", help="Compute PyRosetta binding dG")
    parser.add_argument(
        "--energy_relax",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run FastRelax before energy (default: enabled; use --no-energy_relax to disable)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger("benchmark_eval")
    eval_source = str(args.eval_source).strip().lower()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_ligand_dir = output_dir / "tmp_ligands"
    tmp_ligand_dir.mkdir(parents=True, exist_ok=True)

    benchmark_files = _collect_structure_files(args.benchmark_dir)
    manifest_rows = []
    if args.design_manifest:
        manifest_parent = Path(args.design_manifest).resolve().parent
        manifest_rows = [json.loads(line) for line in Path(args.design_manifest).read_text().splitlines() if line.strip()]
        for row in manifest_rows:
            if row.get("structure_path"):
                row["structure_path"] = str((manifest_parent / row["structure_path"]).resolve())
        manifest_rows = [r for r in manifest_rows if r.get("status", "ok") == "ok"]
    manifest_by_path = {r["structure_path"]: r for r in manifest_rows}
    reference_chains = json.loads(Path(args.reference_chains).read_text()) if args.reference_chains else {}
    design_files = list(manifest_by_path) if args.design_manifest else _collect_structure_files(args.design_dir)
    if args.design_subdir:
        design_files = _filter_design_files_by_subdir(
            design_files=design_files,
            design_root=args.design_dir,
            subdir_keyword=args.design_subdir,
        )
    if not benchmark_files:
        raise ValueError(f"No structure files found in benchmark_dir: {args.benchmark_dir}")
    if not design_files:
        raise ValueError(
            f"No structure files found in design_dir: {args.design_dir}"
            + (f" (after --design_subdir filter: {args.design_subdir})" if args.design_subdir else "")
        )

    logger.info("Found %d benchmark structures, %d design structures", len(benchmark_files), len(design_files))
    logger.info("Evaluation source mode: %s", eval_source)
    if args.design_subdir:
        logger.info("Design file filter enabled: subdir keyword = %s", args.design_subdir)
    rerun_benchmarks = _parse_csv_list_arg(args.rerun_benchmarks)
    rerun_task_types = _parse_task_types_arg(args.rerun_task_types)
    if "energy" in rerun_task_types and not args.compute_energy:
        logger.warning("--rerun_task_types includes energy but --compute_energy was not set; auto-enabling --compute_energy.")
        args.compute_energy = True
    if rerun_benchmarks:
        logger.info("Force rerun benchmarks: %s", ",".join(sorted(rerun_benchmarks)))
    elif rerun_task_types != {"all"}:
        logger.info("No --rerun_benchmarks specified; rerun_task_types will apply to all mapped benchmarks.")
    logger.info("Rerun task types: %s", ",".join(sorted(rerun_task_types)))

    benchmark_meta = {}
    tasks = []
    mapping_rows = []

    for bpath in benchmark_files:
        bname = os.path.splitext(os.path.basename(bpath))[0]
        try:
            b_chain, b_len = _pick_ligand_chain(bpath, eval_source=eval_source, peptide_chain=reference_chains.get(bname))
            if b_chain is None:
                logger.warning("Skip benchmark %s: no amino-acid chain", bname)
                continue
            extra_res_fa_paths = []
            b_ligand_pdb = str(tmp_ligand_dir / f"benchmark__{_safe_name(bname)}__ligand.pdb")
            ok = _extract_chain_to_pdb(bpath, b_chain, b_ligand_pdb)
            if not ok:
                logger.warning("Skip benchmark %s: failed to extract chain %s", bname, b_chain)
                continue
            b_aa, b_ss = _extract_chain_aa_ss_counts(bpath, b_chain, prefer_dssp=args.prefer_dssp)
            b_bonds_path = _find_bonds_txt_for_structure(bpath)
            benchmark_meta[bname] = {
                "Eval_Source": eval_source,
                "Benchmark_Path": bpath,
                "Benchmark_Ligand_Chain": b_chain,
                "Benchmark_Ligand_Length": b_len,
                "Benchmark_Ligand_PDB": b_ligand_pdb,
                "Benchmark_AA_Counter": b_aa,
                "Benchmark_SS_Counter": b_ss,
                "Benchmark_Bonds_Txt": b_bonds_path if b_bonds_path else "",
                "Energy_Relax": args.energy_relax,
                "Extra_Res_Fa_Paths": extra_res_fa_paths,
            }
        except Exception as e:
            logger.warning("Skip benchmark %s due to setup error: %s", bname, e)
            continue

        matched_designs = ([r["structure_path"] for r in manifest_rows if r["target_id"] == bname]
                           if args.design_manifest else _match_designs_for_benchmark(bname, args.design_dir, design_files))
        logger.info("Benchmark %s matched %d design files", bname, len(matched_designs))
        for dpath in matched_designs:
            mapping_rows.append({"Benchmark": bname, "Benchmark_Path": bpath, "Design_Path": dpath})
            manifest_bonds = (_manifest_bonds_csv(manifest_by_path[dpath],
                              tmp_ligand_dir / bname / (_safe_name(dpath) + '_bonds.csv'))
                              if dpath in manifest_by_path else None)
            tasks.append(
                {
                    "eval_source": eval_source,
                    "benchmark_name": bname,
                    "benchmark_ligand_pdb": b_ligand_pdb,
                    "design_path": dpath,
                    "peptide_chain": manifest_by_path.get(dpath, {}).get("peptide_chain"),
                    "design_record": manifest_by_path.get(dpath),
                    "bonds_path": manifest_bonds,
                    "tmp_dir": str(tmp_ligand_dir / bname),
                    "usalign_path": args.usalign_path,
                    "link_csv": args.link_csv,
                    "prefer_dssp": args.prefer_dssp,
                    "compute_energy": args.compute_energy,
                    "energy_relax": args.energy_relax,
                    "bond_scope": args.bond_scope,
                    "extra_res_fa_paths": benchmark_meta[bname].get("Extra_Res_Fa_Paths", []),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mapping_rows).to_csv(output_dir / "benchmark_design_mapping.csv", index=False)
    logger.info("Prepared %d benchmark-design evaluation tasks", len(tasks))
    if not tasks:
        logger.warning("No benchmark-design tasks were generated. Please check folder organization.")
        return

    design_csv = output_dir / "design_level_metrics.csv"
    existing_df, existing_keys = (None, set())
    if args.reuse_existing_design_metrics:
        existing_df, existing_keys = _load_existing_design_metrics(design_csv, logger)

    tasks_to_run = _select_tasks_to_run(
        tasks=tasks,
        reuse_existing=args.reuse_existing_design_metrics,
        existing_keys=existing_keys,
        rerun_benchmarks=rerun_benchmarks,
        rerun_task_types=rerun_task_types,
    )
    logger.info("Tasks to execute now: %d", len(tasks_to_run))

    active_task_types = rerun_task_types if args.reuse_existing_design_metrics else _parse_task_types_arg(args.task_types)
    skip_pairwise_tm = args.skip_pairwise_tm or (("tm" not in active_task_types) and ("all" not in active_task_types))
    new_task_types = _parse_task_types_arg(args.task_types)
    task_specs = [
        {**t, "task_types": rerun_task_types
         if args.reuse_existing_design_metrics and _task_key_from_task(t) in existing_keys else new_task_types}
        for t in tasks_to_run
    ]
    novelty_jobs = json.loads(args.novelty_jobs.read_text()) if args.novelty_jobs else []
    logger.info("CPU pool: %d slots; %d design jobs, %d Foldseek searches; pairwise TM %s",
                args.num_workers, len(task_specs), len(novelty_jobs),
                "off" if skip_pairwise_tm else "on")
    results, pair_scores = _score_pooled(
        task_specs, tasks, existing_df, benchmark_meta, workers=args.num_workers,
        pair_workers=args.pair_workers, usalign=args.usalign_path, compute_energy=args.compute_energy,
        pairwise=not skip_pairwise_tm, novelty_jobs=novelty_jobs,
    )

    run_df = pd.DataFrame(results)
    design_df = _merge_results_with_existing(
        existing_df=existing_df,
        run_df=run_df,
        all_tasks=tasks,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    design_df.to_csv(design_csv, index=False)
    logger.info("Saved design-level metrics: %s", design_csv)

    # Pairwise TM / Ligand_Diversity only depends on TMscore pairwise results.
    # If user reruns only non-TM task types (e.g., bond/energy), reuse the existing
    # positive diversity (1 - mean pairwise TM). Older summaries stored its negative.
    existing_ligand_div_by_bench: Dict[str, float] = {}
    if skip_pairwise_tm:
        old_bench_csv = output_dir / "benchmark_level_summary.csv"
        if old_bench_csv.exists():
            try:
                old_bench_df = pd.read_csv(old_bench_csv)
                diversity_col = "Ligand_Diversity_MeanPairTM"
                sign = 1.0
                if diversity_col not in old_bench_df.columns:
                    diversity_col = "Ligand_Diversity_MeanPairTM_minus1"
                    sign = -1.0
                if "Benchmark" in old_bench_df.columns and diversity_col in old_bench_df.columns:
                    existing_ligand_div_by_bench = {
                        str(k): sign * float(v) if pd.notna(v) else float("nan")
                        for k, v in zip(
                            old_bench_df["Benchmark"].astype(str).tolist(),
                            old_bench_df[diversity_col].tolist(),
                        )
                    }
                else:
                    logger.warning("Old benchmark summary missing required columns; cannot reuse Ligand diversity.")
            except Exception as e:
                logger.warning("Failed to load old benchmark summary for Ligand diversity reuse: %s", e)

    pair_rows = []
    benchmark_rows = []
    for bname, group in design_df.groupby("Benchmark"):
        meta = benchmark_meta.get(bname, {})
        valid_group = group[group["Error"].isna()] if "Error" in group.columns else group
        n_total = len(group)
        n_valid = len(valid_group)

        ligand_tm_div = float("nan")
        if skip_pairwise_tm:
            ligand_tm_div = existing_ligand_div_by_bench.get(bname, float("nan"))
        elif pair_scores.get(bname):
            pairs = sorted(pair_scores[bname], key=lambda row: (row["Ligand_A"], row["Ligand_B"]))
            avg_pair_tm = pd.Series([row["TMscore_Mean"] for row in pairs]).mean()
            ligand_tm_div = float(1.0 - avg_pair_tm)
            pair_rows.extend(pairs)

        cycl_success_rate = float(valid_group["Cyclization_Success"].dropna().mean()) if "Cyclization_Success" in valid_group.columns else float("nan")
        closure_edge_passed = (float(valid_group["Closure_Edge_Passed"].dropna().sum())
                               if "Closure_Edge_Passed" in valid_group.columns else float("nan"))
        closure_edge_total = (float(valid_group["Closure_Edge_Total"].dropna().sum())
                              if "Closure_Edge_Total" in valid_group.columns else float("nan"))
        closure_edge_rate = (closure_edge_passed / closure_edge_total
                             if math.isfinite(closure_edge_passed)
                             and math.isfinite(closure_edge_total)
                             and closure_edge_total > 0 else float("nan"))
        bond_type_counts = {}
        for bt in BOND_TYPES:
            col = f"BondType_{bt}_Has"
            bond_type_counts[bt] = int(valid_group[col].fillna(0).sum()) if col in valid_group.columns else 0
        richness = int(sum(1 for v in bond_type_counts.values() if v > 0))
        total_type_hits = float(sum(bond_type_counts.values()))
        if total_type_hits > 0:
            probs = [v / total_type_hits for v in bond_type_counts.values() if v > 0]
            cycl_shannon = float(-sum(p * math.log(p + 1e-12) for p in probs))
        else:
            cycl_shannon = float("nan")

        design_aa_counter = Counter()
        design_ss_counter = Counter()
        for _, row in valid_group.iterrows():
            for aa in AA20:
                design_aa_counter[aa] += int(row.get(f"AA_Count_{aa}", 0) or 0)
            for s in SS3:
                design_ss_counter[s] += int(row.get(f"SS_Count_{s}", 0) or 0)

        ref_aa_counter = meta.get("Benchmark_AA_Counter", Counter())
        ref_ss_counter = meta.get("Benchmark_SS_Counter", Counter())
        design_aa_freq = _to_freq(design_aa_counter, AA20)
        ref_aa_freq = _to_freq(ref_aa_counter, AA20)
        design_ss_freq = _to_freq(design_ss_counter, SS3)
        ref_ss_freq = _to_freq(ref_ss_counter, SS3)
        aa_div = _divergence_metrics(design_aa_freq, ref_aa_freq, AA20)
        ss_div = _divergence_metrics(design_ss_freq, ref_ss_freq, SS3)

        row = {
            "Benchmark": bname,
            "Benchmark_Path": meta.get("Benchmark_Path", ""),
            "Benchmark_Ligand_Chain": meta.get("Benchmark_Ligand_Chain", ""),
            "Benchmark_Ligand_Length": meta.get("Benchmark_Ligand_Length", np.nan),
            "Benchmark_Binding_Energy_dG": meta.get("Benchmark_Binding_Energy_dG", np.nan),
            "Benchmark_Binding_Energy_Error": meta.get("Benchmark_Binding_Energy_Error", ""),
            "Num_Designs_Total": n_total,
            "Num_Designs_Valid": n_valid,
            "Cyclization_Success_Rate": cycl_success_rate,
            "Closure_Edge_Passed": closure_edge_passed,
            "Closure_Edge_Total": closure_edge_total,
            "Closure_Edge_Pass_Rate": closure_edge_rate,
            "Cyclization_Type_Richness": richness,
            "Cyclization_Type_Shannon": cycl_shannon,
            "Binding_Energy_Mean": float(valid_group["Binding_Energy_dG"].dropna().mean()) if "Binding_Energy_dG" in valid_group.columns else float("nan"),
            "Binding_Energy_Median": float(valid_group["Binding_Energy_dG"].dropna().median()) if "Binding_Energy_dG" in valid_group.columns else float("nan"),
            "Binding_Energy_Delta_vs_Ref_Mean": float(valid_group["Binding_Energy_Delta_vs_Ref"].dropna().mean()) if "Binding_Energy_Delta_vs_Ref" in valid_group.columns else float("nan"),
            "Binding_Energy_Delta_vs_Ref_Median": float(valid_group["Binding_Energy_Delta_vs_Ref"].dropna().median()) if "Binding_Energy_Delta_vs_Ref" in valid_group.columns else float("nan"),
            "Binding_Energy_Better_Than_Ref_Rate": float(valid_group["Binding_Energy_Better_Than_Ref"].dropna().mean()) if "Binding_Energy_Better_Than_Ref" in valid_group.columns else float("nan"),
            "TMscore_to_Ref_Mean": float(valid_group["TMscore_Mean"].dropna().mean()) if "TMscore_Mean" in valid_group.columns else float("nan"),
            "TMscore_to_Ref_Median": float(valid_group["TMscore_Mean"].dropna().median()) if "TMscore_Mean" in valid_group.columns else float("nan"),
            "Ligand_Diversity_MeanPairTM": ligand_tm_div,
            "Bond_AUC_Mean": float(valid_group["Bond_AUC"].dropna().mean()) if "Bond_AUC" in valid_group.columns else float("nan"),
            "Bond_F1_Mean": float(valid_group["Bond_F1"].dropna().mean()) if "Bond_F1" in valid_group.columns else float("nan"),
        }

        for bt in BOND_TYPES:
            row[f"Cyclization_Type_Count_{bt}"] = bond_type_counts[bt]
        for s in SS3:
            row[f"Design_SS_Freq_{s}"] = design_ss_freq[s]
            row[f"Ref_SS_Freq_{s}"] = ref_ss_freq[s]
            row[f"SS_Freq_Diff_{s}"] = design_ss_freq[s] - ref_ss_freq[s]
        for aa in AA20:
            row[f"Design_AA_Freq_{aa}"] = design_aa_freq[aa]
            row[f"Ref_AA_Freq_{aa}"] = ref_aa_freq[aa]
            row[f"AA_Freq_Diff_{aa}"] = design_aa_freq[aa] - ref_aa_freq[aa]
        for k, v in ss_div.items():
            row[f"SS_{k}"] = v
        for k, v in aa_div.items():
            row[f"AA_{k}"] = v

        benchmark_rows.append(row)

    benchmark_df = pd.DataFrame(benchmark_rows).sort_values("Benchmark")
    benchmark_csv = output_dir / "benchmark_level_summary.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark_df.to_csv(benchmark_csv, index=False)
    logger.info("Saved benchmark-level summary: %s", benchmark_csv)

    if pair_rows:
        pair_csv = output_dir / "design_ligand_pairwise_tm.csv"
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(pair_rows).to_csv(pair_csv, index=False)
        logger.info("Saved pairwise design-ligand TM table: %s", pair_csv)

    global_row = {
        "Num_Benchmarks": int(benchmark_df["Benchmark"].nunique()) if not benchmark_df.empty else 0,
        "Num_Designs_Total": int(len(design_df)),
        "Num_Designs_Valid": int(design_df["Error"].isna().sum()) if "Error" in design_df.columns else int(len(design_df)),
        "Global_Cyclization_Success_Rate": float(design_df["Cyclization_Success"].dropna().mean()) if "Cyclization_Success" in design_df.columns else float("nan"),
        "Global_Closure_Edge_Passed": float(design_df["Closure_Edge_Passed"].dropna().sum()) if "Closure_Edge_Passed" in design_df.columns else float("nan"),
        "Global_Closure_Edge_Total": float(design_df["Closure_Edge_Total"].dropna().sum()) if "Closure_Edge_Total" in design_df.columns else float("nan"),
        "Global_Binding_Energy_Mean": float(design_df["Binding_Energy_dG"].dropna().mean()) if "Binding_Energy_dG" in design_df.columns else float("nan"),
        "Global_Binding_Energy_Delta_vs_Ref_Mean": float(design_df["Binding_Energy_Delta_vs_Ref"].dropna().mean()) if "Binding_Energy_Delta_vs_Ref" in design_df.columns else float("nan"),
        "Global_Binding_Energy_Better_Than_Ref_Rate": float(design_df["Binding_Energy_Better_Than_Ref"].dropna().mean()) if "Binding_Energy_Better_Than_Ref" in design_df.columns else float("nan"),
        "Global_TMscore_to_Ref_Mean": float(design_df["TMscore_Mean"].dropna().mean()) if "TMscore_Mean" in design_df.columns else float("nan"),
        "Global_Bond_AUC_Mean": float(design_df["Bond_AUC"].dropna().mean()) if "Bond_AUC" in design_df.columns else float("nan"),
        "Global_Bond_F1_Mean": float(design_df["Bond_F1"].dropna().mean()) if "Bond_F1" in design_df.columns else float("nan"),
        "Benchmark_Average_of_Ligand_Diversity": float(benchmark_df["Ligand_Diversity_MeanPairTM"].dropna().mean()) if not benchmark_df.empty else float("nan"),
    }
    global_row["Global_Closure_Edge_Pass_Rate"] = (
        global_row["Global_Closure_Edge_Passed"] / global_row["Global_Closure_Edge_Total"]
        if math.isfinite(global_row["Global_Closure_Edge_Passed"])
        and math.isfinite(global_row["Global_Closure_Edge_Total"])
        and global_row["Global_Closure_Edge_Total"] > 0 else float("nan")
    )
    global_csv = output_dir / "global_summary.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([global_row]).to_csv(global_csv, index=False)
    logger.info("Saved global summary: %s", global_csv)
    logger.info("All done.")


if __name__ == "__main__":
    main()
