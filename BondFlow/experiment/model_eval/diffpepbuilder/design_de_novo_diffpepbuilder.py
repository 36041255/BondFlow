#!/usr/bin/env python3
"""
De Novo 设计（DiffPepBuilder benchmark adapter）：
- 输入：复合物 PDB（2-3 条链），最短链视作 ligand，其他为 receptor
- 任务：每个 PDB 生成 num_designs 条设计，支持多 GPU 并行（进程级）
- 输出：
    <out_root>/
      _case_summary.csv
      _design_summary.csv
      <pdb_id>/
        design_XXX_seedYYY.pdb
        design_XXX_seedYYY.error.txt (失败时)

"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import traceback

from Bio import PDB
from Bio.PDB import NeighborSearch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from BondFlow.experiment.model_eval.benchmark_gpu_pool import run_gpu_pool


# -------------------------
# 数据结构
# -------------------------
_LD_PRELOAD_FIX_LIBSTDCXX = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"


def _ensure_ld_preload(env: Dict[str, str]) -> None:
    """
    Ensure `LD_PRELOAD` includes system libstdc++.

    Some optional postprocess dependencies (e.g. openmm) may fail to import in
    the conda env due to missing GLIBCXX symbols, which would cause
    postprocess to be skipped and no *_final.pdb to be produced.
    """
    cur = env.get("LD_PRELOAD", "")
    if not cur:
        env["LD_PRELOAD"] = _LD_PRELOAD_FIX_LIBSTDCXX
        return

    # Keep existing LD_PRELOAD but make sure the required libstdc++ is present.
    parts = [p for p in cur.split(":") if p]
    if _LD_PRELOAD_FIX_LIBSTDCXX not in parts:
        env["LD_PRELOAD"] = _LD_PRELOAD_FIX_LIBSTDCXX + ":" + cur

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
    target_binder_length: int
    design_index: int
    seed: int


# -------------------------
# 基础工具
# -------------------------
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
        raise ValueError("需要至少 2 条含肽/蛋白残基的链（用于 ligand+receptor）")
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
        raise ValueError(f"Ligand 链 {ligand_chain_id} 无重原子")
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
        raise ValueError("无可用 receptor 链")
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


def _collect_pdb_files(input_path: Path, recursive: bool = False) -> List[Path]:
    p = input_path.resolve()
    if p.is_file():
        if p.suffix.lower() != ".pdb":
            raise ValueError(f"输入必须是 .pdb 文件: {p}")
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"输入路径不存在: {p}")
    return sorted(p.rglob("*.pdb") if recursive else p.glob("*.pdb"))


# -------------------------
# 核心：单任务执行（占位）
# -------------------------
def _write_placeholder_pdb(path: Path, binder_len: int, seed: int) -> None:
    """
    写一个最小化的 PDB 占位文件（含 REMARK），以便验通道/目录结构。
    注意：不包含真实坐标，后续请用真实模型生成替换。
    """
    text = [
        f"REMARK DIFFPEPBUILDER PLACEHOLDER PDB\n",
        f"REMARK binder_len={binder_len} seed={seed}\n",
        "END\n",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(text), encoding="utf-8")


def _now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _run_cmd_stream(
    cmd: List[str],
    *,
    cwd: Path,
    env: Dict[str, str],
    log_prefix: str,
) -> None:
    """运行子进程并实时打印 stdout/stderr。"""
    print(f"[{_now_str()}] {log_prefix} CMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"[{_now_str()}] {log_prefix} {line.rstrip()}", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)


class _ChainSelect(PDB.Select):
    def __init__(self, allowed_chain_ids: Sequence[str]):
        super().__init__()
        self.allowed = set(allowed_chain_ids)

    def accept_chain(self, chain):  # type: ignore[override]
        return 1 if chain.id in self.allowed else 0


def _write_receptor_only_pdb(src_pdb: str, dst_pdb: Path, receptor_chains: Sequence[str]) -> None:
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure("rec", src_pdb)
    io = PDB.PDBIO()
    io.set_structure(structure)
    io.save(str(dst_pdb), _ChainSelect(receptor_chains))


def _write_full_complex_with_ligand_as_A(
    src_pdb: str,
    dst_pdb: Path,
    ligand_chain_id: str,
    receptor_chains: Optional[Sequence[str]] = None,
) -> None:
    """
    Write the selected complex with ligand renamed to 'A' and receptor chains
    renamed to 'B','C',... for compatibility with DPB postprocess.
    """
    parser = PDB.PDBParser(QUIET=True)
    model = parser.get_structure("ori", src_pdb)[0]

    chains = list(model.get_chains())
    lig = [ch for ch in chains if ch.id == ligand_chain_id]
    if not lig:
        raise ValueError(f"Ligand chain '{ligand_chain_id}' not found in {src_pdb}")
    if receptor_chains is None:
        rec = [ch for ch in chains if ch.id != ligand_chain_id]
    else:
        chain_map = {ch.id: ch for ch in chains}
        rec = [chain_map[chain_id] for chain_id in receptor_chains]

    def _clone_chain(chain: PDB.Chain.Chain, new_id: str) -> PDB.Chain.Chain:
        new_chain = PDB.Chain.Chain(new_id)
        for res in chain.get_residues():
            new_chain.add(copy.deepcopy(res))
        return new_chain

    out_struct = PDB.Structure.Structure("ori_norm")
    out_model = PDB.Model.Model(0)
    out_model.add(_clone_chain(lig[0], "A"))
    for i, ch in enumerate(rec):
        out_model.add(_clone_chain(ch, chr(ord("B") + i)))
    out_struct.add(out_model)

    dst_pdb.parent.mkdir(parents=True, exist_ok=True)
    io = PDB.PDBIO()
    io.set_structure(out_struct)
    io.save(str(dst_pdb))


def _run_single_design(
    task: DesignTask,
    gpu_id: str,
    out_root: Path,
    diffpepbuilder_root: Path,
    enable_ss_bond: bool,
    max_ss_bond: int,
    entropy_threshold: float,
    samples_per_design: int,
    keep_tmp: bool = False,
) -> Dict[str, str]:
    """
    对接 DiffPepBuilder 官方 de novo 流程：
    1) process_receptor.py 预处理单个复合物
    2) run_inference.py 采样多个候选，且长度固定为 ligand 长度
    3) 拷贝产物到 <out_root>/<pdb_id>/design_xxx_seedyyy.pdb
    """
    case_dir = out_root / task.pdb_id
    tag = f"design_{task.design_index:03d}_seed{task.seed}"
    pdb_out = case_dir / f"{tag}.pdb"
    case_dir.mkdir(parents=True, exist_ok=True)

    if not diffpepbuilder_root.is_dir():
        raise FileNotFoundError(f"DiffPepBuilder 根目录不存在: {diffpepbuilder_root}")

    with tempfile.TemporaryDirectory(prefix=f"dpb_{task.pdb_id}_{task.design_index:03d}_") as tmpdir:
        tmp_root = Path(tmpdir)
        in_dir = tmp_root / "input_pdb"
        proc_dir = tmp_root / "processed"
        run_dir = tmp_root / "runs"
        in_dir.mkdir(parents=True, exist_ok=True)
        proc_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)

        # 用无下划线名字避免 DiffPepBuilder 中对 pdb_name 的截断逻辑影响
        safe_name = f"case{task.pdb_id.replace('_', '')}"
        local_pdb = in_dir / f"{safe_name}.pdb"
        # 仅保留 receptor 链，避免 process_receptor 在 lig_chain 模式下出现长度不一致
        _write_receptor_only_pdb(
            src_pdb=task.pdb_path,
            dst_pdb=local_pdb,
            receptor_chains=task.target_chains,
        )

        hotspot_str = ", ".join(task.hotspot_tokens)
        if not hotspot_str:
            # 若未识别到热点，给一个最小兜底避免空字段报错
            hotspot_str = f"{task.target_chains[0]}1"

        receptor_info = {
            safe_name: {
                # 使用热点模式；输入为 receptor-only PDB
                "hotspots": hotspot_str,
            }
        }
        receptor_info_path = tmp_root / "receptor_info.json"
        receptor_info_path.write_text(json.dumps(receptor_info, indent=2), encoding="utf-8")

        env = os.environ.copy()
        _ensure_ld_preload(env)
        env["BASE_PATH"] = str(diffpepbuilder_root.resolve())
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        # 防止上游依据 DDP 环境变量错误选择设备序号
        env["LOCAL_RANK"] = "0"
        env["RANK"] = "0"
        env["WORLD_SIZE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        # 1) receptor preprocess
        cmd_proc = [
            "python",
            "experiments/process_receptor.py",
            "--pdb_dir", str(in_dir),
            "--write_dir", str(proc_dir),
            "--receptor_info_path", str(receptor_info_path),
        ]
        proc_prefix = f"[{task.pdb_id}#{task.design_index:03d}|gpu{gpu_id}|process]"
        try:
            _run_cmd_stream(
                cmd_proc,
                cwd=str(diffpepbuilder_root),
                env=env,
                log_prefix=proc_prefix,
            )
        except subprocess.CalledProcessError:
            # Some targets trigger ESM/pocket shape mismatch with explicit receptor_info.
            # Fallback to default preprocessing path in DiffPepBuilder.
            print(
                f"[{_now_str()}] {proc_prefix} primary preprocess failed; fallback without receptor_info_path",
                flush=True,
            )
            if proc_dir.exists():
                shutil.rmtree(proc_dir)
                proc_dir.mkdir(parents=True, exist_ok=True)
            cmd_proc_fallback = [
                "python",
                "experiments/process_receptor.py",
                "--pdb_dir", str(in_dir),
                "--write_dir", str(proc_dir),
            ]
            _run_cmd_stream(
                cmd_proc_fallback,
                cwd=str(diffpepbuilder_root),
                env=env,
                log_prefix=f"{proc_prefix}|fallback",
            )

        metadata_csv = proc_dir / "metadata_test.csv"
        if not metadata_csv.is_file():
            raise FileNotFoundError(f"预处理未产出 metadata_test.csv: {metadata_csv}")

        # 2) inference: sample multiple backbones at the ligand length
        L = int(task.target_binder_length)
        cmd_infer = [
            "python",
            "experiments/run_inference.py",
            f"data.val_csv_path={metadata_csv}",
            "experiment.use_ddp=False",
            "experiment.num_gpus=1",
            "experiment.eval_batch_size=1",
            f"inference.seed={int(task.seed)}",
            "data.num_repeat_per_eval_sample=1",
            f"inference.sampling.samples_per_length={int(samples_per_design)}",
            f"inference.sampling.min_length={L}",
            f"inference.sampling.max_length={L}",
            f"inference.ss_bond.build_ss_bond={'True' if enable_ss_bond else 'False'}",
            f"inference.ss_bond.max_ss_bond={int(max_ss_bond)}",
            f"inference.ss_bond.entropy_threshold={float(entropy_threshold)}",
            f"experiment.eval_dir={run_dir}",
        ]
        _run_cmd_stream(
            cmd_infer,
            cwd=str(diffpepbuilder_root),
            env=env,
            log_prefix=f"[{task.pdb_id}#{task.design_index:03d}|gpu{gpu_id}|infer]",
        )

        # 3) Postprocess every sampled backbone so a cyclizable candidate after
        # sample_0 can be selected instead of prematurely falling back to linear.
        generated = sorted(run_dir.rglob(f"*length_{L}_sample_*.pdb"))
        if not generated:
            # 兜底：有些版本命名可能不同，退化到任意 sample pdb
            generated = sorted(run_dir.rglob("*sample_*.pdb"))
        if not generated:
            raise RuntimeError(
                f"run_inference 未找到输出 PDB（长度={L}）"
            )
        length_dir = generated[-1].parent

        ori_dir = tmp_root / "ori_full"
        ori_dir.mkdir(parents=True, exist_ok=True)
        _write_full_complex_with_ligand_as_A(
            src_pdb=task.pdb_path,
            dst_pdb=ori_dir / f"{safe_name}.pdb",
            ligand_chain_id=task.ligand_chain,
            receptor_chains=task.target_chains,
        )

        cmd_post = [
            "python",
            "experiments/run_postprocess.py",
            "--in_pdbs", str(length_dir),
            "--ori_pdbs", str(ori_dir),
            "--nproc", "1",
        ]
        _run_cmd_stream(
            cmd_post,
            cwd=str(diffpepbuilder_root),
            env=env,
            log_prefix=f"[{task.pdb_id}#{task.design_index:03d}|gpu{gpu_id}|post]",
        )

        # Prefer a successfully cyclized disulfide candidate across all samples;
        # retain a linear candidate when no sampled backbone supports SS construction.
        finals = sorted(length_dir.glob(f"{safe_name}_length_{L}_sample_*_final.pdb"))
        if not finals:
            raise RuntimeError("run_postprocess 未产生 *_final.pdb")
        final_src, ss_bond_built = _select_final_structure(finals)
        shutil.copy2(final_src, pdb_out)
        topology_path = pdb_out.with_suffix('.topology.json')
        if topology_path.exists():
            topology_path.unlink()
        _write_topology_sidecar(pdb_out, ss_bond_built)

        if keep_tmp:
            keep_dir = case_dir / f"_tmp_{tag}"
            if keep_dir.exists():
                shutil.rmtree(keep_dir)
            shutil.copytree(tmp_root, keep_dir)

    return {
        "status": "ok",
        "target_binder_length": str(task.target_binder_length),
        "binder_len_model": str(task.target_binder_length),
        "length_match": "true",
        "ss_bond_built": "true" if ss_bond_built else "false",
        "final_source_name": final_src.name,
        "binder_seq": "",
        "output_pdb": str(pdb_out),
        "loss": "",
        "plddt_loss": "",
        "i_pae": "",
        "i_con": "",
        "error": "",
    }


def _select_final_structure(finals: Sequence[Path]) -> Tuple[Path, bool]:
    """Select the first disulfide-cyclized final, falling back to a linear one."""
    candidates = sorted(Path(path) for path in finals)
    cyclized = [path for path in candidates if "_ss_final.pdb" in path.name]
    if cyclized:
        return cyclized[0], True
    linear = [path for path in candidates if "_ss_final.pdb" not in path.name]
    if not linear:
        raise RuntimeError("No finalized peptide candidate was found")
    return linear[0], False


def _write_topology_sidecar(structure_path: Path, ss_bond_built: bool) -> None:
    """Persist DiffPepBuilder's closure outcome as peptide-local bond metadata."""
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure('diffpepbuilder_design', str(structure_path))
    model = structure[0]
    if 'A' not in model:
        return
    residues = [res for res in model['A'] if _is_peptide_residue(res)]
    bonds = []
    cysteines = [(i, residue) for i, residue in enumerate(residues, 1)
                 if residue.resname == 'CYS' and 'SG' in residue]
    for index, (i, first) in enumerate(cysteines):
        for j, second in cysteines[index + 1:]:
            distance = float(np.linalg.norm(first['SG'].coord - second['SG'].coord))
            if 1.7 <= distance <= 2.5:
                bonds.append({'res1': i, 'atom1': 'SG', 'res2': j,
                              'atom2': 'SG', 'type': 'disulfide'})
    if ss_bond_built and not bonds:
        return
    structure_path.with_suffix('.topology.json').write_text(
        json.dumps({'bonds': bonds, 'topology_source': 'diffpepbuilder'}, indent=2) + '\n',
        encoding='utf-8',
    )


def _run_worker(
    worker_id: int,
    gpu_id: str,
    tasks: Sequence[DesignTask],
    out_root: Path,
    task_runner_cfg: Dict[str, str | bool],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for task in tasks:
        print(
            f"[{_now_str()}] [design-start] worker={worker_id} gpu={gpu_id} "
            f"pdb={task.pdb_id} design={task.design_index:03d} seed={task.seed}",
            flush=True,
        )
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
            "target_binder_length": str(task.target_binder_length),
        }
        t0 = time.time()
        try:
            result = _run_single_design(
                task,
                gpu_id=gpu_id,
                out_root=out_root,
                diffpepbuilder_root=Path(task_runner_cfg["diffpepbuilder_root"]),
                enable_ss_bond=bool(task_runner_cfg["enable_ss_bond"]),
                max_ss_bond=int(task_runner_cfg["max_ss_bond"]),
                entropy_threshold=float(task_runner_cfg["entropy_threshold"]),
                samples_per_design=int(task_runner_cfg["samples_per_design"]),
                keep_tmp=bool(task_runner_cfg["keep_tmp"]),
            )
            elapsed = time.time() - t0
            rows.append({**row_base, **result, "runtime_sec": f"{elapsed:.4f}"})
            print(
                f"[{_now_str()}] [design-end] worker={worker_id} gpu={gpu_id} "
                f"pdb={task.pdb_id} design={task.design_index:03d} status=ok "
                f"runtime_sec={elapsed:.4f}",
                flush=True,
            )
        except Exception as exc:  # pylint: disable=broad-except
            elapsed = time.time() - t0
            rows.append(
                {
                    **row_base,
                    "status": "failed",
                    "length_match": "",
                    "ss_bond_built": "",
                    "final_source_name": "",
                    "binder_len_model": "",
                    "binder_seq": "",
                    "output_pdb": "",
                    "loss": "",
                    "plddt_loss": "",
                    "i_pae": "",
                    "i_con": "",
                    "runtime_sec": f"{elapsed:.4f}",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            err_dir = out_root / task.pdb_id
            err_dir.mkdir(parents=True, exist_ok=True)
            err_file = err_dir / f"design_{task.design_index:03d}_seed{task.seed}.error.txt"
            with open(err_file, "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())
            print(
                f"[{_now_str()}] [design-end] worker={worker_id} gpu={gpu_id} "
                f"pdb={task.pdb_id} design={task.design_index:03d} status=failed "
                f"runtime_sec={elapsed:.4f} error={type(exc).__name__}: {exc}",
                flush=True,
            )
    return rows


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
        raise ValueError("未提供有效 GPU 列表，例如: --gpus 0,1,2,3")
    return out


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
                    # 强制每个 design 的目标长度与 ligand 一致
                    target_binder_length=case.ligand_length,
                    design_index=design_idx,
                    seed=seed,
                )
            )
            task_idx += 1
    return tasks


def collect_design_outcomes(outcomes):
    """Keep one summary row per dispatched design, including scheduler failures."""
    rows: List[Dict[str, str]] = []
    for outcome in outcomes:
        if outcome.error:
            task = outcome.job
            rows.append({
                'worker_id': '', 'gpu_id': '',
                'pdb_id': task.pdb_id, 'pdb_path': task.pdb_path,
                'design_index': str(task.design_index), 'seed': str(task.seed),
                'ligand_chain': task.ligand_chain, 'ligand_length': str(task.ligand_length),
                'target_chains': ','.join(task.target_chains),
                'hotspots': ','.join(task.hotspot_tokens),
                'target_binder_length': str(task.target_binder_length),
                'status': 'failed', 'output_pdb': '',
                'runtime_sec': f'{outcome.elapsed_seconds:.4f}',
                'error': f'{type(outcome.error).__name__}: {outcome.error}',
            })
        else:
            rows.extend(outcome.result)
    return rows


def _make_cases(args: argparse.Namespace) -> List[CaseInfo]:
    input_path = Path(args.input_dir).resolve()
    pdb_files = _collect_pdb_files(input_path, recursive=bool(args.recursive_input))
    if not pdb_files:
        raise FileNotFoundError(f"未找到任何 PDB: {input_path}")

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


# -------------------------
# CLI
# -------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DiffPepBuilder: De Novo 设计批处理（占位实现）")
    ap.add_argument("--input_dir", type=str, required=True, help="复合物 PDB 目录，2-3 条链，最短为 ligand")
    ap.add_argument("--out_root", type=str, required=True, help="输出根目录")
    ap.add_argument("--gpus", type=str, required=True, help="GPU 列表，如 0,1,2,3")
    ap.add_argument("--num_designs_per_target", type=int, default=64, help="每个 PDB 的设计数量")
    ap.add_argument("--samples_per_design", type=int, default=8, help="每条设计采样的 backbone 候选数")
    ap.add_argument("--recursive_input", action="store_true", help="递归搜集 PDB")
    ap.add_argument("--seed_base", type=int, default=0, help="随机种子基数")
    ap.add_argument(
        "--diffpepbuilder_root",
        type=str,
        default=os.environ.get("BONDFLOW_SHARED_ROOT", "/home/public/BondFlow") + "/DiffPepBuilder",
        help="DiffPepBuilder 仓库根目录",
    )
    ap.add_argument(
        "--keep_tmp",
        action="store_true",
        help="保留每个 design 的中间文件（用于排查）",
    )
    ap.add_argument(
        "--disable_ss_bond",
        action="store_true",
        help="关闭二硫键构建（默认开启）",
    )
    ap.add_argument(
        "--max_ss_bond",
        type=int,
        default=2,
        help="最大二硫键数量（默认 2）",
    )
    ap.add_argument(
        "--entropy_threshold",
        type=float,
        default=0.01,
        help="SS 构建 entropy 阈值（默认 0.01）",
    )

    # 目标/热区推断相关
    ap.add_argument("--contact_dist", type=float, default=6.0, help="配体-受体近邻判定距离（Å）")
    ap.add_argument("--chain_select_ratio", type=float, default=0.25, help="多链场景中选择靠前链的相对阈值")
    ap.add_argument("--min_chain_contacts", type=float, default=1.0, help="受体链最少接触计数")
    ap.add_argument("--hotspot_max_total", type=int, default=6, help="最大热点数")
    ap.add_argument("--case_metadata", "--case-metadata", help="JSON mapping target stems to explicit peptide/receptor chains")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples_per_design < 1:
        raise ValueError("samples_per_design must be positive")
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cases = _make_cases(args)
    tasks = _build_tasks(cases, args)
    gpu_ids = _parse_gpu_ids(args.gpus)

    all_rows: List[Dict[str, str]] = []
    task_runner_cfg: Dict[str, str | bool] = {
        "diffpepbuilder_root": str(Path(args.diffpepbuilder_root).resolve()),
        "keep_tmp": bool(args.keep_tmp),
        "enable_ss_bond": not bool(args.disable_ss_bond),
        "max_ss_bond": int(args.max_ss_bond),
        "entropy_threshold": float(args.entropy_threshold),
        "samples_per_design": int(args.samples_per_design),
    }

    def run_design(task, gpu_id):
        return _run_worker(gpu_ids.index(gpu_id), gpu_id, [task], out_root, task_runner_cfg)

    outcomes = run_gpu_pool(tasks, gpu_ids, run_design)
    all_rows = collect_design_outcomes(outcomes)

    # 写汇总 CSV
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
        "target_binder_length",
        "status",
        "length_match",
        "ss_bond_built",
        "final_source_name",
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

