#!/usr/bin/env python3
"""
Generate BondFlow YAML configs for cyclic-peptide redesign benchmark.

For each complex PDB:
1) infer ligand chain as the shortest peptide/protein chain;
2) select target receptor chains by contact score against ligand
   (multi-chain, ratio threshold supported);
3) infer hotspot residues on selected target chains near ligand;
4) write one config YAML per PDB.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import yaml
from Bio import PDB
from Bio.PDB import NeighborSearch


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


def _res_id_string(residue: PDB.Residue.Residue) -> str:
    # residue.id -> (hetflag, resseq, icode)
    _, resseq, icode = residue.id
    icode_str = str(icode).strip()
    return f"{int(resseq)}{icode_str}" if icode_str else str(int(resseq))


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
        raise ValueError("Need at least 2 peptide/protein chains for complex redesign.")
    if peptide_chain is not None and peptide_chain not in chain_lengths:
        raise ValueError(f"Explicit peptide chain missing protein residues: {peptide_chain}")
    ligand_chain = peptide_chain if peptide_chain is not None else min(chain_lengths.items(), key=lambda x: x[1])[0]
    return ligand_chain, chain_lengths


def _score_target_chains(
    model: PDB.Model.Model,
    ligand_chain_id: str,
    contact_dist: float,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    chain_map = {c.id: c for c in model.get_chains()}
    ligand_chain = chain_map[ligand_chain_id]
    ligand_atoms: List[PDB.Atom.Atom] = []
    for res in _get_chain_residues(ligand_chain):
        ligand_atoms.extend(_heavy_atoms(res))
    if not ligand_atoms:
        raise ValueError(f"Ligand chain {ligand_chain_id} has no heavy atoms.")
    ns = NeighborSearch(ligand_atoms)

    chain_scores: Dict[str, float] = {}
    residue_scores: Dict[str, Dict[str, float]] = {}

    for chain_id, chain in chain_map.items():
        if chain_id == ligand_chain_id:
            continue
        per_res_score: Dict[str, float] = {}
        total = 0.0
        for res in _get_chain_residues(chain):
            rid = _res_id_string(res)
            score = 0.0
            for atom in _heavy_atoms(res):
                neighbors = ns.search(atom.coord, contact_dist, level="A")
                score += float(len(neighbors))
            if score > 0:
                per_res_score[rid] = score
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

    # Fallback: pick best-contact chain; if all-zero, pick longest non-ligand chain.
    if max_score > 0:
        best = max(non_ligand, key=lambda c: chain_scores[c])
    else:
        best = max(non_ligand, key=lambda c: chain_lengths.get(c, 0))
    return [best]


def _pick_hotspots(
    residue_scores: Dict[str, Dict[str, float]],
    target_chains: Sequence[str],
    max_total: int,
) -> List[str]:
    scored_all: List[Tuple[str, str, float]] = []
    for chain_id in target_chains:
        for rid, score in residue_scores.get(chain_id, {}).items():
            scored_all.append((chain_id, rid, float(score)))
    scored_all.sort(key=lambda x: x[2], reverse=True)

    hotspots: List[str] = []
    seen = set()
    for chain_id, rid, _ in scored_all:
        key = f"{chain_id}/{rid}"
        if key in seen:
            continue
        seen.add(key)
        hotspots.append(key)
        if len(hotspots) >= max_total:
            break
    return hotspots


def _default_bond_condition(n_design_chains: int) -> List[str]:
    """
    Build default bond_condition as all chain-pair rules except 'A|A'.

    Example:
      n=2 (A,B): ['B|B', 'A|B', 'B|A']
      n=3 (A,B,C): ['B|B','A|B','B|A','C|C','C|A','C|B','B|C','A|C']
    """
    if n_design_chains < 2:
        return []
    labels = [chr(ord("A") + i) for i in range(n_design_chains)]
    out: List[str] = []
    # Keep ordering style close to user's examples:
    # n=2: B|B, A|B, B|A
    # n=3: B|B, A|B, B|A, C|C, C|A, C|B, B|C, A|C
    for i in range(1, n_design_chains):
        xi = labels[i]
        out.append(f"{xi}|{xi}")
        if i == 1:
            out.append(f"{labels[0]}|{xi}")
            out.append(f"{xi}|{labels[0]}")
            continue
        for j in range(0, i):
            out.append(f"{xi}|{labels[j]}")
        for j in range(i - 1, -1, -1):
            out.append(f"{labels[j]}|{xi}")
    return out


def _resolve_path(path_str: str, repo_root: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (repo_root / p).resolve()


def _build_config(
    template_cfg: dict,
    pdb_path: Path,
    output_prefix: str,
    target_chains: Sequence[str],
    new_length_range: str,
    hotspots: Sequence[str],
    guidance_cfg: dict | None,
    num_designs: int | None,
    num_cycle: int | None,
    inference_step: int | None,
    sidechain_refine_steps: int | None = None,
    random_bond_sites: dict | None = None,
) -> dict:
    cfg = copy.deepcopy(template_cfg)
    cfg.setdefault("design_config", {})
    cfg.setdefault("inference", {})

    contigs = [[f"New_{new_length_range}"]]
    contigs += [[f"Chain_{ch}:seq_FIX:str_FIX"] for ch in target_chains]

    cfg["design_config"]["input_pdb"] = str(pdb_path)
    cfg["design_config"]["contigs"] = contigs
    cfg["design_config"]["hotspots"] = list(hotspots)
    # Default: include all chain-pair bond rules except A|A.
    cfg["design_config"]["bond_condition"] = _default_bond_condition(len(contigs))
    # Ensure output_prefix is treated as a directory by BondFlow/sample.py path resolver.
    cfg["inference"]["output_prefix"] = output_prefix if output_prefix.endswith(os.sep) else f"{output_prefix}{os.sep}"
    if num_designs is not None:
        cfg["inference"]["num_designs"] = int(num_designs)
    if num_cycle is not None:
        cfg["inference"]["num_cycle"] = int(num_cycle)
    if inference_step is not None:
        cfg["inference"]["inference_step"] = int(inference_step)
    if sidechain_refine_steps is not None:
        if int(sidechain_refine_steps) < 1:
            raise ValueError("sidechain_refine_steps must be positive")
        cfg["inference"]["sidechain_refine_steps"] = int(sidechain_refine_steps)
    if guidance_cfg is None:
        cfg.pop("guidance", None)
    else:
        cfg["guidance"] = guidance_cfg
    if random_bond_sites is not None:
        if guidance_cfg and guidance_cfg.get('list'):
            raise ValueError('Random-site control requires guidance_mode none')
        cfg['design_config']['random_bond_sites'] = copy.deepcopy(random_bond_sites)
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build benchmark YAML configs for cyclic-peptide redesign.")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/data/public/BondFlow/Highfold_cycpep_benchmark/clean_pdbs",
        help="Directory with complex PDB files.",
    )
    parser.add_argument(
        "--template_cfg",
        type=str,
        default="BondFlow/config/Keap1_cyc_design.yaml",
        help="Template YAML config to clone and override.",
    )
    parser.add_argument(
        "--output_cfg_dir",
        type=str,
        default="/data/public/BondFlow/Highfold_cycpep_benchmark/bondflow_auto_configs",
        help="Output directory for generated per-PDB YAML files.",
    )
    parser.add_argument(
        "--output_design_root",
        type=str,
        default="/data/public/BondFlow/Highfold_cycpep_benchmark/bondflow_design_outputs",
        help="Per-PDB inference.output_prefix root.",
    )
    parser.add_argument(
        "--new_length_range",
        type=str,
        default="8-16",
        help="Range for New_ cyclic peptide length, e.g. 8-16.",
    )
    parser.add_argument(
        "--match_ligand_length",
        action="store_true",
        help="If set, force New_ length to equal the original ligand length for each PDB (New_L-L).",
    )
    parser.add_argument(
        "--chain_select_ratio",
        type=float,
        default=0.25,
        help="Select target chain if score >= max_score * ratio.",
    )
    parser.add_argument(
        "--min_chain_contacts",
        type=float,
        default=3.0,
        help="Minimum chain contact score for target-chain selection.",
    )
    parser.add_argument(
        "--contact_dist",
        type=float,
        default=6.0,
        help="Heavy-atom contact distance (A) for chain/residue scoring.",
    )
    parser.add_argument(
        "--hotspot_max_total",
        type=int,
        default=6,
        help="Maximum total hotspot residues to keep across all selected target chains.",
    )
    parser.add_argument(
        "--guidance_mode",
        type=str,
        choices=["none", "template", "file"],
        default="none",
        help="Guidance config mode: none(default)/template/file.",
    )
    parser.add_argument(
        "--guidance_file",
        type=str,
        default=None,
        help="YAML file path used when --guidance_mode file.",
    )
    parser.add_argument(
        "--num_designs",
        type=int,
        default=None,
        help="Override inference.num_designs for all generated configs.",
    )
    parser.add_argument(
        "--num_cycle",
        type=int,
        default=None,
        help="Override inference.num_cycle for all generated configs.",
    )
    parser.add_argument(
        "--inference_step",
        type=int,
        default=None,
        help="Override inference.inference_step for all generated configs.",
    )
    parser.add_argument(
        "--sidechain_refine_steps",
        type=int,
        default=None,
        help="Override inference.sidechain_refine_steps for all generated configs.",
    )
    parser.add_argument("--case_metadata", "--case-metadata", help="JSON mapping target stems to explicit peptide/receptor chains")
    parser.add_argument('--random-bond-sites', type=json.loads,
                        help='JSON policy for per-design untyped random site conditioning')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[4]

    input_dir = _resolve_path(args.input_dir, repo_root)
    template_cfg_path = _resolve_path(args.template_cfg, repo_root)
    output_cfg_dir = _resolve_path(args.output_cfg_dir, repo_root)
    output_design_root = _resolve_path(args.output_design_root, repo_root)

    output_cfg_dir.mkdir(parents=True, exist_ok=True)
    output_design_root.mkdir(parents=True, exist_ok=True)

    with open(template_cfg_path, "r", encoding="utf-8") as f:
        template_cfg = yaml.safe_load(f)

    guidance_cfg: dict | None
    if args.guidance_mode == "none":
        guidance_cfg = None
    elif args.guidance_mode == "template":
        guidance_cfg = copy.deepcopy(template_cfg.get("guidance", None))
    else:
        if not args.guidance_file:
            raise ValueError("--guidance_file is required when --guidance_mode file")
        guidance_file = _resolve_path(args.guidance_file, repo_root)
        with open(guidance_file, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        # Support either top-level {'guidance': {...}} or direct guidance dict.
        guidance_cfg = loaded.get("guidance", loaded)

    pdb_files = sorted(input_dir.glob("*.pdb"))
    if not pdb_files:
        raise FileNotFoundError(f"No PDB files found under {input_dir}")

    summary_rows: List[Dict[str, str]] = []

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
        new_length_range = args.new_length_range
        if args.match_ligand_length:
            new_length_range = f"{ligand_length}-{ligand_length}"

        pdb_id = pdb_path.stem
        out_prefix = str((output_design_root / pdb_id).resolve())
        cfg = _build_config(
            template_cfg=template_cfg,
            pdb_path=pdb_path.resolve(),
            output_prefix=out_prefix,
            target_chains=target_chains,
            new_length_range=new_length_range,
            hotspots=hotspots,
            guidance_cfg=guidance_cfg,
            num_designs=args.num_designs,
            num_cycle=args.num_cycle,
            inference_step=args.inference_step,
            sidechain_refine_steps=args.sidechain_refine_steps,
            random_bond_sites=args.random_bond_sites,
        )

        out_cfg = output_cfg_dir / f"{pdb_id}.yaml"
        with open(out_cfg, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)

        summary_rows.append(
            {
                "pdb_id": pdb_id,
                "ligand_chain": ligand_chain,
                "ligand_length": str(ligand_length),
                "new_length_range": new_length_range,
                "target_chains": ",".join(target_chains),
                "chain_lengths": ";".join(f"{k}:{v}" for k, v in sorted(chain_lengths.items())),
                "chain_scores": ";".join(f"{k}:{chain_scores.get(k, 0.0):.1f}" for k in sorted(chain_scores.keys())),
                "n_hotspots": str(len(hotspots)),
                "config_path": str(out_cfg),
            }
        )

    summary_path = output_cfg_dir / "_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pdb_id",
                "ligand_chain",
                "ligand_length",
                "new_length_range",
                "target_chains",
                "chain_lengths",
                "chain_scores",
                "n_hotspots",
                "config_path",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Generated {len(summary_rows)} configs under: {output_cfg_dir}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()

