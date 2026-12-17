"""Mine peptide topology and conformation landscapes from structure files.

The default pipeline is deliberately evidence preserving: an absent mmCIF
connection category is recorded as unknown rather than being treated as proof
of a linear chain. Generated structures use stricter, all-declared-bonds
geometric validation before they enter the valid landscape.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import math
import multiprocessing
import os
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

try:
    import gemmi
except ImportError:  # Cached-feature consumers do not need the mmCIF parser.
    gemmi = None
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import SpectralEmbedding
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits


_THREAD_LIMIT = threadpool_limits(limits=1)


def _require_gemmi():
    if gemmi is None:
        raise ImportError(
            "gemmi is required for structure/mmCIF parsing. Install it in the "
            "active notebook kernel, or use the cached-feature notebook mode."
        )
    return gemmi


try:
    from Bio.Data.PDBData import protein_letters_3to1_extended
except Exception:  # pragma: no cover - Bio is a project dependency, but keep importable
    protein_letters_3to1_extended = {}


TOPOLOGY_TYPES = ("disulfide", "head_tail", "isopeptide", "lactone", "other")
AA3 = {str(k).upper(): str(v).upper() for k, v in protein_letters_3to1_extended.items()}
AA1 = set("ACDEFGHIKLMNPQRSTVWY")
_MISSING = {"", ".", "?"}


def _clean(value) -> str:
    value = str(value or "").strip()
    if value in _MISSING:
        return ""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value.strip()


def _normal_sequence(value: str) -> str:
    value = _clean(value).upper()
    value = re.sub(r"\(([^)]*)\)", lambda match: AA3.get(match.group(1).upper(), "X"), value)
    return "".join(ch for ch in value if ch.isalpha())


def is_natural_sequence_candidate(sequence, min_length=4, max_length=60,
                                  min_standard_fraction=1.0):
    sequence = _normal_sequence(sequence)
    if not min_length <= len(sequence) <= max_length:
        return False
    fraction = sum(residue in AA1 for residue in sequence) / max(1, len(sequence))
    return fraction >= float(min_standard_fraction)


def _table(block, prefix: str):
    return block.find_mmcif_category(prefix)


def _table_has_rows(table) -> bool:
    return table is not None and len(table) > 0


def _row_value(row, tags, default="") -> str:
    for tag in tags:
        try:
            value = row[tag]
        except (KeyError, TypeError):
            continue
        value = _clean(value)
        if value:
            return value
    return default


def _entity_chains(block) -> Dict[str, List[str]]:
    """Map entity IDs to label asym IDs using the mmCIF asym table."""
    result: Dict[str, List[str]] = defaultdict(list)
    asym = _table(block, "_struct_asym.")
    if _table_has_rows(asym):
        for row in asym:
            entity = _clean(_row_value(row, ("_struct_asym.entity_id", "entity_id")))
            chain = _clean(_row_value(row, ("_struct_asym.id", "id")))
            if entity and chain:
                result[entity].append(chain)
    return dict(result)


def _classify_bond(atom1: str, atom2: str, i: int, j: int, length: int) -> str:
    atoms = {str(atom1).upper(), str(atom2).upper()}
    if atoms == {"SG"}:
        return "disulfide"
    if atoms == {"N", "C"} and {i, j} == {1, length}:
        return "head_tail"
    if ("NZ" in atoms and ("CG" in atoms or "CD" in atoms)):
        return "isopeptide"
    if atoms in ({"C", "OG"}, {"C", "OG1"},
                 {"CG", "OG"}, {"CG", "OG1"},
                 {"CD", "OG"}, {"CD", "OG1"}):
        return "lactone"
    return "other"


def _bond_key(bond: dict):
    a = (int(bond["res1"]), str(bond["atom1"]).upper())
    b = (int(bond["res2"]), str(bond["atom2"]).upper())
    return tuple(sorted((a, b)))


def _parse_connections(block, chain_id: str, length: int):
    table = _table(block, "_struct_conn.")
    if not _table_has_rows(table):
        return [], False, []
    bonds = []
    seen = set()
    sources = []
    for row in table:
        c1 = _row_value(row, ("_struct_conn.ptnr1_label_asym_id", "_struct_conn.ptnr1_auth_asym_id"))
        c2 = _row_value(row, ("_struct_conn.ptnr2_label_asym_id", "_struct_conn.ptnr2_auth_asym_id"))
        if c1 != chain_id or c2 != chain_id:
            continue
        try:
            i = int(float(_row_value(row, ("_struct_conn.ptnr1_label_seq_id", "_struct_conn.ptnr1_auth_seq_id"))))
            j = int(float(_row_value(row, ("_struct_conn.ptnr2_label_seq_id", "_struct_conn.ptnr2_auth_seq_id"))))
        except (TypeError, ValueError):
            continue
        if not (1 <= i <= length and 1 <= j <= length) or i == j:
            continue
        a1 = _row_value(row, ("_struct_conn.ptnr1_label_atom_id", "_struct_conn.ptnr1_auth_atom_id")).upper()
        a2 = _row_value(row, ("_struct_conn.ptnr2_label_atom_id", "_struct_conn.ptnr2_auth_atom_id")).upper()
        if not a1 or not a2:
            continue
        if abs(i - j) == 1 and {a1, a2} == {"N", "C"}:
            continue
        bond = {"res1": i, "atom1": a1, "res2": j, "atom2": a2,
                "type": _classify_bond(a1, a2, i, j, length)}
        key = _bond_key(bond)
        if key not in seen:
            seen.add(key)
            bonds.append(bond)
            sources.append("struct_conn")
    return bonds, True, sources


def _chain_geometry(structure, chain_id: str, length: int, block=None, label_residue_map=None):
    """Return ordered C-alpha coordinates, atom coordinates, and residue names."""
    if not structure or len(structure) == 0:
        return np.empty((0, 3), dtype=float), {}, []
    if block is not None:
        # Gemmi chain.name is auth_asym_id; candidate IDs are label_asym_id.
        # Residue.subchain and label_seq preserve the mmCIF label namespace.
        chain_residues = (label_residue_map.get(chain_id, []) if label_residue_map is not None else
                          [r for c in structure[0] for r in c if r.subchain == chain_id])
    else:
        chain = next((c for c in structure[0] if c.name == chain_id), None)
        chain_residues = list(chain) if chain is not None else []
    residues = []
    for residue in chain_residues:
        name = _clean(residue.name).upper()
        if name not in AA3:
            continue
        try:
            ca = residue.find_atom("CA", "\0")
        except Exception:
            ca = None
        if ca is None:
            continue
        residues.append(residue)
    atom_coords = {}
    names = ["UNK"] * length
    scheme = _table(block, "_pdbx_poly_seq_scheme.") if block is not None else None
    seq_map = {}
    if _table_has_rows(scheme) and any(residue.label_seq is None for residue in residues):
        for row in scheme:
            if _row_value(row, ("_pdbx_poly_seq_scheme.asym_id", "asym_id")) != chain_id:
                continue
            try:
                seq_pos = int(float(_row_value(row, ("_pdbx_poly_seq_scheme.seq_id", "seq_id"))))
                auth = _row_value(row, ("_pdbx_poly_seq_scheme.auth_seq_num", "auth_seq_num"))
                ins = _row_value(row, ("_pdbx_poly_seq_scheme.pdb_ins_code", "pdb_ins_code"))
                if auth:
                    seq_map[(int(float(auth)), ins)] = seq_pos
                    seq_map[(int(float(auth)), "")] = seq_pos
            except (TypeError, ValueError):
                continue
    fallback_pos = 0
    selected = {}
    for residue in residues:
        ins = str(residue.seqid.icode).strip()
        pos = residue.label_seq if block is not None else None
        if pos is None:
            pos = seq_map.get((int(residue.seqid.num), ins), seq_map.get((int(residue.seqid.num), "")))
        if pos is None:
            if block is not None:
                continue
            if 1 <= int(residue.seqid.num) <= length:
                pos = int(residue.seqid.num)
            else:
                fallback_pos += 1
                pos = fallback_pos
        if not 1 <= pos <= length:
            continue
        previous = selected.get(pos)
        if previous is None or residue.find_atom("CA", "\0").occ > previous.find_atom("CA", "\0").occ:
            selected[pos] = residue
    for pos, residue in sorted(selected.items()):
        names[pos - 1] = _clean(residue.name).upper()
        for atom in residue:
            atom_coords[(pos, _clean(atom.name).upper())] = np.asarray(
                [atom.pos.x, atom.pos.y, atom.pos.z], dtype=float
            )
    ca_coords = [atom_coords[(pos, "CA")] for pos in sorted(selected)]
    return np.asarray(ca_coords, dtype=float).reshape(-1, 3), atom_coords, names


def _geometry_connections(atom_coords: dict, residue_names: Sequence[str], length: int):
    bonds = []
    distances = []
    observed_length = min(int(length), len(residue_names))

    def add(i, a, j, b, kind, low, high):
        p1, p2 = atom_coords.get((i, a)), atom_coords.get((j, b))
        if p1 is None or p2 is None:
            return
        distance = float(np.linalg.norm(p1 - p2))
        if low <= distance <= high:
            bonds.append({"res1": i, "atom1": a, "res2": j, "atom2": b, "type": kind})
            distances.append(distance)

    if observed_length >= 2:
        add(1, "N", length, "C", "head_tail", 1.0, 1.8)
    for i in range(1, observed_length + 1):
        for j in range(i + 1, observed_length + 1):
            if residue_names[i - 1] == residue_names[j - 1] == "CYS":
                add(i, "SG", j, "SG", "disulfide", 1.7, 2.5)
            if residue_names[i - 1] == "LYS" and residue_names[j - 1] in {"ASP", "ASN"}:
                add(i, "NZ", j, "CG", "isopeptide", 1.0, 1.9)
            if residue_names[j - 1] == "LYS" and residue_names[i - 1] in {"ASP", "ASN"}:
                add(j, "NZ", i, "CG", "isopeptide", 1.0, 1.9)
            if residue_names[i - 1] in {"SER", "THR"}:
                atom = "OG" if residue_names[i - 1] == "SER" else "OG1"
                add(i, atom, j, "C", "lactone", 1.0, 1.9)
            if residue_names[j - 1] in {"SER", "THR"}:
                atom = "OG" if residue_names[j - 1] == "SER" else "OG1"
                add(j, atom, i, "C", "lactone", 1.0, 1.9)
    return bonds, distances


def _has_contiguous_backbone(atom_coords: dict, length: int):
    for pos in range(1, length + 1):
        if (pos, "CA") not in atom_coords:
            return False
    for pos in range(1, length):
        c, n = atom_coords.get((pos, "C")), atom_coords.get((pos + 1, "N"))
        if c is None or n is None or not 1.1 <= float(np.linalg.norm(c - n)) <= 1.8:
            return False
    return True


def _merge_bonds(explicit, geometric):
    result = list(explicit)
    seen = {_bond_key(bond) for bond in result}
    for bond in geometric:
        if _bond_key(bond) not in seen:
            result.append(bond)
            seen.add(_bond_key(bond))
    return result


def _structure_signature(coords):
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[0] < 2:
        return "missing"
    distances = np.round(pdist(coords), decimals=1)
    payload = np.concatenate(([coords.shape[0]], distances)).astype("<f4", copy=False).tobytes()
    return sha256(payload).hexdigest()


def parse_cif_file(path, min_length=4, max_length=60, min_standard_fraction=1.0):
    """Parse candidate peptide chains from one mmCIF file.

    Returns `(records, errors)`. A parse error raises for direct callers so
    tests and one-file debugging expose the original exception; directory
    scans catch it and retain the error in a separate list.
    """
    _require_gemmi()
    path = Path(path)
    doc = gemmi.cif.read_file(str(path))
    block = doc.sole_block()
    polymers = _table(block, "_entity_poly.")
    if not _table_has_rows(polymers):
        return [], []
    entity_chains = _entity_chains(block)
    structure = None
    label_residue_map = None
    label_auth_map = {}
    records = []
    for row in polymers:
        entity_id = _row_value(row, ("_entity_poly.entity_id", "entity_id"))
        poly_type = _row_value(row, ("_entity_poly.type", "type")).lower()
        if "polypeptide" not in poly_type:
            continue
        sequence = _normal_sequence(_row_value(
            row, ("_entity_poly.pdbx_seq_one_letter_code_can", "_entity_poly.pdbx_seq_one_letter_code")
        ))
        if not is_natural_sequence_candidate(sequence, min_length=min_length,
                                             max_length=max_length,
                                             min_standard_fraction=min_standard_fraction):
            continue
        chains = entity_chains.get(entity_id, [])
        if not chains:
            strands = _row_value(row, ("_entity_poly.pdbx_strand_id", "pdbx_strand_id"))
            chains = [x.strip() for x in strands.split(",") if x.strip()]
        for chain_id in chains:
            explicit, _, explicit_sources = _parse_connections(block, chain_id, len(sequence))
            if structure is None:
                try:
                    structure = gemmi.make_structure_from_block(block)
                except Exception:
                    structure = None
            if structure and label_residue_map is None:
                label_residue_map = defaultdict(list)
                for chain in structure[0]:
                    for residue in chain:
                        label_residue_map[residue.subchain].append(residue)
                        label_auth_map[residue.subchain] = chain.name
            ca_coords, atom_coords, residue_names = _chain_geometry(
                structure, chain_id, len(sequence), block, label_residue_map=label_residue_map)
            geometric, geometric_distances = _geometry_connections(atom_coords, residue_names, len(sequence))
            bonds = _merge_bonds(explicit, geometric)
            complete_backbone = _has_contiguous_backbone(atom_coords, len(sequence))
            topology_status = "known" if bonds or complete_backbone else "unknown"
            topology_type = "+".join(sorted({bond["type"] for bond in bonds})) if bonds else (
                "linear" if complete_backbone else "unknown"
            )
            topology_source = explicit_sources + (["geometry"] if geometric else [])
            if complete_backbone and not bonds:
                topology_source.append("backbone_geometry")
            distances = []
            for bond in bonds:
                p1 = atom_coords.get((bond["res1"], bond["atom1"]))
                p2 = atom_coords.get((bond["res2"], bond["atom2"]))
                distances.append(float(np.linalg.norm(p1 - p2)) if p1 is not None and p2 is not None else None)
            records.append({
                "id": f"{path.stem}:{chain_id}",
                "source": "natural",
                "pdb_id": path.stem,
                "chain_id": chain_id,
                "auth_chain_id": label_auth_map.get(chain_id, ""),
                "chain_id_namespace": "label_asym_id",
                "geometry_extraction_version": 2,
                "structure_path": str(path.resolve()),
                "sequence": sequence,
                "length": len(sequence),
                "bonds": bonds,
                "topology_status": topology_status,
                "topology_type": topology_type,
                "topology_source": ",".join(sorted(set(topology_source))),
                "bond_distances": distances,
                "backbone_valid": complete_backbone,
                "coordinates_n": int(len(ca_coords)),
                "_shape_feature": _shape_vector({"_ca_coords": ca_coords}),
                "_structure_signature": _structure_signature(ca_coords),
            })
            _update_record_validity(records[-1])
    return records, []


def _scan_one(args):
    path, min_length, max_length, min_standard_fraction = args
    try:
        rows, errors = parse_cif_file(path, min_length=min_length, max_length=max_length,
                                      min_standard_fraction=min_standard_fraction)
        return rows, errors
    except Exception as exc:
        return [], [{"path": str(path), "error": f"{type(exc).__name__}: {exc}"}]


def scan_cif_root(root, workers=None, min_length=4, max_length=60, max_files=None,
                  min_standard_fraction=1.0, progress=False):
    """Scan a CIF root in parallel, retaining parse errors separately."""
    root = Path(root)
    paths = sorted(list(root.rglob("*.cif")) + list(root.rglob("*.mmcif")))
    if max_files is not None:
        paths = paths[: int(max_files)]
    if not paths:
        return [], [{"path": str(root), "error": "No CIF files found"}]
    worker_count = max(1, int(workers or (os.cpu_count() or 1)))
    rows, errors = [], []
    tasks = ((str(path), int(min_length), int(max_length), float(min_standard_fraction))
             for path in paths)
    progress_step = max(1000, len(paths) // 100)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=worker_count,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for index, (part_rows, part_errors) in enumerate(pool.map(_scan_one, tasks, chunksize=8), 1):
            rows.extend(part_rows)
            errors.extend(part_errors)
            if progress and (index % progress_step == 0 or index == len(paths)):
                elapsed = time.perf_counter() - started
                rate = index / max(elapsed, 1e-6)
                print(f"Scanned {index:,}/{len(paths):,} CIFs; {len(rows):,} candidate chains; "
                      f"{len(errors):,} errors; {rate:.1f} files/s", flush=True)
    return rows, errors


def topology_signature(record: dict):
    length = max(2, int(record.get("length") or len(record.get("sequence", ""))))
    bonds = list(record.get("bonds", []))
    cyclic = any(str(bond.get("type", "other")) == "head_tail" for bond in bonds)

    def encode(rotation=0):
        signature = []
        for bond in bonds:
            if cyclic:
                p1 = ((int(bond["res1"]) - 1 - rotation) % length) / length
                p2 = ((int(bond["res2"]) - 1 - rotation) % length) / length
            else:
                p1 = (int(bond["res1"]) - 1) / (length - 1)
                p2 = (int(bond["res2"]) - 1) / (length - 1)
            ends = sorted([
                (round(p1, 3), str(bond["atom1"]).upper()),
                (round(p2, 3), str(bond["atom2"]).upper()),
            ])
            signature.append((str(bond.get("type", "other")), ends[0], ends[1]))
        return tuple(sorted(signature))

    if cyclic:
        return min(encode(rotation) for rotation in range(length))
    return encode()


def topology_key(record: dict):
    signature = topology_signature(record)
    if signature:
        return signature
    return ((str(record.get("topology_type", "unknown")),),)


def deduplicate_records(records: Sequence[dict]):
    """Collapse exact sequence/topology/shape duplicates, preserving distinct folds."""
    chosen = {}
    for record in records:
        shape_signature = record.get("_structure_signature")
        if shape_signature is None:
            shape_signature = _structure_signature(record.get("_ca_coords", []))
        key = (record.get("sequence", ""), topology_signature(record), shape_signature)
        old = chosen.get(key)
        if old is None or int(record.get("coordinates_n", 0)) > int(old.get("coordinates_n", 0)):
            chosen[key] = record
    return sorted(chosen.values(), key=lambda item: str(item.get("id", "")))


def strict_bond_validity(record: dict):
    """Require every declared bond to have an in-range, finite distance."""
    bonds = list(record.get("bonds") or [])
    distances = list(record.get("bond_distances") or [])
    if len(distances) != len(bonds):
        atom_coords = record.get("_atom_coords") or {}
        distances = []
        for bond in bonds:
            p1 = atom_coords.get((int(bond["res1"]), str(bond["atom1"]).upper()))
            p2 = atom_coords.get((int(bond["res2"]), str(bond["atom2"]).upper()))
            distances.append(float(np.linalg.norm(p1 - p2)) if p1 is not None and p2 is not None else None)
    bounds = {
        "disulfide": (1.7, 2.5),
        "head_tail": (1.0, 1.8),
        "isopeptide": (1.0, 1.9),
        "lactone": (1.0, 1.9),
        "other": (0.9, 2.2),
    }
    n_valid = 0
    for bond, distance in zip(bonds, distances):
        low, high = bounds.get(str(bond.get("type", "other")), bounds["other"])
        if distance is not None and math.isfinite(float(distance)) and low <= float(distance) <= high:
            n_valid += 1
    valid = n_valid == len(bonds)
    return {"valid": bool(valid), "n_checked": len(bonds), "n_valid": n_valid,
            "distances": distances}


def topology_chemistry_validity(record: dict):
    """Check bond endpoint chemistry and prevent atoms from being overbonded."""
    sequence = _normal_sequence(record.get("sequence", ""))
    length = len(sequence)
    bonds = list(record.get("bonds") or [])
    issues = []
    endpoint_uses = defaultdict(int)
    for index, bond in enumerate(bonds):
        try:
            i, j = int(bond["res1"]), int(bond["res2"])
            a1, a2 = str(bond["atom1"]).upper(), str(bond["atom2"]).upper()
        except (KeyError, TypeError, ValueError):
            issues.append(f"bond_{index}:missing_endpoint")
            continue
        if not (1 <= i <= length and 1 <= j <= length) or i == j or not a1 or not a2:
            issues.append(f"bond_{index}:invalid_endpoint")
            continue
        endpoint_uses[(i, a1)] += 1
        endpoint_uses[(j, a2)] += 1
        kind = str(bond.get("type", "other"))
        left, right = (sequence[i - 1], a1), (sequence[j - 1], a2)
        if kind == "disulfide":
            valid = (left == ("C", "SG") and right == ("C", "SG"))
        elif kind == "head_tail":
            valid = ((i == 1 and a1 == "N" and j == length and a2 == "C")
                     or (j == 1 and a2 == "N" and i == length and a1 == "C"))
        elif kind == "isopeptide":
            valid = (
                (left == ("K", "NZ") and right in {("D", "CG"), ("E", "CD")})
                or (right == ("K", "NZ") and left in {("D", "CG"), ("E", "CD")})
            )
        elif kind == "lactone":
            valid = (
                (left in {("S", "OG"), ("T", "OG1")} and right == (sequence[-1], "C") and j == length)
                or (right in {("S", "OG"), ("T", "OG1")} and left == (sequence[-1], "C") and i == length)
                or (left in {("S", "OG"), ("T", "OG1")}
                    and right in {("D", "CG"), ("E", "CD")})
                or (right in {("S", "OG"), ("T", "OG1")}
                    and left in {("D", "CG"), ("E", "CD")})
            )
        else:
            valid = True
        if not valid:
            issues.append(f"bond_{index}:type_endpoint_mismatch:{kind}")
    issues.extend(f"overbonded_atom:{position}:{atom}"
                  for (position, atom), uses in endpoint_uses.items() if uses > 1)
    return {"valid": not issues, "issues": issues}


def _update_record_validity(record: dict):
    record["validity"] = strict_bond_validity(record)
    record["topology_validity"] = topology_chemistry_validity(record)
    record["valid"] = bool(
        record.get("topology_status") == "known"
        and record.get("backbone_valid", False)
        and record["validity"]["valid"]
        and record["topology_validity"]["valid"]
    )
    return record["valid"]


def generated_record_is_valid(record: dict):
    return _update_record_validity(record)


def _import_one_design(args):
    item, root = args
    model_id = item.get("model_id", "bondflow")
    design_id = item.get("design_id", "missing")
    source_path = item.get("structure_path", "")
    if item.get("status", "ok") != "ok" or not source_path:
        return {"id": f"{model_id}:{design_id}", "source": "bondflow", "model_id": model_id,
                "target_id": item.get("target_id", ""), "status": item.get("status", "failed"),
                "topology_status": item.get("topology_status", "unknown"),
                "topology_type": item.get("topology_type", "unknown"), "valid": False,
                "error": item.get("error", "missing generated structure")}
    structure_path = Path(source_path)
    if not structure_path.is_absolute():
        structure_path = root / structure_path
    bonds = item.get("bonds") if isinstance(item.get("bonds"), list) else []
    try:
        ca_coords, atom_coords, distances = _structure_features(
            structure_path, item.get("peptide_chain"), len(item.get("sequence", "")), bonds
        )
    except Exception as exc:
        return {"id": f"{model_id}:{design_id}", "source": "bondflow", "model_id": model_id,
                "structure_path": str(structure_path), "status": "failed",
                "valid": False, "error": f"{type(exc).__name__}: {exc}"}
    record = dict(item)
    record.update({
        "id": f"{model_id}:{design_id}", "source": "bondflow", "model_id": model_id,
        "structure_path": str(structure_path.resolve()), "sequence": item.get("sequence", ""),
        "length": len(item.get("sequence", "")), "bonds": bonds,
        "coordinates_n": int(len(ca_coords)),
        "_shape_feature": _shape_vector({"_ca_coords": ca_coords}),
        "_structure_signature": _structure_signature(ca_coords),
        "bond_distances": distances,
        "backbone_valid": _has_contiguous_backbone(atom_coords, len(item.get("sequence", ""))),
    })
    record["topology_type"] = item.get("topology_type") or (
        "+".join(sorted({b.get("type", "other") for b in bonds})) if bonds else "linear"
    )
    record["valid"] = generated_record_is_valid(record)
    return record


def _structure_features(path, chain_id, length, bonds):
    _require_gemmi()
    structure = gemmi.read_structure(str(path))
    chain = next((c for c in structure[0] if c.name == chain_id), None) if structure else None
    observed_length = int(length) or (len(chain) if chain else 0)
    ca_coords, atom_coords, _ = _chain_geometry(structure, chain_id, observed_length)
    distances = []
    for bond in bonds:
        p1 = atom_coords.get((int(bond["res1"]), str(bond["atom1"]).upper()))
        p2 = atom_coords.get((int(bond["res2"]), str(bond["atom2"]).upper()))
        distances.append(float(np.linalg.norm(p1 - p2)) if p1 is not None and p2 is not None else None)
    return ca_coords, atom_coords, distances


def import_bondflow_manifest(path, workers=None):
    """Import generated structures in parallel and mark strict all-bond validity."""
    path = Path(path)
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    tasks = [(item, str(path.parent)) for item in items]
    worker_count = min(max(1, int(workers or (os.cpu_count() or 1))), max(1, len(tasks)))
    if worker_count == 1:
        return [_import_one_design(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=worker_count,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_import_one_design, tasks, chunksize=16))


def _topology_vector(record, bins=20):
    length = max(2, int(record.get("length") or len(record.get("sequence", ""))))
    vec = np.zeros(len(TOPOLOGY_TYPES) * (1 + 2 * bins) + 4, dtype=float)
    type_index = {name: i for i, name in enumerate(TOPOLOGY_TYPES)}
    for bond in record.get("bonds", []):
        kind = str(bond.get("type", "other"))
        ti = type_index.get(kind, type_index["other"])
        base = ti * (1 + 2 * bins)
        i, j = sorted((int(bond["res1"]), int(bond["res2"])))
        span = min(bins - 1, int(round(abs(j - i) / max(1, length - 1) * (bins - 1))))
        midpoint = min(bins - 1, int(round(((i + j) / 2 - 1) / max(1, length - 1) * (bins - 1))))
        vec[base] += 1.0
        vec[base + 1 + span] += 1.0
        vec[base + 1 + bins + midpoint] += 1.0
    if not record.get("bonds"):
        ti = type_index.get(str(record.get("topology_type", "unknown")), type_index["other"])
        vec[ti * (1 + 2 * bins)] = 1.0
    edges = [(min(int(b["res1"]), int(b["res2"])), max(int(b["res1"]), int(b["res2"])))
             for b in record.get("bonds", [])]
    crossings = nested = separated = 0
    for i, (a, b) in enumerate(edges):
        for c, d in edges[i + 1:]:
            if (a < c < b < d) or (c < a < d < b):
                crossings += 1
            elif (a < c < d < b) or (c < a < b < d):
                nested += 1
            else:
                separated += 1
    vec[-4:] = [crossings, nested, separated, float(record.get("topology_status") == "unknown")]
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def independent_cycle_rank(record):
    """Return the residue-level first Betti number of a peptide covalent graph.

    The sequential peptide backbone contributes ``length - 1`` edges. Each
    distinct declared extra atom-to-atom bond contributes one more edge; the
    union-find calculation also handles disconnected synthetic test records.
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
        endpoint_left = (left, str(bond.get("atom1", "")).upper())
        endpoint_right = (right, str(bond.get("atom2", "")).upper())
        identity = tuple(sorted((endpoint_left, endpoint_right)))
        if not endpoint_left[1] and not endpoint_right[1]:
            identity = (min(left, right), max(left, right))
        if identity in seen_bonds:
            continue
        seen_bonds.add(identity)
        edge_count += 1
        if union(left, right):
            component_count -= 1
    return int(edge_count - length + component_count)


def _shape_vector(record, max_pairs=512, bins=16):
    cached = record.get("_shape_feature")
    if cached is not None:
        return np.asarray(cached, dtype=float)
    raw_coords = record.get("_ca_coords")
    coords = np.asarray(raw_coords if raw_coords is not None else [], dtype=float)
    if coords.ndim != 2 or coords.shape[0] < 2:
        return np.zeros(8 * bins + 5, dtype=float)
    center = coords.mean(axis=0)
    centered = coords - center
    rg = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    scale = max(rg, 1e-6)
    length = coords.shape[0]
    parts = []
    sep_groups = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 7), (8, 12), (13, 20), (21, length))
    for low, high in sep_groups:
        pairs = [(i, j) for i in range(length) for j in range(i + 1, length)
                 if low <= j - i <= high]
        if len(pairs) > max_pairs:
            idx = np.linspace(0, len(pairs) - 1, max_pairs, dtype=int)
            pairs = [pairs[i] for i in idx]
        if not pairs:
            parts.extend([0.0] * bins)
            continue
        values = np.asarray([np.linalg.norm(coords[i] - coords[j]) / scale for i, j in pairs])
        hist, _ = np.histogram(values, bins=np.linspace(0, 5, bins + 1))
        parts.extend((hist / max(1, hist.sum())).tolist())
    cov = np.cov(centered.T) if length > 2 else np.eye(3)
    eig = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0))[::-1]
    eig = eig / max(float(eig.sum()), 1e-8)
    parts.extend([float(length), float(rg), float(eig[0]), float(eig[1]), float(eig[2])])
    return np.asarray(parts, dtype=float)


def _scaled_blocks(records, topology_weight):
    topo = np.vstack([_topology_vector(record) for record in records])
    shape = np.vstack([_shape_vector(record) for record in records])
    topo = StandardScaler().fit_transform(topo)
    shape = StandardScaler().fit_transform(shape)
    w = min(1.0, max(0.0, float(topology_weight)))
    return np.hstack((math.sqrt(w) * topo, math.sqrt(1.0 - w) * shape)).astype(np.float32)


def build_separate_axes(topology_features, structure_features):
    """Fit independent one-component PCAs over the same combined record set."""
    topology_features = np.asarray(topology_features, dtype=float)
    structure_features = np.asarray(structure_features, dtype=float)
    if topology_features.ndim != 2 or structure_features.ndim != 2:
        raise ValueError("Topology and structure features must be 2D matrices")
    if topology_features.shape[0] != structure_features.shape[0]:
        raise ValueError("Topology and structure matrices must contain the same records")

    def first_component(features):
        if features.shape[0] < 2 or features.shape[1] == 0:
            return np.zeros(features.shape[0], dtype=float), 0.0
        scaled = StandardScaler().fit_transform(features)
        if not np.isfinite(scaled).all() or float(np.linalg.norm(scaled)) <= 1e-12:
            return np.zeros(features.shape[0], dtype=float), 0.0
        model = PCA(n_components=1, svd_solver="full")
        scores = model.fit_transform(scaled)[:, 0]
        ratio = float(model.explained_variance_ratio_[0])
        return scores, ratio if math.isfinite(ratio) else 0.0

    topology_axis, topology_variance = first_component(topology_features)
    structure_axis, structure_variance = first_component(structure_features)
    axes = np.column_stack((topology_axis, structure_axis))
    return axes, {"topology_pc1": topology_variance, "structure_pc1": structure_variance}


def build_separate_umap_axes(topology_features, structure_features, n_neighbors=30,
                             min_dist=0.1, random_state=0):
    """Fit independent UMAP(1) axes on pooled samples; keep duplicates together.

    Each block is standardized on all records. UMAP's ``unique`` option fits
    the graph on unique standardized fingerprints and maps coordinates back to
    the original row order, so identical topologies cannot acquire fake spread.
    Fixed seeds use one thread per fit; independent fits can run in processes.
    """
    from inspect import signature
    from umap import UMAP

    blocks = [np.asarray(block, dtype=float) for block in (topology_features, structure_features)]
    if any(block.ndim != 2 for block in blocks):
        raise ValueError("Topology and structure features must be 2D matrices")
    if blocks[0].shape[0] != blocks[1].shape[0]:
        raise ValueError("Topology and structure matrices must contain the same records")
    if any(not np.isfinite(block).all() for block in blocks):
        raise ValueError("UMAP features must contain only finite values")
    if int(n_neighbors) < 2:
        raise ValueError("n_neighbors must be at least 2")
    layout_options = {}
    if "compatibility_layout" in signature(UMAP).parameters:
        layout_options["compatibility_layout"] = True

    axes = []
    for features in blocks:
        if features.shape[0] == 0 or features.shape[1] == 0:
            axes.append(np.zeros(features.shape[0], dtype=float))
            continue
        scaled = StandardScaler().fit_transform(features)
        unique, inverse = np.unique(scaled, axis=0, return_inverse=True)
        if len(unique) < 3:
            # UMAP cannot build a meaningful neighbor graph on one or two sites.
            sites = np.zeros(1) if len(unique) == 1 else np.asarray([-0.5, 0.5])
            axes.append(sites[inverse])
            continue
        model = UMAP(n_components=1, n_neighbors=min(int(n_neighbors), len(unique) - 1),
                     min_dist=float(min_dist), metric="euclidean", init="random",
                     random_state=int(random_state), n_jobs=1, unique=True, **layout_options)
        axes.append(np.asarray(model.fit_transform(scaled))[:, 0])
    return np.column_stack(axes)


def conformation_features_from_shape(shape_features, bins=16):
    """Keep local C-alpha geometry and global anisotropy, excluding size terms."""
    shape_features = np.asarray(shape_features, dtype=float)
    local_width = 4 * int(bins)
    expected_width = 8 * int(bins) + 5
    if shape_features.ndim != 2 or shape_features.shape[1] != expected_width:
        raise ValueError(f"Expected shape fingerprints with {expected_width} columns")
    return np.hstack((shape_features[:, :local_width], shape_features[:, -3:]))


def _shape_features_for_file(args):
    path, requests = args
    path = Path(path)
    try:
        _require_gemmi()
        block = None
        if path.suffix.lower() in {".cif", ".mmcif"}:
            block = gemmi.cif.read_file(str(path)).sole_block()
            structure = gemmi.make_structure_from_block(block)
        else:
            structure = gemmi.read_structure(str(path))
        features = []
        for index, chain_id, length, record_id in requests:
            ca_coords, _, _ = _chain_geometry(structure, chain_id, length, block)
            if len(ca_coords) < 2:
                raise ValueError(f"no usable C-alpha coordinates for {record_id} in chain {chain_id}")
            features.append((index, _shape_vector({"_ca_coords": ca_coords})))
        return features, None
    except Exception as exc:
        return [], {"path": str(path), "error": f"{type(exc).__name__}: {exc}"}


def extract_structure_feature_matrix(records, workers=1):
    """Reuse cached C-alpha fingerprints or extract them in parallel by file."""
    if not records:
        return np.empty((0, 133), dtype=float)
    cached = [record.get("_shape_feature") for record in records]
    if all(feature is not None for feature in cached):
        return np.vstack(cached).astype(float)
    features = [None] * len(records)
    grouped = defaultdict(list)
    for index, record in enumerate(records):
        feature = record.get("_shape_feature")
        if feature is not None:
            features[index] = np.asarray(feature, dtype=float)
            continue
        path = str(record.get("structure_path", ""))
        chain_id = record.get("chain_id") or record.get("peptide_chain")
        if not path or not chain_id:
            raise ValueError(f"Missing structure path or chain ID for {record.get('id', index)}")
        grouped[path].append((index, str(chain_id), int(record.get("length") or len(record.get("sequence", ""))),
                              str(record.get("id", index))))
    tasks = [(path, requests) for path, requests in grouped.items()]
    worker_count = min(max(1, int(workers or 1)), max(1, len(tasks)))
    if worker_count == 1:
        results = map(_shape_features_for_file, tasks)
        for values, error in results:
            if error:
                raise RuntimeError(f"Failed to extract C-alpha features: {error}")
            for index, feature in values:
                features[index] = feature
    else:
        with ProcessPoolExecutor(max_workers=worker_count,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            for values, error in pool.map(_shape_features_for_file, tasks, chunksize=1):
                if error:
                    raise RuntimeError(f"Failed to extract C-alpha features: {error}")
                for index, feature in values:
                    features[index] = feature
    if any(feature is None for feature in features):
        raise RuntimeError("C-alpha feature extraction did not produce a feature for every record")
    return np.vstack(features).astype(float)


def build_joint_embedding(records, topology_weight=0.5, n_neighbors=15,
                         method="spectral", random_state=0, workers=1):
    """Embed records using a weighted topology/shape kNN graph.

    No dense pairwise distance matrix is formed. Spectral embedding consumes a
    sparse affinity graph; UMAP is optional and uses the same scaled features.
    """
    if not records:
        return np.empty((0, 2), dtype=float)
    if len(records) == 1:
        return np.zeros((1, 2), dtype=float)
    features = _scaled_blocks(records, topology_weight)
    if method == "umap":
        try:
            import umap
        except ImportError as exc:
            raise RuntimeError("UMAP requested but umap-learn is not installed") from exc
        return umap.UMAP(n_components=2, n_neighbors=min(int(n_neighbors), len(records) - 1),
                         metric="euclidean", random_state=random_state,
                         transform_seed=random_state, n_jobs=workers).fit_transform(features)
    if method != "spectral":
        raise ValueError(f"Unsupported embedding method: {method}")
    if len(records) < 4:
        return PCA(n_components=2, random_state=random_state).fit_transform(features)
    compressed = TruncatedSVD(n_components=min(32, features.shape[1] - 1, len(records) - 1),
                              n_iter=5, random_state=random_state).fit_transform(features)
    k = min(max(2, int(n_neighbors)), len(records) - 1)
    distances, indices = NearestNeighbors(n_neighbors=k, algorithm="kd_tree", n_jobs=workers).fit(compressed).kneighbors(compressed)
    positive = distances[:, 1:][distances[:, 1:] > 0]
    sigma = float(np.median(positive)) if positive.size else 1.0
    values = np.exp(-np.square(distances / max(sigma, 1e-8)))
    rows = np.repeat(np.arange(len(records)), k)
    graph = coo_matrix((values.ravel(), (rows, indices.ravel())), shape=(len(records), len(records))).tocsr()
    graph = graph.maximum(graph.T)
    component_count, _ = connected_components(graph, directed=False)
    if component_count > 1:
        return PCA(n_components=2, random_state=random_state).fit_transform(compressed)
    try:
        return SpectralEmbedding(n_components=2, affinity="precomputed", eigen_solver="arpack",
                                 random_state=random_state).fit_transform(graph)
    except Exception:
        return TruncatedSVD(n_components=2, random_state=random_state).fit_transform(graph)


def _json_record(record):
    return {key: value for key, value in record.items() if not key.startswith("_")}


def write_jsonl(records: Sequence[dict], path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(_json_record(record), ensure_ascii=True, allow_nan=False) + "\n")


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def _representative_coordinates(record):
    _require_gemmi()
    path = Path(record.get("structure_path", ""))
    if not path.is_file():
        return np.empty((0, 3)), {}
    chain_id = record.get("chain_id") or record.get("peptide_chain")
    block = None
    if path.suffix.lower() in {".cif", ".mmcif"}:
        block = gemmi.cif.read_file(str(path)).sole_block()
        structure = gemmi.make_structure_from_block(block)
    else:
        structure = gemmi.read_structure(str(path))
    if not chain_id and structure and len(structure[0]):
        chain_id = structure[0][0].name
    coords, atoms, _ = _chain_geometry(structure, chain_id, int(record.get("length", 0)), block)
    return coords, atoms


def write_representative_montage(records, representatives, output_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not representatives:
        return
    columns = min(4, len(representatives))
    rows = int(math.ceil(len(representatives) / columns))
    fig = plt.figure(figsize=(columns * 3.2, rows * 3.0), dpi=180)
    source_colors = {"natural": "#287f78", "bondflow": "#d05a3a"}
    for panel, (region_index, record_index, source) in enumerate(representatives, 1):
        ax = fig.add_subplot(rows, columns, panel, projection="3d")
        record = records[record_index]
        try:
            coords, atoms = _representative_coordinates(record)
        except Exception:
            coords, atoms = np.empty((0, 3)), {}
        if len(coords) >= 2:
            coords = np.asarray(coords, dtype=float)
            center = coords.mean(axis=0)
            centered = coords - center
            color = source_colors.get(source, "#666666")
            ax.plot(centered[:, 0], centered[:, 1], centered[:, 2], color=color, linewidth=1.5)
            ax.scatter(centered[0, 0], centered[0, 1], centered[0, 2], color="#222222", s=7)
            for bond in record.get("bonds", []):
                p1 = atoms.get((int(bond["res1"]), str(bond["atom1"]).upper()))
                p2 = atoms.get((int(bond["res2"]), str(bond["atom2"]).upper()))
                if p1 is not None and p2 is not None:
                    p1, p2 = np.asarray(p1) - center, np.asarray(p2) - center
                    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                            color="#333333", linestyle="--", linewidth=1.0)
            extent = max(float(np.ptp(centered, axis=0).max()), 1.0)
            ax.set_xlim(-extent / 2, extent / 2)
            ax.set_ylim(-extent / 2, extent / 2)
            ax.set_zlim(-extent / 2, extent / 2)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=20, azim=45)
        else:
            ax.text2D(0.5, 0.5, "Structure unavailable", transform=ax.transAxes,
                      ha="center", va="center", fontsize=8)
        identifier = record.get("pdb_id") or record.get("design_id") or record.get("id", "")
        identifier = str(identifier)
        if len(identifier) > 18:
            identifier = identifier[:15] + "..."
        ax.set_title(f"R{region_index + 1:02d} | {source} | {record.get('topology_type', 'unknown')}\n"
                     f"{identifier} | {record.get('length', '?')} aa", fontsize=7.5, pad=0)
        ax.set_axis_off()
    legend = [
        Line2D([0], [0], color=source_colors["natural"], lw=2, label="Natural C-alpha trace"),
        Line2D([0], [0], color=source_colors["bondflow"], lw=2, label="BondFlow C-alpha trace"),
        Line2D([0], [0], color="#333333", lw=1, linestyle="--", label="Additional covalent bond"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Representative peptide structures by landscape region", fontsize=12)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    fig.savefig(Path(output_root) / "representative_structures.png")
    plt.close(fig)


def select_regions(records, coords, n_regions=8, random_state=0):
    if not records:
        return [], []
    distinct_points = np.unique(np.round(coords, decimals=8), axis=0).shape[0]
    k = min(max(1, int(n_regions)), len(records), distinct_points)
    labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(coords)
    centers = np.vstack([coords[labels == i].mean(axis=0) for i in range(k)])
    representatives = []
    for region in range(k):
        for source in sorted({str(record.get("source", "unknown")) for record in records}):
            members = np.asarray([i for i, record in enumerate(records)
                                  if labels[i] == region and str(record.get("source", "unknown")) == source])
            if not len(members):
                continue
            distances = np.linalg.norm(coords[members] - centers[region], axis=1)
            representatives.append((region, int(members[int(np.argmin(distances))]), source))
    return labels.tolist(), representatives


def annotate_reference_overlap(records):
    """Mark BondFlow topology and topology/region combinations absent in nature."""
    natural = [record for record in records if record.get("source") == "natural"]
    generated = [record for record in records if record.get("source") == "bondflow"]
    natural_topologies = {topology_key(record) for record in natural}
    natural_pairs = {(topology_key(record), record.get("region")) for record in natural}
    generated_topologies = {topology_key(record) for record in generated}
    generated_pairs = {(topology_key(record), record.get("region")) for record in generated}
    novel_topologies = generated_topologies - natural_topologies
    for record in generated:
        key = topology_key(record)
        pair = (key, record.get("region"))
        record["topology_novel_vs_natural"] = key not in natural_topologies
        record["topology_region_novel_vs_natural"] = pair not in natural_pairs
    return {
        "natural_unique_topologies": len(natural_topologies),
        "bondflow_unique_topologies": len(generated_topologies),
        "shared_unique_topologies": len(natural_topologies & generated_topologies),
        "bondflow_topologies_only": len(generated_topologies - natural_topologies),
        "natural_topology_region_pairs": len(natural_pairs),
        "bondflow_topology_region_pairs": len(generated_pairs),
        "shared_topology_region_pairs": len(natural_pairs & generated_pairs),
        "bondflow_topology_region_pairs_only": len(generated_pairs - natural_pairs),
        "bondflow_pairs_new_topology": sum(1 for key, _ in generated_pairs if key in novel_topologies),
        "bondflow_pairs_known_topology_new_region": sum(
            1 for key, region in generated_pairs
            if key in natural_topologies and (key, region) not in natural_pairs
        ),
    }


def write_visualization(records, coords, output_root, n_regions=8, random_state=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    from matplotlib.lines import Line2D

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    labels, representatives = select_regions(records, coords, n_regions=n_regions, random_state=random_state)
    region_count = max(labels, default=-1) + 1
    centers = np.vstack([coords[np.asarray(labels) == i].mean(axis=0) for i in range(region_count)])
    for record, label in zip(records, labels):
        record["region"] = int(label) + 1
    overlap = annotate_reference_overlap(records)
    cycle_rank = np.asarray([independent_cycle_rank(record) for record in records], dtype=int)
    for record, rank in zip(records, cycle_rank):
        record["independent_cycle_rank"] = int(rank)
    overlap["independent_cycle_rank_counts"] = dict(sorted(
        Counter(int(rank) for rank in cycle_rank).items()))
    overlap["main_figure_encoding"] = (
        "Point color is the residue-level independent cycle rank beta1 = E - V + C; "
        "marker shape is source; joint embedding coordinates are unchanged."
    )
    topology_names = sorted({str(record.get("topology_type", "unknown")) for record in records})
    colors = {name: plt.cm.tab20(i % 20) for i, name in enumerate(topology_names)}
    fig, ax = plt.subplots(figsize=(10, 8), dpi=180)
    sources = sorted({str(record.get("source", "unknown")) for record in records})
    markers = {"natural": "o", "bondflow": "^"}
    for name in topology_names:
        for source in sources:
            indices = [i for i, record in enumerate(records)
                       if str(record.get("topology_type", "unknown")) == name
                       and str(record.get("source", "unknown")) == source]
            if indices:
                ax.scatter(coords[indices, 0], coords[indices, 1], s=13, alpha=0.62,
                           color=colors[name], marker=markers.get(source, "s"),
                           label=f"{name} / {source}", linewidths=0)
    for region, center in enumerate(centers, 1):
        ax.scatter(center[0], center[1], s=52, facecolors="none", edgecolors="black", linewidths=1.0)
        ax.annotate(f"R{region}", center, xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Joint embedding 1")
    ax.set_ylabel("Joint embedding 2")
    ax.set_title("Peptide topology--conformation landscape")
    ax.legend(frameon=False, fontsize=7, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(output_root / "landscape.png")
    plt.close(fig)

    # The joint coordinates are unchanged; beta1 is an interpretable overlay
    # showing the number of independent covalent cycles, while marker shape
    # keeps the natural/BondFlow source visible.
    minimum_rank = int(cycle_rank.min()) if len(cycle_rank) else 0
    maximum_rank = int(cycle_rank.max()) if len(cycle_rank) else 0
    rank_cmap = plt.get_cmap("viridis", maximum_rank - minimum_rank + 1)
    rank_norm = BoundaryNorm(np.arange(minimum_rank - 0.5, maximum_rank + 1.5, 1),
                             rank_cmap.N)
    fig, ax = plt.subplots(figsize=(10, 8), dpi=180)
    markers = {"natural": "o", "bondflow": "^"}
    source_counts = Counter(str(record.get("source", "unknown")) for record in records)
    for source in sources:
        indices = np.asarray([i for i, record in enumerate(records)
                              if str(record.get("source", "unknown")) == source], dtype=int)
        if len(indices):
            ax.scatter(coords[indices, 0], coords[indices, 1], c=cycle_rank[indices],
                       cmap=rank_cmap, norm=rank_norm, marker=markers.get(source, "s"),
                       s=13 if source == "natural" else 25,
                       alpha=0.48 if source == "natural" else 0.82,
                       linewidths=0, rasterized=True)
    mappable = ax.collections[-1] if ax.collections else None
    if mappable is not None:
        colorbar = fig.colorbar(mappable, ax=ax, pad=0.02,
                                ticks=np.arange(minimum_rank, maximum_rank + 1))
        colorbar.set_label("Independent cycle rank (β1)")
    handles = [Line2D([], [], marker=markers.get(source, "s"), linestyle="", color="#777777",
                      markerfacecolor="#777777", markeredgewidth=0, markersize=6,
                      label=f"{source.capitalize()} (n={source_counts[source]:,})")
               for source in sources]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
    ax.set_xlabel("Joint embedding 1")
    ax.set_ylabel("Joint embedding 2")
    ax.set_title("Peptide joint embedding colored by independent cycle rank")
    fig.tight_layout()
    fig.savefig(output_root / "landscape_beta1.png")
    fig.savefig(output_root / "landscape_beta1.pdf")
    plt.close(fig)

    natural_points = [i for i, record in enumerate(records) if record.get("source") == "natural"]
    fig, ax = plt.subplots(figsize=(10, 8), dpi=180)
    ax.scatter(coords[natural_points, 0], coords[natural_points, 1], s=9, alpha=0.18,
               color="#888888", label="Natural reference", linewidths=0)
    categories = [
        ("BondFlow: new topology + region", lambda r: r.get("topology_region_novel_vs_natural") and r.get("topology_novel_vs_natural"), "#c43c39", "*", 48),
        ("BondFlow: known topology + new region", lambda r: r.get("topology_region_novel_vs_natural") and not r.get("topology_novel_vs_natural"), "#267f65", "^", 24),
        ("BondFlow: observed topology-region pair", lambda r: not r.get("topology_region_novel_vs_natural"), "#2878a5", "^", 16),
    ]
    for label, predicate, color, marker, size in categories:
        indices = [i for i, record in enumerate(records) if record.get("source") == "bondflow" and predicate(record)]
        if indices:
            ax.scatter(coords[indices, 0], coords[indices, 1], s=size, alpha=0.82,
                       color=color, marker=marker, label=label, linewidths=0)
    ax.set_xlabel("Joint embedding 1")
    ax.set_ylabel("Joint embedding 2")
    ax.set_title("BondFlow topology/region novelty vs natural reference")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_root / "landscape_novelty.png")
    plt.close(fig)

    rep_root = output_root / "representatives"
    rep_root.mkdir(exist_ok=True)
    with (output_root / "representatives.csv").open("w", newline="") as handle:
        fields = ["region", "index", "id", "source", "model_id", "topology_type", "independent_cycle_rank",
                  "topology_novel_vs_natural", "topology_region_novel_vs_natural", "valid", "structure_path"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for region_index, index, source in representatives:
            record = records[index]
            source_path = Path(record.get("structure_path", ""))
            copied = ""
            if source_path.is_file():
                region = region_index + 1
                destination = rep_root / f"region_{region:02d}_{source}_{_safe_name(record.get('id', index))}{source_path.suffix}"
                shutil.copy2(source_path, destination)
                copied = str(destination)
            else:
                region = region_index + 1
            writer.writerow({"region": region, "index": index, "id": record.get("id", ""),
                             "source": record.get("source", ""), "model_id": record.get("model_id", ""),
                             "topology_type": record.get("topology_type", "unknown"),
                             "independent_cycle_rank": record.get("independent_cycle_rank", 0),
                             "topology_novel_vs_natural": record.get("topology_novel_vs_natural", False),
                             "topology_region_novel_vs_natural": record.get("topology_region_novel_vs_natural", False),
                             "valid": record.get("valid", True), "structure_path": copied or source_path})
    with (output_root / "representatives.pml").open("w") as handle:
        handle.write("hide everything\nshow cartoon\n")
        for region_index, index, source in representatives:
            region = region_index + 1
            record = records[index]
            source_path = Path(record.get("structure_path", ""))
            copied = rep_root / f"region_{region:02d}_{source}_{_safe_name(record.get('id', index))}{source_path.suffix}"
            if copied.is_file():
                object_name = f"region_{region:02d}_{source}"
                handle.write(f"load {copied.resolve()}, {object_name}\n")
                handle.write(f"color {'lightblue' if source == 'natural' else 'salmon'}, {object_name}\n")
                chain_id = record.get("auth_chain_id") or record.get("chain_id") or record.get("peptide_chain")
                if chain_id:
                    handle.write(f"remove not ({object_name} and chain {chain_id})\n")
                handle.write(f"orient {object_name}\n")
    write_representative_montage(records, representatives, output_root)
    return labels, representatives, overlap


def _region_occupancy(records, labels):
    occupancy = defaultdict(lambda: defaultdict(int))
    for record, label in zip(records, labels):
        occupancy[str(record.get("source", "unknown"))][str(int(label) + 1)] += 1
    return {source: dict(sorted(regions.items(), key=lambda item: int(item[0])))
            for source, regions in occupancy.items()}


def _embedding_counts(records):
    natural = [record for record in records if record.get("source") == "natural"]
    generated = [record for record in records if record.get("source") == "bondflow"]
    natural_topologies = {topology_key(record) for record in natural}
    generated_topologies = {topology_key(record) for record in generated}
    natural_pairs = {(topology_key(record), record.get("region")) for record in natural}
    generated_pairs = {(topology_key(record), record.get("region")) for record in generated}
    return {
        "unique_topologies": len(natural_topologies | generated_topologies),
        "unique_topologies_natural": len(natural_topologies),
        "unique_topologies_bondflow": len(generated_topologies),
        "unique_topology_region_pairs": len(natural_pairs | generated_pairs),
        "unique_topology_region_pairs_natural": len(natural_pairs),
        "unique_topology_region_pairs_bondflow": len(generated_pairs),
    }


def _topology_chemistry_rejections(records):
    counts = Counter()
    for record in records:
        if (record.get("topology_status") == "known"
                and record.get("backbone_valid", False)
                and strict_bond_validity(record)["valid"]
                and not topology_chemistry_validity(record)["valid"]):
            counts[str(record.get("source", "unknown"))] += 1
    return dict(counts)


def filter_axis_records(records, min_length=4, max_length=60, min_standard_fraction=1.0):
    natural_candidates = []
    generated_candidates = []
    for record in records:
        source = record.get("source")
        if source == "natural":
            if not is_natural_sequence_candidate(
                    record.get("sequence", ""), min_length, max_length, min_standard_fraction):
                continue
            natural_candidates.append(record)
            _update_record_validity(record)
        elif source == "bondflow":
            generated_candidates.append(record)
            _update_record_validity(record)
    natural_valid = [record for record in natural_candidates if record.get("valid", False)]
    generated_valid = [record for record in generated_candidates if record.get("valid", False)]
    return natural_valid + generated_valid, {
        "n_natural_sequence_candidates": len(natural_candidates),
        "n_valid_natural": len(natural_valid),
        "n_bondflow_records": len(generated_candidates),
        "n_valid_bondflow": len(generated_valid),
        "n_valid_total": len(natural_valid) + len(generated_valid),
        "natural_min_length": int(min_length),
        "natural_max_length": int(max_length),
        "natural_min_standard_fraction": float(min_standard_fraction),
    }


def plot_topology_structure_axes(records, axes, output_root, variance=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=200)
    for source, color, marker, size, alpha, label in (
        ("natural", "#43847b", "o", 8, 0.27, "Natural"),
        ("bondflow", "#d4543d", "^", 25, 0.86, "BondFlow"),
    ):
        indices = [i for i, record in enumerate(records) if record.get("source") == source]
        if indices:
            ax.scatter(axes[indices, 0], axes[indices, 1], c=color, marker=marker,
                       s=size, alpha=alpha, linewidths=0, label=f"{label} (n={len(indices):,})",
                       rasterized=True)
    ax.axhline(0, color="#999999", linewidth=0.6, alpha=0.45)
    ax.axvline(0, color="#999999", linewidth=0.6, alpha=0.45)
    ax.set_xlabel("Topology PCA 1")
    ax.set_ylabel("Cα conformation PCA 1")
    ax.set_title("Peptide topology–structure landscape")
    if variance:
        ax.text(0.015, 0.015,
                f"PC1 variance: topology {variance['topology_pc1']:.1%}; "
                f"structure {variance['structure_pc1']:.1%}",
                transform=ax.transAxes, fontsize=8, color="#444444")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(output_root / "topology_structure_axes.png")
    plt.close(fig)

    fields = ["id", "source", "sequence", "length", "topology_type",
              "topology_pc1", "structure_pc1", "structure_path"]
    with (output_root / "topology_structure_axes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record, point in zip(records, axes):
            writer.writerow({"id": record.get("id", ""), "source": record.get("source", ""),
                             "sequence": record.get("sequence", ""), "length": record.get("length", ""),
                             "topology_type": record.get("topology_type", "unknown"),
                             "topology_pc1": float(point[0]), "structure_pc1": float(point[1]),
                             "structure_path": record.get("structure_path", "")})


def write_separate_axis_landscape(records, output_root, workers=1, shape_features=None,
                                  conformation_features=None):
    topology_features = np.vstack([_topology_vector(record) for record in records])
    if conformation_features is None:
        if shape_features is None:
            shape_features = extract_structure_feature_matrix(records, workers=workers)
        conformation_features = conformation_features_from_shape(shape_features)
    else:
        conformation_features = np.asarray(conformation_features, dtype=float)
    axes, variance = build_separate_axes(topology_features, conformation_features)
    plot_topology_structure_axes(records, axes, output_root, variance=variance)
    for record, point in zip(records, axes):
        record["topology_pc1"] = float(point[0])
        record["structure_pc1"] = float(point[1])
    output_root = Path(output_root)
    write_jsonl(records, output_root / "topology_structure_axes_records.jsonl")
    np.savez_compressed(output_root / "topology_structure_axes_features.npz",
                        ids=np.asarray([str(r.get("id", "")) for r in records]),
                        topology_features=topology_features.astype(np.float32),
                        conformation_features=conformation_features.astype(np.float32),
                        axes=axes.astype(np.float32))
    return {"n_records": len(records), "topology_pc1_variance": variance["topology_pc1"],
            "structure_pc1_variance": variance["structure_pc1"],
            "axis_method": "independent PCA(1) on pooled natural and BondFlow records"}


def refresh_topology_structure_axes(output_root, workers=1, min_length=4,
                                    max_length=60, min_standard_fraction=1.0):
    output_root = Path(output_root)
    records_path = output_root / "records_with_embedding.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    selected, counts = filter_axis_records(records, min_length=min_length, max_length=max_length,
                                            min_standard_fraction=min_standard_fraction)
    cached_shape_features = None
    cached_conformation_features = None
    feature_path = output_root / "topology_structure_axes_features.npz"
    if feature_path.is_file():
        with np.load(feature_path) as cached:
            cached_ids = cached["ids"].astype(str).tolist()
            selected_ids = [str(record.get("id", "")) for record in selected]
            if cached_ids == selected_ids:
                if "conformation_features" in cached:
                    cached_conformation_features = cached["conformation_features"]
                elif "structure_features" in cached:
                    cached_shape_features = cached["structure_features"]
    axis_summary = write_separate_axis_landscape(
        selected, output_root, workers=workers, shape_features=cached_shape_features,
        conformation_features=cached_conformation_features
    )
    summary = {**counts, **axis_summary,
               "natural_candidate_filter": (
                   f"length {min_length}-{max_length}; at least "
                   f"{min_standard_fraction:.0%} canonical amino acids"
               ),
               "structure_axis_features": "C-alpha distance distributions at sequence separations 1-4 plus global anisotropy",
               "validity_filter": "complete backbone; bond distances; typed endpoints; no reused bond atoms",
               "sample_budget_or_length_matching": False,
               "pca_fit_population": "all selected natural and BondFlow records together",
               "pca_axis_sign": "arbitrary; scores are comparable within this fitted dataset"}
    (output_root / "topology_structure_axes_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True)
    )
    return summary


def refresh_visualization(output_root, n_regions=8, random_state=0):
    """Rebuild plots/representatives from saved coordinates without rescanning CIFs."""
    output_root = Path(output_root)
    records_path = output_root / "records_with_embedding.jsonl"
    coords_path = output_root / "embedding.npy"
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    previous_embedded = [record for record in records if record.get("included_in_embedding")]
    previous_coords = np.load(coords_path)
    if len(previous_embedded) != len(previous_coords):
        raise ValueError(f"Saved records/embedding mismatch: {len(previous_embedded)} records, {len(previous_coords)} points")
    for record in records:
        _update_record_validity(record)
        record["included_in_embedding"] = False
        for key in ("embedding_x", "embedding_y", "region", "topology_novel_vs_natural",
                    "topology_region_novel_vs_natural"):
            record.pop(key, None)
    embedded, retained_coords = [], []
    for record, point in zip(previous_embedded, previous_coords):
        if record["valid"]:
            record["included_in_embedding"] = True
            embedded.append(record)
            retained_coords.append(point)
    coords = np.asarray(retained_coords, dtype=float).reshape((-1, 2))
    np.save(coords_path, coords)
    labels, _, overlap = write_visualization(embedded, coords, output_root,
                                              n_regions=n_regions, random_state=random_state)
    for record, point, label in zip(embedded, coords, labels):
        record["embedding_x"] = float(point[0])
        record["embedding_y"] = float(point[1])
        record["region"] = int(label) + 1
    write_jsonl(records, records_path)
    raw_records_path = output_root / "records.jsonl"
    if raw_records_path.exists():
        raw_records = [json.loads(line) for line in raw_records_path.read_text().splitlines() if line.strip()]
        updated = {(record.get("source"), record.get("id")): record for record in records}
        for record in raw_records:
            current = updated.get((record.get("source"), record.get("id")))
            if current is not None:
                for key in ("valid", "validity", "topology_validity"):
                    if key in current:
                        record[key] = current[key]
        write_jsonl(raw_records, raw_records_path)
    summary_path = output_root / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update(overlap)
    summary.update(_embedding_counts(embedded))
    summary["n_records"] = len(records)
    summary["n_valid_natural"] = sum(record.get("source") == "natural" and record["valid"]
                                     for record in records)
    summary["n_valid_bondflow"] = sum(record.get("source") == "bondflow" and record["valid"]
                                      for record in records)
    summary["n_valid_records"] = len(embedded)
    summary["n_unique_valid_bondflow"] = summary["n_valid_bondflow"]
    summary["topology_chemistry_rejections"] = _topology_chemistry_rejections(records)
    summary["n_regions"] = len(set(labels))
    summary["region_occupancy"] = _region_occupancy(embedded, labels)
    summary.pop("topology_signature_cyclic_rotation_invariant", None)
    summary["topology_count_signature_cyclic_rotation_invariant"] = True
    summary["embedding_coordinates_reused"] = True
    summary["removed_invalid_embedding_points"] = max(
        int(summary.get("removed_invalid_embedding_points", 0)), len(previous_embedded) - len(embedded)
    )
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True))
    return summary


def _load_manifests(paths, workers=None):
    records = []
    for path in paths or []:
        records.extend(import_bondflow_manifest(path, workers=workers))
    return records


def run(args):
    if args.refresh_topology_structure_axes:
        return refresh_topology_structure_axes(
            args.output_root, workers=args.workers, min_length=args.min_length,
            max_length=args.max_length, min_standard_fraction=args.min_standard_fraction
        )
    if args.refresh_visualization:
        return refresh_visualization(args.output_root, n_regions=args.regions, random_state=args.seed)
    natural, errors = scan_cif_root(args.natural_root, workers=args.workers,
                                    min_length=args.min_length, max_length=args.max_length,
                                    max_files=args.max_files,
                                    min_standard_fraction=args.min_standard_fraction,
                                    progress=not args.quiet)
    natural = deduplicate_records(natural)
    generated = _load_manifests(args.bondflow_manifest, workers=args.workers)
    records = natural + generated
    valid_natural = [record for record in natural if bool(record.get("valid", False))]
    valid_generated = [record for record in generated if bool(record.get("valid", False))]
    valid_records = valid_natural + deduplicate_records(valid_generated)
    if not valid_records:
        raise RuntimeError("No peptide records were extracted")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, output_root / "records.jsonl")
    with (output_root / "scan_errors.jsonl").open("w") as handle:
        for error in errors:
            handle.write(json.dumps(error, ensure_ascii=True) + "\n")
    coords = build_joint_embedding(valid_records, topology_weight=args.topology_weight,
                                   n_neighbors=args.neighbors, method=args.embedding,
                                   random_state=args.seed, workers=args.workers)
    np.save(output_root / "embedding.npy", coords)
    labels, representatives, overlap = write_visualization(
        valid_records, coords, output_root, n_regions=args.regions, random_state=args.seed
    )
    separate_axis_summary = write_separate_axis_landscape(
        valid_records, output_root, workers=args.workers
    )
    embedded_ids = {id(record) for record in valid_records}
    for record, point, label in zip(valid_records, coords, labels):
        record["embedding_x"] = float(point[0])
        record["embedding_y"] = float(point[1])
        record["region"] = int(label) + 1
        record["included_in_embedding"] = True
    for record in records:
        record["included_in_embedding"] = id(record) in embedded_ids
    write_jsonl(records, output_root / "records_with_embedding.jsonl")
    summary = {
        "n_natural": len(natural), "n_bondflow": len(generated), "n_records": len(records),
        "n_valid_natural": sum(bool(r.get("valid")) for r in natural),
        "n_valid_records": len(valid_records),
        "n_scan_errors": len(errors), "n_regions": len(set(labels)),
        "n_valid_bondflow": sum(bool(r.get("valid")) for r in generated),
        "n_unique_valid_bondflow": len(deduplicate_records(valid_generated)),
        **_embedding_counts(valid_records),
        "embedding": args.embedding, "topology_weight": args.topology_weight,
        "min_length": args.min_length, "max_length": args.max_length,
        "region_occupancy": _region_occupancy(valid_records, labels),
        "topology_count_signature_cyclic_rotation_invariant": True,
        "topology_chemistry_rejections": _topology_chemistry_rejections(records),
        "separate_topology_structure_axes": separate_axis_summary,
    }
    summary.update(overlap)
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True))
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--natural-root", default="/data/xjt/BondFlow/ALL_MMCIF/ASSEMBLY_ALL_DATASET")
    parser.add_argument("--bondflow-manifest", action="append", default=[])
    parser.add_argument("--output-root", default="outputs/peptide_landscape")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--min-length", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=60)
    parser.add_argument("--min-standard-fraction", type=float, default=1.0)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--embedding", choices=("spectral", "umap"), default="spectral")
    parser.add_argument("--topology-weight", type=float, default=0.5)
    parser.add_argument("--neighbors", type=int, default=15)
    parser.add_argument("--regions", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--refresh-visualization", action="store_true",
                        help="rebuild figures and representative structures from an existing output root")
    parser.add_argument("--refresh-topology-structure-axes", action="store_true",
                        help="rebuild separate topology/conformation PCA axes from saved records")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    summary = run(args)
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
