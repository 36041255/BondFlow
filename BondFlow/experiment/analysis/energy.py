import os
import time
import glob
from contextlib import contextmanager
import tempfile
import pandas as pd
import numpy as np
import pyrosetta
from pyrosetta import *
from pyrosetta.rosetta.core.chemical import VariantType
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.core.id import AtomID
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from Bio.PDB import MMCIFParser, PDBIO
from pyrosetta.rosetta.core.scoring.constraints import AmbiguousConstraint, DihedralConstraint
from pyrosetta.rosetta.core.scoring import packstat as _packstat
from BondFlow.experiment.analysis.knottin_distributed import energy_record_complete
# ======================== 核心辅助函数 ========================


@contextmanager
def _atomic_relaxed_output(destination):
    """Publish a relaxed PDB only after dumping and LINK injection succeed."""
    fd, temporary = tempfile.mkstemp(prefix='.relaxed_', suffix='.pdb',
                                     dir=os.path.dirname(os.path.abspath(destination)))
    os.close(fd)
    try:
        yield temporary
        with open(temporary) as handle:
            if not any(line.startswith(('ATOM  ', 'HETATM', 'ATOM ')) for line in handle):
                raise ValueError(f'Relaxed PDB contains no atom records: {destination}')
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def _extra_res_fa_paths():
    """
    Extra residue params shipped with this repo (for covalent LINKs like SER/THR ester bonds).
    """
    base = os.path.join(os.path.dirname(__file__), "rosetta_params")
    return [
        os.path.join(base, "SERX.params"),
        os.path.join(base, "THRX.params"),
        os.path.join(base, "TYRX.params"),
    ]


def _init_pyrosetta_once():
    """
    Initialize PyRosetta exactly once per process, loading our extra residue types.
    Safe to call multiple times.
    """
    import pyrosetta
    from pyrosetta import rosetta

    if rosetta.basic.was_init_called():
        return

    flags = "-ignore_unrecognized_res true -mute all -multithreading:total_threads 1"
    for p in _extra_res_fa_paths():
        if os.path.exists(p):
            flags += f" -extra_res_fa {p}"
    pyrosetta.init(flags)

def _find_chain_index_by_pdb_letter(pose, chain_letter: str):
    """
    Return pose chain index (1..num_chains) whose PDB chain ID matches chain_letter.
    If pose has no pdb_info or not found, returns None.
    """
    try:
        pdb_info = pose.pdb_info()
    except Exception:
        pdb_info = None
    if not pdb_info:
        return None

    chain_letter = (chain_letter or "").strip()
    if not chain_letter:
        return None

    for chain_idx in range(1, pose.num_chains() + 1):
        start = pose.chain_begin(chain_idx)
        try:
            if pdb_info.chain(start) == chain_letter:
                return chain_idx
        except Exception:
            continue
    return None


def _ligand_pose_from_chainA_or_all(pose, ligand_chain_letter: str = "A"):
    """
    For complexes: return Pose corresponding to chain with PDB chain ID == ligand_chain_letter.
    For monomers (single chain) or if pdb_info missing: return full pose.
    """
    if pose.num_chains() <= 1:
        return pose.clone()

    chain_idx = _find_chain_index_by_pdb_letter(pose, ligand_chain_letter)
    if chain_idx is None:
        # Fallback: assume chain 1 is ligand if not annotated.
        chain_idx = 1
    return pose.split_by_chain(chain_idx)


def _make_ligand_movemap(pose, ligand_chain_letter: str = "A"):
    """
    MoveMap that allows backbone/sidechain moves only on ligand chain (PDB chain letter).
    If cannot identify, defaults to allowing moves on chain 1.
    """
    from pyrosetta import rosetta

    mm = rosetta.core.kinematics.MoveMap()
    mm.set_bb(False)
    mm.set_chi(False)
    mm.set_jump(False)

    # Determine ligand residues in the full pose:
    chain_idx = _find_chain_index_by_pdb_letter(pose, ligand_chain_letter)
    if chain_idx is None:
        chain_idx = 1

    start = pose.chain_begin(chain_idx)
    end = pose.chain_end(chain_idx)
    for i in range(start, end + 1):
        mm.set_bb(i, True)
        mm.set_chi(i, True)
    return mm


def _compute_pnear_from_ensemble(energies, rmsds, kT: float = 1.0, rmsd_lambda: float = 1.5) -> float:
    """
    PNear = sum_i exp(-(E_i-Emin)/kT) * exp(-(r_i/lambda)^2) / sum_i exp(-(E_i-Emin)/kT)
    """
    if len(energies) == 0:
        return float("nan")
    if kT <= 0 or rmsd_lambda <= 0:
        return float("nan")

    E = np.asarray(energies, dtype=float)
    R = np.asarray(rmsds, dtype=float)
    Emin = np.min(E)
    w = np.exp(-(E - Emin) / float(kT))
    near = np.exp(-np.square(R / float(rmsd_lambda)))
    denom = np.sum(w)
    if denom <= 0:
        return float("nan")
    return float(np.sum(w * near) / denom)

def _is_head_to_tail_backbone_cyclized(pose) -> bool:
    """
    Detect canonical N-terminus <-> C-terminus backbone cyclization (polymeric connection).
    """
    try:
        n = pose.total_residue()
        if n < 2:
            return False
        r1 = pose.residue(1)
        rn = pose.residue(n)
        # For a head-to-tail cyclized peptide, residue 1 has LOWER connected to n, and residue n has UPPER connected to 1.
        return (r1.connected_residue_at_lower() == n) and (rn.connected_residue_at_upper() == 1)
    except Exception:
        return False


def _pose_chain_index_for_residue(pose, resi: int) -> int | None:
    """1-based Rosetta chain index containing residue index resi, or None."""
    try:
        r = int(resi)
        for ci in range(1, pose.num_chains() + 1):
            if pose.chain_begin(ci) <= r <= pose.chain_end(ci):
                return ci
    except Exception:
        pass
    return None


def _link_spec_is_interchain(pose, spec) -> bool:
    """True if link spec (p1, a1, p2, a2, r1, r2) connects two different chains."""
    try:
        p1, p2 = int(spec[0]), int(spec[2])
    except Exception:
        return False
    c1 = _pose_chain_index_for_residue(pose, p1)
    c2 = _pose_chain_index_for_residue(pose, p2)
    if c1 is None or c2 is None:
        return False
    return c1 != c2


def _iter_interchain_disulfides_in_pose(pose):
    """
    Yield unique inter-chain disulfide residue pairs as (min_resi, max_resi).
    Detection uses bonded crosslinks in pose and SG-SG atom names.
    """
    seen = set()
    for (p1, a1, p2, a2, _r1, _r2) in _iter_crosslinks_in_pose(pose):
        a1u = str(a1).strip().upper()
        a2u = str(a2).strip().upper()
        if not (a1u == "SG" and a2u == "SG"):
            continue
        if not _link_spec_is_interchain(pose, (p1, a1, p2, a2, "", "")):
            continue
        i, j = (int(p1), int(p2))
        key = (i, j) if i < j else (j, i)
        if key in seen:
            continue
        seen.add(key)
        yield key


def _pose_clear_all_constraints(pose) -> None:
    """Remove all scoring constraints from pose (best-effort across PyRosetta builds)."""
    try:
        cs = pose.constraint_set()
        if cs is not None and hasattr(cs, "clear"):
            cs.clear()
            return
    except Exception:
        pass
    try:
        from pyrosetta import rosetta
        empty = rosetta.core.scoring.constraints.ConstraintSet()
        pose.constraint_set(empty)
    except Exception:
        try:
            pose.remove_constraints()
        except Exception:
            pass


def _default_link_csv_path():
    # energy.py is BondFlow/experiment/analysis/energy.py, so ../../config/link.csv is BondFlow/config/link.csv
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config", "link.csv"))


def _load_link_rules(link_csv_path: str | None = None):
    """
    Load link geometry rules from BondFlow/config/link.csv.
    Returns dict keyed by (res1, res2, atom1, atom2) with geometric params.
    """
    path = link_csv_path or _default_link_csv_path()
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    rules = {}
    for _, row in df.iterrows():
        try:
            key = (
                str(row["res1"]).strip().upper(),
                str(row["res2"]).strip().upper(),
                str(row["atom1"]).strip().upper(),
                str(row["atom2"]).strip().upper(),
            )
            rules[key] = {
                "avg_distance": float(row["avg_distance"]),
                "angle_i_ref_deg": float(row["angle_i_ref_deg"]) if str(row.get("angle_i_ref_deg", "")).strip() != "" else None,
                "angle_i_anchor": str(row.get("angle_i_anchor", "")).strip().upper(),
                "angle_j_ref_deg": float(row["angle_j_ref_deg"]) if str(row.get("angle_j_ref_deg", "")).strip() != "" else None,
                "angle_j_anchor": str(row.get("angle_j_anchor", "")).strip().upper(),
                "dihedral_1_ref_deg": float(row["dihedral_1_ref_deg"]) if str(row.get("dihedral_1_ref_deg", "")).strip() != "" else None,
                "dihedral_1_anchor_i": str(row.get("dihedral_1_anchor_i", "")).strip().upper(),
                "dihedral_1_anchor_j": str(row.get("dihedral_1_anchor_j", "")).strip().upper(),
                "dihedral_1_planar": str(row.get("dihedral_1_planar", "")).strip().upper() == "TRUE",
                "dihedral_2_ref_deg": float(row["dihedral_2_ref_deg"]) if str(row.get("dihedral_2_ref_deg", "")).strip() != "" else None,
                "dihedral_2_anchor_i": str(row.get("dihedral_2_anchor_i", "")).strip().upper(),
                "dihedral_2_anchor_j": str(row.get("dihedral_2_anchor_j", "")).strip().upper(),
                "dihedral_2_planar": str(row.get("dihedral_2_planar", "")).strip().upper() == "TRUE",
            }
        except Exception:
            continue
    return rules


def _iter_pdb_link_records(pose, pdb_path):
    """
    Yield LINK-like bond specifications from a PDB file:
    (p1, atom1, p2, atom2, res1_name3, res2_name3)
    """
    if not pdb_path or not os.path.exists(pdb_path):
        return
    with open(pdb_path, "r") as f:
        for line in f:
            if not line.startswith("LINK"):
                continue
            try:
                a1 = line[12:16].strip()
                c1 = line[21].strip() if line[21].strip() else line[20].strip()
                r1 = int(line[22:26].strip())

                a2 = line[42:46].strip()
                c2 = line[51].strip() if line[51].strip() else line[50].strip()
                r2 = int(line[52:56].strip())

                p1 = find_residue_index(pose, c1, r1)
                p2 = find_residue_index(pose, c2, r2)
                if p1 == 0 or p2 == 0:
                    continue
                res1 = pose.residue(p1).name3()
                res2 = pose.residue(p2).name3()
                yield (p1, a1, p2, a2, res1, res2)
            except Exception:
                continue


def _iter_bond_csv_records(pose, bond_file):
    """
    Yield custom bond specifications from the CSV bond file used by apply_custom_bonds():
    (p1, atom1, p2, atom2, res1_name3, res2_name3)
    """
    if not bond_file or not os.path.exists(bond_file):
        return
    try:
        df = pd.read_csv(bond_file)
    except Exception:
        return
    needed = ["res1_chain", "res1_idx", "atom1_name", "res2_chain", "res2_idx", "atom2_name"]
    if not all(c in df.columns for c in needed):
        return
    for _, row in df.iterrows():
        try:
            if "is_valid" in row and str(row["is_valid"]) == "0":
                continue
            c1, r1 = row["res1_chain"], int(row["res1_idx"])
            a1 = str(row["atom1_name"]).strip()
            c2, r2 = row["res2_chain"], int(row["res2_idx"])
            a2 = str(row["atom2_name"]).strip()
            p1 = find_residue_index(pose, str(c1).strip(), r1)
            p2 = find_residue_index(pose, str(c2).strip(), r2)
            if p1 == 0 or p2 == 0:
                continue
            res1 = pose.residue(p1).name3()
            res2 = pose.residue(p2).name3()
            yield (p1, a1, p2, a2, res1, res2)
        except Exception:
            continue


def _best_link_rule(rules, res1, res2, atom1, atom2):
    """
    Find the best-matching rule in link.csv, supporting ALL wildcards and swapped order.
    Returns (rule_dict, flipped_bool).

    Note: Rosetta's SIDECHAIN_CONJUGATION variant renames atoms when one is removed:
    - OE1 -> OE (when OE2 is removed in GLU amidation)
    - OD1 -> OD (when OD2 is removed in ASP amidation)
    This function handles these aliases automatically.
    """
    res1 = (res1 or "").strip().upper()
    res2 = (res2 or "").strip().upper()
    atom1 = (atom1 or "").strip().upper()
    atom2 = (atom2 or "").strip().upper()

    # Atom name aliases: Rosetta renames atoms after amidation (OE1->OE, OD1->OD)
    # Map the simplified names back to standard names for rule matching
    atom_aliases = {
        "OE": ["OE1"],  # GLU amidation: OE1 becomes OE
        "OD": ["OD1"],  # ASP amidation: OD1 becomes OD
    }

    # Generate all possible atom name combinations (original + aliases)
    atom1_variants = [atom1]
    if atom1 in atom_aliases:
        atom1_variants.extend(atom_aliases[atom1])

    atom2_variants = [atom2]
    if atom2 in atom_aliases:
        atom2_variants.extend(atom_aliases[atom2])

    # Try exact match with all atom name variants
    for a1_var in atom1_variants:
        for a2_var in atom2_variants:
            key = (res1, res2, a1_var, a2_var)
            if key in rules:
                return rules[key], False
    # wildcard variants with atom name aliases
    for a1_var in atom1_variants:
        for a2_var in atom2_variants:
            candidates = [
                (("ALL", res2, a1_var, a2_var), False),
                ((res1, "ALL", a1_var, a2_var), False),
                (("ALL", "ALL", a1_var, a2_var), False),
            ]
            for k, flipped in candidates:
                if k in rules:
                    return rules[k], flipped

    # swapped with atom name aliases
    for a1_var in atom1_variants:
        for a2_var in atom2_variants:
            key2 = (res2, res1, a2_var, a1_var)
            if key2 in rules:
                return rules[key2], True
            candidates2 = [
                (("ALL", res1, a2_var, a1_var), True),
                ((res2, "ALL", a2_var, a1_var), True),
                (("ALL", "ALL", a2_var, a1_var), True),
            ]
            for k, flipped in candidates2:
                if k in rules:
                    return rules[k], flipped

    return None, False


def _iter_crosslinks_in_pose(pose):
    """
    Detect covalent links in a pose by scanning residue pairs that are bonded but not polymer neighbors.
    Yields tuples: (p1, atom1, p2, atom2, res1_name3, res2_name3)
    """
    conf = pose.conformation()
    n = pose.total_residue()
    for i in range(1, n + 1):
        ri = pose.residue(i)
        for j in range(i + 1, n + 1):
            if j == i + 1:
                continue
            rj = pose.residue(j)
            if not ri.is_bonded(rj):
                continue
            try:
                conns = list(ri.connections_to_residue(rj))
            except Exception:
                conns = []
            for cid in conns:
                try:
                    cid = int(cid)
                    a1 = ri.atom_name(ri.residue_connect_atom_index(cid)).strip()
                    partner_atom = ri.inter_residue_connection_partner(cid, conf)  # AtomID
                    pj = int(partner_atom.rsd())
                    aj = pose.residue(pj).atom_name(int(partner_atom.atomno())).strip()
                    yield (i, a1, pj, aj, ri.name3(), pose.residue(pj).name3())
                except Exception:
                    continue


def _calculate_dihedral_from_pose(pose, atom_id1, atom_id2, atom_id3, atom_id4):
    """Calculate dihedral angle from pose using Rosetta AtomIDs. Returns angle in degrees."""
    from pyrosetta import rosetta
    import numpy as np

    p1 = np.array(pose.xyz(atom_id1))
    p2 = np.array(pose.xyz(atom_id2))
    p3 = np.array(pose.xyz(atom_id3))
    p4 = np.array(pose.xyz(atom_id4))

    # Calculate dihedral angle using vector cross product method
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3

    # Normalize b2
    b2_norm = np.linalg.norm(b2)
    if b2_norm < 1e-6:
        return None
    b2_unit = b2 / b2_norm

    # Project b1 and b3 onto plane perpendicular to b2
    v = b1 - np.dot(b1, b2_unit) * b2_unit
    w = b3 - np.dot(b3, b2_unit) * b2_unit

    # Normalize v and w
    v_norm = np.linalg.norm(v)
    w_norm = np.linalg.norm(w)
    if v_norm < 1e-6 or w_norm < 1e-6:
        return None

    v_unit = v / v_norm
    w_unit = w / w_norm

    # Calculate dihedral
    x = np.dot(v_unit, w_unit)
    y = np.dot(np.cross(b2_unit, v_unit), w_unit)
    angle_rad = np.arctan2(y, x)
    return np.degrees(angle_rad)


def _calculate_distance_from_pose(pose, atom_id1, atom_id2):
    """Calculate distance between two atoms from pose using Rosetta AtomIDs. Returns distance in Angstroms."""
    import numpy as np
    p1 = np.array(pose.xyz(atom_id1))
    p2 = np.array(pose.xyz(atom_id2))
    return float(np.linalg.norm(p1 - p2))


def _calculate_angle_from_pose(pose, atom_id1, atom_id2, atom_id3):
    """Calculate angle between three atoms from pose using Rosetta AtomIDs. Returns angle in degrees."""
    import numpy as np
    p1 = np.array(pose.xyz(atom_id1))
    p2 = np.array(pose.xyz(atom_id2))
    p3 = np.array(pose.xyz(atom_id3))

    # Calculate vectors
    v1 = p1 - p2
    v2 = p3 - p2

    # Normalize vectors
    v1_norm = np.linalg.norm(v1)
    v2_norm = np.linalg.norm(v2)
    if v1_norm < 1e-6 or v2_norm < 1e-6:
        return None

    v1_unit = v1 / v1_norm
    v2_unit = v2 / v2_norm

    # Calculate angle
    cos_angle = np.clip(np.dot(v1_unit, v2_unit), -1.0, 1.0)
    angle_rad = np.arccos(cos_angle)
    return np.degrees(angle_rad)


def add_link_constraints_from_rules(
    pose,
    link_specs,
    link_csv_path: str | None = None,
    dist_sigma: float = 0.10,
    angle_sigma_deg: float = 10.0,
    dihedral_sigma_deg: float = 20.0,
):
    """
    Add explicit geometric constraints for crosslinks, driven by BondFlow/config/link.csv rules.
    This helps prevent covalent links from drifting to unreasonable geometries during relax/sampling.

    Currently adds:
    - AtomPairConstraint on the bonded atom pair (distance)
    - AngleConstraint (optional if rule provides anchors)
    - DihedralConstraint (optional if rule provides anchors)
    """
    from pyrosetta import rosetta

    rules = _load_link_rules(link_csv_path)
    if not rules:
        return 0

    sigma_d = float(dist_sigma)
    sigma_a = float(angle_sigma_deg) * np.pi / 180.0
    sigma_t = float(dihedral_sigma_deg) * np.pi / 180.0

    added = 0
    debug_info = []  # Collect debug information

    print(f"  [Constraint Debug] Processing {len(link_specs)} link specifications", flush=True)
    print(f"  [Constraint Debug] Sigma values: dist={sigma_d:.3f} Å, angle={angle_sigma_deg:.1f}°, dihedral={dihedral_sigma_deg:.1f}°", flush=True)

    for (p1, a1, p2, a2, r1n3, r2n3) in link_specs:
        rule, flipped = _best_link_rule(rules, r1n3, r2n3, a1, a2)
        if rule is None:
            print(f"  [Constraint Debug] No rule found for {r1n3}({p1}).{a1} - {r2n3}({p2}).{a2}", flush=True)
            continue

        # flip if the rule matched swapped order
        if flipped:
            p1, a1, p2, a2, r1n3, r2n3 = p2, a2, p1, a1, r2n3, r1n3

        r1 = pose.residue(int(p1))
        r2 = pose.residue(int(p2))
        a1u = a1.strip().upper()
        a2u = a2.strip().upper()
        if not r1.has(a1u) or not r2.has(a2u):
            print(f"  [Constraint Debug] Missing atoms: {r1n3}({p1}).{a1u} or {r2n3}({p2}).{a2u} not found", flush=True)
            continue

        id1 = AtomID(r1.atom_index(a1u), int(p1))
        id2 = AtomID(r2.atom_index(a2u), int(p2))

        # Debug: Print bond information
        bond_info = f"{r1n3}({p1}).{a1u} - {r2n3}({p2}).{a2u}"
        print(f"  [Constraint Debug] Processing bond: {bond_info}", flush=True)

        # distance constraint
        d0 = float(rule["avg_distance"])
        func_d = rosetta.core.scoring.func.HarmonicFunc(d0, sigma_d)
        pose.add_constraint(rosetta.core.scoring.constraints.AtomPairConstraint(id1, id2, func_d))
        added += 1
        print(f"    [Constraint Debug] Added distance constraint: {a1u}-{a2u} = {d0:.3f} Å (sigma={sigma_d:.3f})", flush=True)

        # Helper function to find atom by name with alias support (for amidation renaming)
        def find_atom_with_alias(residue, atom_name):
            """Find atom in residue, handling Rosetta amidation renaming (OE1->OE, OD1->OD)."""
            atom_name = atom_name.strip().upper()
            if residue.has(atom_name):
                return residue.atom_index(atom_name)
            # Try aliases: if rule specifies OE1/OD1 but residue has OE/OD (after amidation)
            atom_aliases = {
                "OE1": "OE",  # GLU amidation: OE1 becomes OE
                "OD1": "OD",  # ASP amidation: OD1 becomes OD
            }
            if atom_name in atom_aliases:
                alias_name = atom_aliases[atom_name]
                if residue.has(alias_name):
                    return residue.atom_index(alias_name)
            return None

        # optional angle constraints
        ai_anchor = (rule.get("angle_i_anchor") or "").strip().upper()
        aj_anchor = (rule.get("angle_j_anchor") or "").strip().upper()
        if ai_anchor:
            ai_idx = find_atom_with_alias(r1, ai_anchor)
            if ai_idx is not None:
                id0 = AtomID(ai_idx, int(p1))
                ang0 = float(rule.get("angle_i_ref_deg") or 120.0) * np.pi / 180.0
                func_a = rosetta.core.scoring.func.HarmonicFunc(ang0, sigma_a)
                pose.add_constraint(rosetta.core.scoring.constraints.AngleConstraint(id0, id1, id2, func_a))
                added += 1
                print(f"    [Constraint Debug] Added angle constraint 1: {ai_anchor}-{a1u}-{a2u} = {ang0*180/np.pi:.1f}° (sigma={angle_sigma_deg:.1f}°)", flush=True)
            else:
                print(f"    [Constraint Debug] Angle anchor 1 not found: {r1n3}({p1}).{ai_anchor}", flush=True)
        if aj_anchor:
            aj_idx = find_atom_with_alias(r2, aj_anchor)
            if aj_idx is not None:
                id3 = AtomID(aj_idx, int(p2))
                ang1 = float(rule.get("angle_j_ref_deg") or 120.0) * np.pi / 180.0
                func_a2 = rosetta.core.scoring.func.HarmonicFunc(ang1, sigma_a)
                pose.add_constraint(rosetta.core.scoring.constraints.AngleConstraint(id1, id2, id3, func_a2))
                added += 1
                print(f"    [Constraint Debug] Added angle constraint 2: {a1u}-{a2u}-{aj_anchor} = {ang1*180/np.pi:.1f}° (sigma={angle_sigma_deg:.1f}°)", flush=True)
            else:
                print(f"    [Constraint Debug] Angle anchor 2 not found: {r2n3}({p2}).{aj_anchor}", flush=True)

        # Additional angle constraints for amide and lactone bonds
        # For amide bonds: constrain carbonyl_oxygen-carbonyl_carbon-NZ = 120°
        # For lactone bonds: constrain hydroxyl_oxygen-carbonyl_carbon-carbonyl_oxygen = 120°
        try:
            # Detect amide bond: N/NZ connected to carbonyl carbon (CG/CD of ASP/GLU/ASN/GLN)
            is_amide = False
            carbonyl_carbon = None
            carbonyl_oxygen = None
            n_atom = None

            # Check if this is an amide bond (N/NZ - CG/CD)
            if (a1u in ("N", "NZ") and a2u in ("CG", "CD")) or (a2u in ("N", "NZ") and a1u in ("CG", "CD")):
                is_amide = True
                if a1u in ("N", "NZ"):
                    n_atom = a1u
                    carbonyl_carbon = a2u
                    carbonyl_res = r1
                    n_res = r1
                else:
                    n_atom = a2u
                    carbonyl_carbon = a1u
                    carbonyl_res = r2
                    n_res = r2

                # Find carbonyl oxygen on the carbonyl carbon residue
                # For ASP: OD1 (or OD after amidation)
                # For GLU: OE1 (or OE after amidation)
                # For ASN: OD1
                # For GLN: OE1
                if carbonyl_res.name3() == "ASP":
                    if carbonyl_res.has("OD"):
                        carbonyl_oxygen = "OD"
                    elif carbonyl_res.has("OD1"):
                        carbonyl_oxygen = "OD1"
                elif carbonyl_res.name3() == "GLU":
                    if carbonyl_res.has("OE"):
                        carbonyl_oxygen = "OE"
                    elif carbonyl_res.has("OE1"):
                        carbonyl_oxygen = "OE1"
                elif carbonyl_res.name3() == "ASN":
                    if carbonyl_res.has("OD1"):
                        carbonyl_oxygen = "OD1"
                elif carbonyl_res.name3() == "GLN":
                    if carbonyl_res.has("OE1"):
                        carbonyl_oxygen = "OE1"

                if carbonyl_oxygen and carbonyl_res.has(carbonyl_oxygen):
                    # Add constraint: carbonyl_oxygen - carbonyl_carbon - NZ = 120°
                    o_idx = carbonyl_res.atom_index(carbonyl_oxygen)
                    c_idx = carbonyl_res.atom_index(carbonyl_carbon)
                    if a1u == n_atom:
                        n_idx = r1.atom_index(n_atom)
                        id_o = AtomID(o_idx, int(p1) if carbonyl_res == r1 else int(p2))
                        id_c = AtomID(c_idx, int(p1) if carbonyl_res == r1 else int(p2))
                        id_n = AtomID(n_idx, int(p1))
                    else:
                        n_idx = r2.atom_index(n_atom)
                        id_o = AtomID(o_idx, int(p1) if carbonyl_res == r1 else int(p2))
                        id_c = AtomID(c_idx, int(p1) if carbonyl_res == r1 else int(p2))
                        id_n = AtomID(n_idx, int(p2))

                    ang_carbonyl = 120.0 * np.pi / 180.0
                    func_a_carbonyl = rosetta.core.scoring.func.HarmonicFunc(ang_carbonyl, sigma_a)
                    pose.add_constraint(rosetta.core.scoring.constraints.AngleConstraint(id_o, id_c, id_n, func_a_carbonyl))
                    added += 1
                    print(f"    [Constraint Debug] Added amide carbonyl angle constraint: {carbonyl_oxygen}-{carbonyl_carbon}-{n_atom} = 120.0° (sigma={angle_sigma_deg:.1f}°)", flush=True)

            # Detect lactone bond: O (OG/OG1/OH) connected to carbonyl carbon (CG/CD of ASP/GLU)
            is_lactone = False
            if not is_amide:
                if ((a1u in ("OG", "OG1", "OH") and a2u in ("CG", "CD")) or
                    (a2u in ("OG", "OG1", "OH") and a1u in ("CG", "CD"))):
                    is_lactone = True
                    if a1u in ("OG", "OG1", "OH"):
                        hydroxyl_oxygen = a1u
                        carbonyl_carbon = a2u
                        hydroxyl_res = r1
                        carbonyl_res = r2
                    else:
                        hydroxyl_oxygen = a2u
                        carbonyl_carbon = a1u
                        hydroxyl_res = r2
                        carbonyl_res = r1

                    # Find carbonyl oxygen on the carbonyl carbon residue
                    if carbonyl_res.name3() == "ASP":
                        if carbonyl_res.has("OD"):
                            carbonyl_oxygen = "OD"
                        elif carbonyl_res.has("OD1"):
                            carbonyl_oxygen = "OD1"
                    elif carbonyl_res.name3() == "GLU":
                        if carbonyl_res.has("OE"):
                            carbonyl_oxygen = "OE"
                        elif carbonyl_res.has("OE1"):
                            carbonyl_oxygen = "OE1"

                    if carbonyl_oxygen and carbonyl_res.has(carbonyl_oxygen):
                        # Add constraint: hydroxyl_oxygen - carbonyl_carbon - carbonyl_oxygen = 120°
                        oh_idx = hydroxyl_res.atom_index(hydroxyl_oxygen)
                        c_idx = carbonyl_res.atom_index(carbonyl_carbon)
                        o_idx = carbonyl_res.atom_index(carbonyl_oxygen)

                        if hydroxyl_res == r1:
                            id_oh = AtomID(oh_idx, int(p1))
                            id_c = AtomID(c_idx, int(p2))
                            id_o = AtomID(o_idx, int(p2))
                        else:
                            id_oh = AtomID(oh_idx, int(p2))
                            id_c = AtomID(c_idx, int(p1))
                            id_o = AtomID(o_idx, int(p1))

                        ang_lactone = 120.0 * np.pi / 180.0
                        func_a_lactone = rosetta.core.scoring.func.HarmonicFunc(ang_lactone, sigma_a)
                        pose.add_constraint(rosetta.core.scoring.constraints.AngleConstraint(id_oh, id_c, id_o, func_a_lactone))
                        added += 1
                        print(f"    [Constraint Debug] Added lactone carbonyl angle constraint: {hydroxyl_oxygen}-{carbonyl_carbon}-{carbonyl_oxygen} = 120.0° (sigma={angle_sigma_deg:.1f}°)", flush=True)
        except Exception as e:
            # If additional constraint addition fails, continue without it
            print(f"    [Constraint Debug] Could not add additional carbonyl angle constraint: {e}", flush=True)

        # optional dihedral constraint 1
        di_ai = (rule.get("dihedral_1_anchor_i") or "").strip().upper()
        di_aj = (rule.get("dihedral_1_anchor_j") or "").strip().upper()
        if di_ai and di_aj:
            di_ai_idx = find_atom_with_alias(r1, di_ai)
            di_aj_idx = find_atom_with_alias(r2, di_aj)
            if di_ai_idx is not None and di_aj_idx is not None:
                # Get actual atom names (may differ from rule if alias was used)
                actual_di_ai = r1.atom_name(di_ai_idx).strip()
                actual_di_aj = r2.atom_name(di_aj_idx).strip()
                id0 = AtomID(di_ai_idx, int(p1))
                id3 = AtomID(di_aj_idx, int(p2))
                tor0_deg = float(rule.get("dihedral_1_ref_deg") or 180.0)
                tor0 = tor0_deg * np.pi / 180.0
                is_planar_1 = rule.get("dihedral_1_planar", False)
                if is_planar_1:
                    # For planar dihedrals: create constraints for both ref_deg and ref_deg+180° (π-periodic)
                    # This allows the optimizer to choose the closer planar configuration
                    # Use the reference value from link.csv (tor0_deg) and its π-shifted value
                    # 1. 创建参考角度约束（使用 link.csv 中指定的 dihedral_1_ref_deg）
                    func_t1 = rosetta.core.scoring.func.CircularHarmonicFunc(tor0, sigma_t)
                    cst1 = DihedralConstraint(id0, id1, id2, id3, func_t1)

                    # 2. 创建参考角度+180°约束（π-periodic for planar dihedrals）
                    tor0_plus_pi = (tor0 + np.pi) % (2 * np.pi)
                    func_t2 = rosetta.core.scoring.func.CircularHarmonicFunc(tor0_plus_pi, sigma_t)
                    cst2 = DihedralConstraint(id0, id1, id2, id3, func_t2)

                    # 3. 使用 AmbiguousConstraint 包裹它们
                    # 注意：PyRosetta 中 AmbiguousConstraint 构造函数通常接受一个 Constraint 的 vector 或 list
                    ambig_cst = AmbiguousConstraint()
                    ambig_cst.add_individual_constraint(cst1)
                    ambig_cst.add_individual_constraint(cst2)

                    pose.add_constraint(ambig_cst)
                    added += 1 # 这里只算添加了一个组合约束

                    tor0_plus_pi_deg = (tor0_deg + 180.0) % 360.0
                    print(f"    [Constraint Debug] Added Ambiguous planar constraint: {actual_di_ai}-{a1u}-{a2u}-{actual_di_aj} ({tor0_deg:.1f}° or {tor0_plus_pi_deg:.1f}°)", flush=True)
                else:
                    # For non-planar dihedrals (2π-periodic): normal circular constraint
                    # Get actual atom names (may differ from rule if alias was used)
                    actual_di_ai = r1.atom_name(di_ai_idx).strip()
                    actual_di_aj = r2.atom_name(di_aj_idx).strip()
                    func_t = rosetta.core.scoring.func.CircularHarmonicFunc(tor0, sigma_t)
                    pose.add_constraint(rosetta.core.scoring.constraints.DihedralConstraint(id0, id1, id2, id3, func_t))
                    added += 1
                    # Show actual atom names used (may differ from rule if alias was used, e.g., OE1->OE)
                    alias_note = f" (rule: {di_ai})" if actual_di_ai != di_ai else ""
                    print(f"    [Constraint Debug] Added dihedral constraint 1 (non-planar): {actual_di_ai}{alias_note}-{a1u}-{a2u}-{actual_di_aj} = {tor0_deg:.1f}° (sigma={dihedral_sigma_deg:.1f}°)", flush=True)
            else:
                missing_atoms = []
                if di_ai_idx is None:
                    missing_atoms.append(f"{r1n3}({p1}).{di_ai}")
                if di_aj_idx is None:
                    missing_atoms.append(f"{r2n3}({p2}).{di_aj}")
                print(f"    [Constraint Debug] Dihedral 1 anchors not found: {', '.join(missing_atoms)}", flush=True)
        else:
            if not di_ai or not di_aj:
                print(f"    [Constraint Debug] Dihedral 1 not defined in rule (missing anchors)", flush=True)

        # optional dihedral constraint 2 (e.g., CB-CG-NZ-CE for Asp-Lys amide bond)
        di_2_ai = (rule.get("dihedral_2_anchor_i") or "").strip().upper()
        di_2_aj = (rule.get("dihedral_2_anchor_j") or "").strip().upper()
        if di_2_ai and di_2_aj:
            di_2_ai_idx = find_atom_with_alias(r1, di_2_ai)
            di_2_aj_idx = find_atom_with_alias(r2, di_2_aj)
            if di_2_ai_idx is not None and di_2_aj_idx is not None:
                # Get actual atom names (may differ from rule if alias was used)
                actual_di_2_ai = r1.atom_name(di_2_ai_idx).strip()
                actual_di_2_aj = r2.atom_name(di_2_aj_idx).strip()
                id0_2 = AtomID(di_2_ai_idx, int(p1))
                id3_2 = AtomID(di_2_aj_idx, int(p2))
                tor0_2_deg = float(rule.get("dihedral_2_ref_deg") or 0.0)
                tor0_2 = tor0_2_deg * np.pi / 180.0
                is_planar_2 = rule.get("dihedral_2_planar", False)
                if is_planar_2:
                    # For planar dihedrals: create constraints for both ref_deg and ref_deg+180° (π-periodic)
                    # BUG FIX: Use dihedral_2 variables (tor0_2, id0_2, id3_2) instead of dihedral_1 variables
                    # Use the reference value from link.csv (tor0_2_deg) and its π-shifted value
                    # 1. 创建参考角度约束（使用 link.csv 中指定的 dihedral_2_ref_deg）
                    func_t1 = rosetta.core.scoring.func.CircularHarmonicFunc(tor0_2, sigma_t)
                    cst1 = DihedralConstraint(id0_2, id1, id2, id3_2, func_t1)

                    # 2. 创建参考角度+180°约束（π-periodic for planar dihedrals）
                    tor0_2_plus_pi = (tor0_2 + np.pi) % (2 * np.pi)
                    func_t2 = rosetta.core.scoring.func.CircularHarmonicFunc(tor0_2_plus_pi, sigma_t)
                    cst2 = DihedralConstraint(id0_2, id1, id2, id3_2, func_t2)

                    # 3. 使用 AmbiguousConstraint 包裹
                    ambig_cst = AmbiguousConstraint()
                    ambig_cst.add_individual_constraint(cst1)
                    ambig_cst.add_individual_constraint(cst2)

                    pose.add_constraint(ambig_cst)
                    added += 1
                    # Show actual atom names used
                    alias_note_2 = f" (rule: {di_2_ai})" if actual_di_2_ai != di_2_ai else ""
                    tor0_2_plus_pi_deg = (tor0_2_deg + 180.0) % 360.0
                    print(f"    [Constraint Debug] Added Ambiguous planar constraint 2: {actual_di_2_ai}{alias_note_2}-{a1u}-{a2u}-{actual_di_2_aj} ({tor0_2_deg:.1f}° or {tor0_2_plus_pi_deg:.1f}°)", flush=True)
                else:
                    # For non-planar dihedrals (2π-periodic): normal circular constraint
                    func_t2 = rosetta.core.scoring.func.CircularHarmonicFunc(tor0_2, sigma_t)
                    pose.add_constraint(rosetta.core.scoring.constraints.DihedralConstraint(id0_2, id1, id2, id3_2, func_t2))
                    added += 1
                    # Show actual atom names used (may differ from rule if alias was used, e.g., OE1->OE)
                    alias_note_2 = f" (rule: {di_2_ai})" if actual_di_2_ai != di_2_ai else ""
                    print(f"    [Constraint Debug] Added dihedral constraint 2 (non-planar): {actual_di_2_ai}{alias_note_2}-{a1u}-{a2u}-{actual_di_2_aj} = {tor0_2_deg:.1f}° (sigma={dihedral_sigma_deg:.1f}°)", flush=True)
            else:
                missing_atoms = []
                if di_2_ai_idx is None:
                    missing_atoms.append(f"{r1n3}({p1}).{di_2_ai}")
                if di_2_aj_idx is None:
                    missing_atoms.append(f"{r2n3}({p2}).{di_2_aj}")
                print(f"    [Constraint Debug] Dihedral 2 anchors not found: {', '.join(missing_atoms)}", flush=True)
        else:
            if not di_2_ai or not di_2_aj:
                print(f"    [Constraint Debug] Dihedral 2 not defined in rule (missing anchors)", flush=True)

    print(f"  [Constraint Debug] Total constraints added: {added}", flush=True)
    return added


def _measure_link_geometry(pose, link_specs, link_csv_path: str | None = None):
    """
    Measure crosslink bond distances (and compare to link.csv avg_distance if available).
    Returns summary dict for quick sanity checks.
    """
    rules = _load_link_rules(link_csv_path)
    dists = []
    devs = []
    matched = 0
    for (p1, a1, p2, a2, r1n3, r2n3) in link_specs:
        try:
            r1 = pose.residue(int(p1))
            r2 = pose.residue(int(p2))
            a1u = a1.strip().upper()
            a2u = a2.strip().upper()
            if not r1.has(a1u) or not r2.has(a2u):
                continue
            xyz1 = r1.xyz(a1u)
            xyz2 = r2.xyz(a2u)
            dist = float((xyz1 - xyz2).norm())
            dists.append(dist)

            rule, flipped = _best_link_rule(rules, r1n3, r2n3, a1, a2) if rules else (None, False)
            if rule is not None:
                matched += 1
                d0 = float(rule["avg_distance"])
                devs.append(abs(dist - d0))
        except Exception:
            continue

    def _stats(arr):
        if not arr:
            return {"min": float("nan"), "mean": float("nan"), "max": float("nan"), "std": float("nan")}
        a = np.asarray(arr, dtype=float)
        return {"min": float(np.min(a)), "mean": float(np.mean(a)), "max": float(np.max(a)), "std": float(np.std(a))}

    out = {}
    out["Crosslink_n"] = int(len(dists))
    out["Crosslink_rule_matched_n"] = int(matched)
    s1 = _stats(dists)
    out["Crosslink_dist_min"] = s1["min"]
    out["Crosslink_dist_mean"] = s1["mean"]
    out["Crosslink_dist_max"] = s1["max"]
    out["Crosslink_dist_std"] = s1["std"]
    s2 = _stats(devs)
    out["Crosslink_dev_mean"] = s2["mean"]
    out["Crosslink_dev_max"] = s2["max"]
    return out


def _inject_link_records_into_pdb(in_pdb_path: str, out_pdb_path: str):
    """
    Copy LINK records from the original PDB into the relaxed PDB (so viewers know covalent links).
    Safe no-op if input has no LINK lines.
    """
    try:
        if not (in_pdb_path and os.path.exists(in_pdb_path) and out_pdb_path and os.path.exists(out_pdb_path)):
            return False
        link_lines = []
        with open(in_pdb_path, "r") as f:
            for line in f:
                if line.startswith("LINK"):
                    link_lines.append(line.rstrip("\n"))
        if not link_lines:
            return False
        with open(out_pdb_path, "r") as f:
            out_lines = [ln.rstrip("\n") for ln in f]

        # insert after any header-like records; if none, insert at top
        insert_idx = 0
        for idx, ln in enumerate(out_lines[:50]):
            if ln.startswith(("HEADER", "TITLE", "REMARK", "EXPDTA", "CRYST1", "MODEL")):
                insert_idx = idx + 1
        new_lines = out_lines[:insert_idx] + link_lines + out_lines[insert_idx:]
        with open(out_pdb_path, "w") as f:
            f.write("\n".join(new_lines) + "\n")
        return True
    except Exception:
        return False


def _format_pdb_link_line(atom1: str, res1: str, chain1: str, seq1: int, atom2: str, res2: str, chain2: str, seq2: int, dist: float | None = None) -> str:
    """
    Create a simple PDB LINK record line (for visualization / interoperability).
    This is not used by Rosetta internally, but helps external viewers keep covalent links.
    """
    atom1 = f"{atom1:>4s}"[:4]
    atom2 = f"{atom2:>4s}"[:4]
    res1 = f"{res1:>3s}"[:3]
    res2 = f"{res2:>3s}"[:3]
    chain1 = (chain1 or " ").strip()[:1] or " "
    chain2 = (chain2 or " ").strip()[:1] or " "
    dist_str = f"{dist:5.2f}" if dist is not None else "     "
    # PDB column-ish formatting (best-effort)
    return f"LINK        {atom1} {res1} {chain1}{seq1:4d}                {atom2} {res2} {chain2}{seq2:4d}                 {dist_str}"


def _iter_head_tail_candidates_from_pose(pose):
    """
    Yield head-tail candidate link specs for each chain in the pose.
    Output: (pC, 'C', pN, 'N', resC_name3, resN_name3, chain_letter, pdb_resC, pdb_resN)
    """
    try:
        pdb_info = pose.pdb_info()
    except Exception:
        pdb_info = None

    # If pdb_info exists, group by chain letter; else treat as one chain.
    if pdb_info:
        chain_to_idx = {}
        for i in range(1, pose.total_residue() + 1):
            ch = pdb_info.chain(i)
            chain_to_idx.setdefault(ch, []).append(i)
        for ch, idxs in chain_to_idx.items():
            if len(idxs) < 2:
                continue
            pN = idxs[0]
            pC = idxs[-1]
            rN = pose.residue(pN).name3()
            rC = pose.residue(pC).name3()
            seqN = pdb_info.number(pN)
            seqC = pdb_info.number(pC)
            yield (pC, "C", pN, "N", rC, rN, ch, seqC, seqN)
    else:
        if pose.total_residue() >= 2:
            pN = 1
            pC = pose.total_residue()
            rN = pose.residue(pN).name3()
            rC = pose.residue(pC).name3()
            yield (pC, "C", pN, "N", rC, rN, " ", pC, pN)


def _ensure_head_tail_cyclized(pose, pC: int, pN: int):
    """
    Attempt to create a head-tail peptide bond between residue pC atom C and residue pN atom N.
    Removes terminal variants that would otherwise block polymeric connectivity.
    """
    from pyrosetta import rosetta

    # Remove terminus variants on endpoints.
    # NOTE: In some Rosetta builds the termini are represented as NtermProteinFull/CtermProteinFull,
    # which must also be removed to restore polymeric connectivity at N/C.
    term_variants = [VariantType.LOWER_TERMINUS_VARIANT, VariantType.UPPER_TERMINUS_VARIANT]
    if hasattr(VariantType, "NtermProteinFull"):
        term_variants.append(VariantType.NtermProteinFull)
    if hasattr(VariantType, "CtermProteinFull"):
        term_variants.append(VariantType.CtermProteinFull)

    for v in term_variants:
        try:
            if pose.residue(pN).has_variant_type(v):
                rosetta.core.pose.remove_variant_type_from_pose_residue(pose, v, pN)
        except Exception:
            pass
        try:
            if pose.residue(pC).has_variant_type(v):
                rosetta.core.pose.remove_variant_type_from_pose_residue(pose, v, pC)
        except Exception:
            pass
    # Create bond.
    try:
        pose.conformation().declare_chemical_bond(int(pC), "C", int(pN), "N")
        # Verify bond was created successfully
        if not pose.residue(int(pC)).is_bonded(pose.residue(int(pN))):
            raise RuntimeError(f"Failed to create head-to-tail bond: residue {pC} C - residue {pN} N (bond declared but not verified)")
    except Exception as e:
        raise RuntimeError(f"Failed to create head-to-tail bond: residue {pC} C - residue {pN} N: {e}")


def _try_head_tail_cyclization(pose, p1: int, a1: str, p2: int, a2: str) -> bool:
    """Create a terminal backbone C-N bond when the endpoints belong to one PDB chain."""
    atom1 = str(a1).strip().upper()
    atom2 = str(a2).strip().upper()
    if {atom1, atom2} != {"C", "N"}:
        return False

    pC = int(p1) if atom1 == "C" else int(p2)
    pN = int(p2) if atom2 == "N" else int(p1)
    if pC == pN:
        return False

    pdb_info = pose.pdb_info()
    if pdb_info:
        chain_c = str(pdb_info.chain(pC)).strip()
        chain_n = str(pdb_info.chain(pN)).strip()
        if chain_c or chain_n:
            if chain_c != chain_n:
                return False
        elif _pose_chain_index_for_residue(pose, pC) != _pose_chain_index_for_residue(pose, pN):
            return False
    elif _pose_chain_index_for_residue(pose, pC) != _pose_chain_index_for_residue(pose, pN):
        return False

    n_residue = pose.residue(pN)
    c_residue = pose.residue(pC)
    n_terminal = n_residue.is_lower_terminus() or n_residue.has_variant_type(
        VariantType.LOWER_TERMINUS_VARIANT
    )
    c_terminal = c_residue.is_upper_terminus() or c_residue.has_variant_type(
        VariantType.UPPER_TERMINUS_VARIANT
    )
    if not (n_terminal and c_terminal):
        # CIF import can replace a terminal variant with a cutpoint variant.
        chain_index = _pose_chain_index_for_residue(pose, pN)
        if (chain_index is None or pN != pose.chain_begin(chain_index)
                or pC != pose.chain_end(chain_index)
                or not (n_residue.is_polymer() and c_residue.is_polymer())):
            return False
        lower = n_residue.connected_residue_at_lower()
        upper = c_residue.connected_residue_at_upper()
        if (lower, upper) == (pC, pN):
            return True
        if lower not in (0, pC) or upper not in (0, pN):
            return False

    _ensure_head_tail_cyclized(pose, pC=pC, pN=pN)
    return True


def _find_first_crosslink_in_pose(pose):
    """
    Identify a non-adjacent covalent link in a pose.
    Returns (i, ai, j, aj, res1_name3, res2_name3) or None.
    """
    conf = pose.conformation()
    n = pose.total_residue()
    candidates = []
    for i in range(1, n + 1):
        ri = pose.residue(i)
        for j in range(i + 1, n + 1):
            # skip polymer neighbors (i,i+1)
            if j == i + 1:
                continue
            rj = pose.residue(j)
            if not ri.is_bonded(rj):
                continue
            # Get which connection(s) on residue i connect to residue j:
            try:
                conns = list(ri.connections_to_residue(rj))
            except Exception:
                conns = []
            if not conns:
                continue
            cid = int(conns[0])
            try:
                ai = ri.atom_name(ri.residue_connect_atom_index(cid)).strip()
            except Exception:
                ai = ""
            try:
                partner_atom = ri.inter_residue_connection_partner(cid, conf)  # AtomID
                aj = pose.residue(int(partner_atom.rsd())).atom_name(int(partner_atom.atomno())).strip()
            except Exception:
                aj = ""
            if ai and aj:
                candidates.append((abs(i - j), i, ai, j, aj, ri.name3(), rj.name3()))

    if not candidates:
        return None
    # Heuristic: ring-closing bond tends to have largest sequence separation.
    candidates.sort(reverse=True, key=lambda x: x[0])
    _, i, ai, j, aj, n3i, n3j = candidates[0]
    return (i, ai, j, aj, n3i, n3j)
    return None


def _genkic_loop_and_tails(nres: int, i: int, j: int):
    """
    For GenKIC, the loop segment must have anchors (connections) to residues outside the loop.
    We treat the *endpoints* (i and j) as anchors, and the residues between them as the loop.
    This avoids GenKIC failures when the loop begins/ends at termini or when tails are misclassified as anchors.
    """
    lo, hi = (i, j) if i < j else (j, i)
    # Loop residues are strictly between anchors:
    loop_res = list(range(lo + 1, hi))
    tails = []  # keep empty for now; anchors are simply residues not in the loop.

    # Need enough residues for 3 pivots and meaningful closure; otherwise GenKIC is not suitable here.
    if len(loop_res) < 4:
        return [], []
    return loop_res, tails


def _pnear_genkic_sample_unbound(
    lig_pose,
    scorefxn,
    n_decoys: int,
    kT: float,
    rmsd_lambda: float,
    link_csv_path: str | None = None,
    closure_randomize: bool = True,
    debug_constraints: bool = False,
    debug_first_n: int = 3,
    debug_link_specs: list | None = None,
    debug_link_csv_path: str | None = None,
):
    """
    Experimental GenKIC sampler for cyclic/crosslinked ligands.
    Uses BondFlow/config/link.csv to parameterize the closure geometry for the first detected crosslink.
    """
    from pyrosetta import rosetta

    ref = lig_pose.clone()
    link = _find_first_crosslink_in_pose(lig_pose)
    if link is None:
        raise RuntimeError("GenKIC sampler requires a cyclic/crosslinked ligand (no non-adjacent covalent bond detected).")

    i, ai, j, aj, r1n3, r2n3 = link
    rules = _load_link_rules(link_csv_path)
    # Normalize residue names to match link.csv (ASP->ASP, Ser->SER etc): use 3-letter uppercase
    key = (r1n3.strip().upper(), r2n3.strip().upper(), ai.strip().upper(), aj.strip().upper())
    if key not in rules:
        # try swapped
        key2 = (r2n3.strip().upper(), r1n3.strip().upper(), aj.strip().upper(), ai.strip().upper())
        if key2 in rules:
            # swap everything
            i, ai, j, aj, r1n3, r2n3 = j, aj, i, ai, r2n3, r1n3
            key = key2
        else:
            raise RuntimeError(f"GenKIC sampler: no geometry rule in link.csv for {r1n3}:{ai} - {r2n3}:{aj}")

    rule = rules[key]
    # pick a loop segment and tail residues for GenKIC (handles links involving termini)
    loop_res, tail_res = _genkic_loop_and_tails(lig_pose.total_residue(), i, j)
    if not loop_res:
        raise RuntimeError("GenKIC sampler: loop segment too small after selecting anchors; use quick sampler for this case.")

    # Choose 3 pivot residues
    piv1 = loop_res[0]
    piv3 = loop_res[-1]
    piv2 = loop_res[len(loop_res) // 2]
    # Use CA atoms if present, else fall back to BB atoms
    def _pivot_atom(pose, rsd):
        r = pose.residue(rsd)
        for name in ("CA", "C", "N"):
            if r.has(name):
                return name
        return "CA"

    gkc = rosetta.protocols.generalized_kinematic_closure.GeneralizedKIC()
    gkc.clear_loop_residues()
    for r in loop_res:
        gkc.add_loop_residue(int(r))
    for t in tail_res:
        gkc.add_tail_residue(int(t))
    gkc.set_pivot_atoms(int(piv1), _pivot_atom(lig_pose, piv1), int(piv2), _pivot_atom(lig_pose, piv2), int(piv3), _pivot_atom(lig_pose, piv3))
    gkc.set_selector_scorefunction(scorefxn)
    gkc.set_closure_attempts(200)
    gkc.set_ntries_before_giving_up(200)
    gkc.set_dont_fail_if_no_solution_found(True)
    gkc.set_build_ideal_geometry(False)

    # Add a generic perturber and set its effect via enum (PyRosetta build-dependent).
    # We'll use rama-prepro aware randomization for backbone sampling.
    gkc.add_perturber("set_dihedral")  # create one perturber slot
    for r in loop_res:
        gkc.add_residue_to_perturber_residue_list(int(r))
    gkc.set_perturber_iterations(1)
    eff_enum = rosetta.protocols.generalized_kinematic_closure.perturber.perturber_effect
    gkc.set_perturber_effect(1, eff_enum.randomize_backbone_by_rama_prepro)

    # Define closure using link.csv anchors/angles (best-effort).
    # For bond angles/torsion, use anchors on the same residues as provided by link.csv.
    bondlen = float(rule["avg_distance"])
    ang1 = float(rule["angle_i_ref_deg"] or 120.0)
    ang2 = float(rule["angle_j_ref_deg"] or 120.0)
    tor = float(rule["dihedral_1_ref_deg"] or 180.0)
    at1_before = rule["angle_i_anchor"] or (rule["dihedral_1_anchor_i"] or "CA")
    at2_after = rule["angle_j_anchor"] or (rule["dihedral_1_anchor_j"] or "CA")

    # Ensure anchors exist; fall back to CA/C/N.
    def _ensure_atom(pose, rsd, name):
        r = pose.residue(rsd)
        if name and r.has(name):
            return name
        for cand in ("CA", "CB", "C", "N", "O"):
            if r.has(cand):
                return cand
        return name

    at1_before = _ensure_atom(lig_pose, i, at1_before)
    at2_after = _ensure_atom(lig_pose, j, at2_after)

    gkc.close_bond(
        int(i), ai.strip(),
        int(j), aj.strip(),
        int(i), at1_before,
        int(j), at2_after,
        float(bondlen),
        float(ang1),
        float(ang2),
        float(tor),
        bool(closure_randomize),
        True,
    )

    energies, rmsds = [], []
    for k in range(int(n_decoys)):
        decoy = lig_pose.clone()
        gkc.apply(decoy)
        # local minimization to remove any residual strain:
        mm = rosetta.core.kinematics.MoveMap()
        mm.set_bb(True)
        mm.set_chi(True)
        min_mover = rosetta.protocols.minimization_packing.MinMover()
        min_mover.movemap(mm)
        min_mover.score_function(scorefxn)
        min_mover.min_type("lbfgs_armijo_nonmonotone")
        min_mover.apply(decoy)

        if debug_constraints and (k < int(debug_first_n) or k == int(n_decoys) - 1):
            snap = _constraint_debug_snapshot(decoy, scorefxn)
            geom = {}
            try:
                if debug_link_specs:
                    geom = _measure_link_geometry(decoy, debug_link_specs, link_csv_path=debug_link_csv_path)
            except Exception:
                geom = {}
            print(f"  [PNear DEBUG] genkic decoy#{k} snapshot={snap} geom={geom}", flush=True)

        rmsd = rosetta.core.scoring.CA_rmsd(ref, decoy)
        e = float(scorefxn(decoy))
        energies.append(e)
        rmsds.append(float(rmsd))

    pnear = _compute_pnear_from_ensemble(energies, rmsds, kT=kT, rmsd_lambda=rmsd_lambda)
    E = np.asarray(energies, dtype=float)
    R = np.asarray(rmsds, dtype=float)
    return {
        "PNear": float(pnear),
        "PNear_Emin": float(np.min(E)),
        "PNear_Emean": float(np.mean(E)),
        "PNear_Estd": float(np.std(E)),
        "PNear_Rmin": float(np.min(R)),
        "PNear_Rmean": float(np.mean(R)),
        "PNear_Rstd": float(np.std(R)),
        "PNear_Rmax": float(np.max(R)),
    }


def _pnear_crankshaft_sample_unbound(
    lig_pose,
    scorefxn,
    n_decoys: int,
    kT: float,
    rmsd_lambda: float,
    n_moves_per_decoy: int = 5,
    debug_constraints: bool = False,
    debug_first_n: int = 3,
    debug_link_specs: list | None = None,
    debug_link_csv_path: str | None = None,
):
    """
    Cyclic-peptide-friendly sampler that preserves arbitrary covalent crosslinks by never breaking bonds.
    Uses CrankshaftFlipMover + minimization.
    """
    from pyrosetta import rosetta

    ref = lig_pose.clone()
    crank = rosetta.protocols.cyclic_peptide.CrankshaftFlipMover()

    mm = rosetta.core.kinematics.MoveMap()
    mm.set_bb(True)
    mm.set_chi(True)
    mm.set_jump(False)

    min_mover = rosetta.protocols.minimization_packing.MinMover()
    min_mover.movemap(mm)
    min_mover.score_function(scorefxn)
    min_mover.min_type("lbfgs_armijo_nonmonotone")

    energies, rmsds = [], []
    for i in range(int(n_decoys)):
        decoy = lig_pose.clone()
        for __ in range(int(n_moves_per_decoy)):
            crank.apply(decoy)
        min_mover.apply(decoy)

        if debug_constraints and (i < int(debug_first_n) or i == int(n_decoys) - 1):
            snap = _constraint_debug_snapshot(decoy, scorefxn)
            geom = {}
            try:
                if debug_link_specs:
                    geom = _measure_link_geometry(decoy, debug_link_specs, link_csv_path=debug_link_csv_path)
            except Exception:
                geom = {}
            print(f"  [PNear DEBUG] crankshaft decoy#{i} snapshot={snap} geom={geom}", flush=True)

        rmsd = rosetta.core.scoring.CA_rmsd(ref, decoy)
        e = float(scorefxn(decoy))
        energies.append(e)
        rmsds.append(float(rmsd))

    pnear = _compute_pnear_from_ensemble(energies, rmsds, kT=kT, rmsd_lambda=rmsd_lambda)
    E = np.asarray(energies, dtype=float)
    R = np.asarray(rmsds, dtype=float)
    return {
        "PNear": float(pnear),
        "PNear_Emin": float(np.min(E)),
        "PNear_Emean": float(np.mean(E)),
        "PNear_Estd": float(np.std(E)),
        "PNear_Rmin": float(np.min(R)),
        "PNear_Rmean": float(np.mean(R)),
        "PNear_Rstd": float(np.std(R)),
        "PNear_Rmax": float(np.max(R)),
    }


def _constraint_debug_snapshot(pose, scorefxn):
    """
    Compact snapshot for verifying constraints are present and contributing to the score.
    """
    from pyrosetta import rosetta

    # Ensure energies are computed
    try:
        float(scorefxn(pose))
    except Exception:
        pass

    # Constraint count (best-effort across builds)
    n_cst = 0
    try:
        cs = pose.constraint_set()
        allc = cs.get_all_constraints()
        # In PyRosetta, this is typically a vector1<shared_ptr<const Constraint>>
        # which supports __len__ but not .size().
        try:
            n_cst = int(len(allc))
        except Exception:
            # Fallback: manual iteration
            n = 0
            for _ in allc:
                n += 1
            n_cst = int(n)
    except Exception:
        n_cst = 0

    # Weights
    w_ap = float(scorefxn.get_weight(rosetta.core.scoring.atom_pair_constraint))
    w_ang = float(scorefxn.get_weight(rosetta.core.scoring.angle_constraint))
    w_dih = float(scorefxn.get_weight(rosetta.core.scoring.dihedral_constraint))

    # Unweighted energy components from pose energies map
    e_ap = 0.0
    e_ang = 0.0
    e_dih = 0.0
    try:
        emap = pose.energies().total_energies()
        e_ap = float(emap[rosetta.core.scoring.atom_pair_constraint])
        e_ang = float(emap[rosetta.core.scoring.angle_constraint])
        e_dih = float(emap[rosetta.core.scoring.dihedral_constraint])
    except Exception:
        pass

    return {
        "n_constraints": int(n_cst),
        "w_atom_pair": w_ap,
        "w_angle": w_ang,
        "w_dihedral": w_dih,
        "E_atom_pair": e_ap,
        "E_angle": e_ang,
        "E_dihedral": e_dih,
        "E_cst_weighted": float(w_ap * e_ap + w_ang * e_ang + w_dih * e_dih),
    }

def estimate_pnear(
    pose,
    scorefxn,
    ligand_chain_letter: str = "A",
    n_decoys: int = 50,
    kT: float = 1.0,
    rmsd_lambda: float = 1.5,
    method: str = "fastrelax",
    state: str = "unbound",
    sampler: str = "quick",
    seed: int | None = None,
    # ===== Constraints (optional) =====
    link_constraints: bool = False,
    link_csv_path: str | None = None,
    constraint_weight: float = 1.0,
    constraint_dist_sigma: float = 0.15,
    constraint_angle_sigma_deg: float = 15.0,
    constraint_dihedral_sigma_deg: float = 10.0,
    auto_head_tail_constraint: bool = False,
    # ===== Debug =====
    debug_constraints: bool = False,
    debug_first_n: int = 3,
):
    """
    Estimate PNear for cyclic peptide conformational entropy.

    **Reference**: ligand coordinates as present in the input pose (i.e., bound conformation if pose is a complex).

    **Sampling `state`:**
    - 'unbound': sample ligand-only (faster; best matches "unbound -> bound" conformational selection proxy)
    - 'bound'  : sample in complex with receptor frozen (captures induced-fit / bound-basin behavior)

    In both cases we compute RMSD to the reference ligand and score the ligand alone.
    """
    from pyrosetta import rosetta

    method = (method or "").lower().strip()
    if method not in ("fastrelax", "min"):
        method = "fastrelax"

    state = (state or "").lower().strip()
    if state not in ("unbound", "bound"):
        state = "unbound"

    sampler = (sampler or "").lower().strip()
    if sampler not in ("quick", "genkic", "crankshaft", "auto"):
        sampler = "quick"

    n_decoys = int(n_decoys)
    if n_decoys <= 0:
        return {"PNear": float("nan"), "PNear_n": 0}

    # Reference ligand (after any upstream relax / bond application):
    ref_lig = _ligand_pose_from_chainA_or_all(pose, ligand_chain_letter)

    # Choose sampling pose and movemap:
    if state == "unbound":
        # Sample ligand alone: no receptor present.
        base = ref_lig.clone()
        mm = None  # will build a movemap for the ligand-only pose below
    else:
        # Sample in complex but freeze receptor: ligand-only MoveMap on the full pose.
        base = pose.clone()
        mm = _make_ligand_movemap(base, ligand_chain_letter)

# Auto sampler selection:
    if sampler == "auto":
        # 1. 检查是否为头尾骨架环化
        is_ht = _is_head_to_tail_backbone_cyclized(base)
        # 2. 检查是否有任何非邻接的共价键 (二硫键、侧链交联等)
        #    注意：base 此时已经是 ligand_pose，如果有 crosslink，说明是环或二硫键
        n_crosslinks = len(list(_iter_crosslinks_in_pose(base)))

        if is_ht or n_crosslinks > 0:
        #     # 标准头尾环 -> 用 GenKIC (采样效率最高)
        #     sampler = "genkic"
        # elif n_crosslinks > 0:
            # 非头尾环，但有交联 (二硫键、侧链环) -> 用 Crankshaft (最稳健，不破坏复杂连接)
            sampler = "crankshaft"
        else:
            # 既不是头尾环，也没有交联 -> 线性肽 -> 用 Quick (SmallMover)
            sampler = "quick"

        print(f"  [Auto Sampler] Detected topology: HT={is_ht}, Crosslinks={n_crosslinks} -> Using '{sampler}'")
    # If requested, add explicit constraints to the sampling pose itself (important for unbound sampling).
    # NOTE: constraints are added to `base` (ligand-only or complex depending on state).
    debug_link_specs = []
    if link_constraints:
        try:
            link_specs = list(_iter_crosslinks_in_pose(base))
            if auto_head_tail_constraint:
                for (pC, aC, pN, aN, rC, rN, ch, seqC, seqN) in _iter_head_tail_candidates_from_pose(base):
                    link_specs.append((pC, aC, pN, aN, rC, rN))
            debug_link_specs = list(link_specs)
            add_link_constraints_from_rules(
                base,
                link_specs,
                link_csv_path=link_csv_path,
                dist_sigma=constraint_dist_sigma,
                angle_sigma_deg=constraint_angle_sigma_deg,
                dihedral_sigma_deg=constraint_dihedral_sigma_deg,
            )
            from pyrosetta import rosetta
            scorefxn.set_weight(rosetta.core.scoring.atom_pair_constraint, float(constraint_weight))
            scorefxn.set_weight(rosetta.core.scoring.angle_constraint, float(constraint_weight))
            scorefxn.set_weight(rosetta.core.scoring.dihedral_constraint, float(constraint_weight))
        except Exception:
            # Best-effort: if constraints fail, sampling still proceeds.
            pass

    if debug_constraints:
        try:
            snap = _constraint_debug_snapshot(base, scorefxn)
        except Exception:
            snap = {}
        print(
            f"  [PNear DEBUG] begin state={state} sampler={sampler} link_constraints={bool(link_constraints)} "
            f"n_specs={len(debug_link_specs)} base_snapshot={snap}",
            flush=True,
        )

    if state == "unbound" and sampler == "genkic":
        # GenKIC can fail for some topologies (e.g., head-to-tail + other crosslinks).
        # For robustness, fall back to crankshaft if GenKIC throws.
        try:
            stats = _pnear_genkic_sample_unbound(
                lig_pose=base,
                scorefxn=scorefxn,
                n_decoys=n_decoys,
                kT=kT,
                rmsd_lambda=rmsd_lambda,
                link_csv_path=link_csv_path,
                debug_constraints=debug_constraints,
                debug_first_n=debug_first_n,
                debug_link_specs=debug_link_specs,
                debug_link_csv_path=link_csv_path,
            )
            return {
                **stats,
                "PNear_n": int(n_decoys),
                "PNear_kT": float(kT),
                "PNear_lambda": float(rmsd_lambda),
                "PNear_chain": ligand_chain_letter,
                "PNear_method": method,
                "PNear_state": state,
                "PNear_sampler": sampler,
                "PNear_sampler_used": "genkic",
            }
        except Exception as e:
            if debug_constraints:
                print(f"  [PNear DEBUG] genkic failed, fallback to crankshaft: {e}", flush=True)
            stats = _pnear_crankshaft_sample_unbound(
                lig_pose=base,
                scorefxn=scorefxn,
                n_decoys=n_decoys,
                kT=kT,
                rmsd_lambda=rmsd_lambda,
                debug_constraints=debug_constraints,
                debug_first_n=debug_first_n,
                debug_link_specs=debug_link_specs,
                debug_link_csv_path=link_csv_path,
            )
            return {
                **stats,
                "PNear_n": int(n_decoys),
                "PNear_kT": float(kT),
                "PNear_lambda": float(rmsd_lambda),
                "PNear_chain": ligand_chain_letter,
                "PNear_method": method,
                "PNear_state": state,
                "PNear_sampler": sampler,
                "PNear_sampler_used": "crankshaft",
                "PNear_fallback_reason": str(e),
            }

    if state == "unbound" and sampler == "crankshaft":
        stats = _pnear_crankshaft_sample_unbound(
            lig_pose=base,
            scorefxn=scorefxn,
            n_decoys=n_decoys,
            kT=kT,
            rmsd_lambda=rmsd_lambda,
            debug_constraints=debug_constraints,
            debug_first_n=debug_first_n,
            debug_link_specs=debug_link_specs,
            debug_link_csv_path=link_csv_path,
        )
        return {
            **stats,
            "PNear_n": int(n_decoys),
            "PNear_kT": float(kT),
            "PNear_lambda": float(rmsd_lambda),
            "PNear_chain": ligand_chain_letter,
            "PNear_method": method,
            "PNear_state": state,
            "PNear_sampler": sampler,
            "PNear_sampler_used": "crankshaft",
        }

    if sampler == "genkic" and state != "unbound":
        # Keep behavior explicit: GenKIC sampling is only implemented for ligand-only sampling for now.
        sampler = "quick"

    if mm is None:
        # Ligand-only MoveMap: allow full bb/chi on all residues in the ligand pose.
        from pyrosetta import rosetta
        mm = rosetta.core.kinematics.MoveMap()
        mm.set_bb(True)
        mm.set_chi(True)
        mm.set_jump(False)

    # Movers for sampling:
    small = rosetta.protocols.simple_moves.SmallMover(mm, 1.0, 5)  # kT=1.0, nmoves=5
    small.angle_max("H", 25.0)
    small.angle_max("E", 25.0)
    small.angle_max("L", 25.0)

    min_mover = rosetta.protocols.minimization_packing.MinMover()
    min_mover.movemap(mm)
    min_mover.score_function(scorefxn)
    min_mover.min_type("lbfgs_armijo_nonmonotone")

    relaxer = None
    if method == "fastrelax":
        from pyrosetta.rosetta.protocols.relax import FastRelax
        relaxer = FastRelax()
        relaxer.set_scorefxn(scorefxn)
        try:
            relaxer.set_movemap(mm)
        except Exception:
            pass
        try:
            relaxer.set_repeat(1)
        except Exception:
            pass

    energies = []
    rmsds = []

    for i in range(n_decoys):
        decoy = base.clone()
        if seed is not None:
            # Best-effort reproducibility. Not all stochastic sources are covered, but this helps.
            try:
                rosetta.numeric.random.rg().set_seed(int(seed) + i)
            except Exception:
                pass

        # Diversify + minimize/relax ligand only:
        small.apply(decoy)
        min_mover.apply(decoy)
        if relaxer is not None:
            relaxer.apply(decoy)

        if state == "unbound":
            lig = decoy
        else:
            lig = _ligand_pose_from_chainA_or_all(decoy, ligand_chain_letter)
            # split-by-chain loses constraints; re-add ligand-local constraints so bound-state PNear can still feel crosslinks
            if link_constraints:
                try:
                    link_specs_lig = list(_iter_crosslinks_in_pose(lig))
                    if auto_head_tail_constraint:
                        for (pC, aC, pN, aN, rC, rN, ch, seqC, seqN) in _iter_head_tail_candidates_from_pose(lig):
                            link_specs_lig.append((pC, aC, pN, aN, rC, rN))
                    add_link_constraints_from_rules(
                        lig,
                        link_specs_lig,
                        link_csv_path=link_csv_path,
                        dist_sigma=constraint_dist_sigma,
                        angle_sigma_deg=constraint_angle_sigma_deg,
                        dihedral_sigma_deg=constraint_dihedral_sigma_deg,
                    )
                except Exception:
                    pass

        if debug_constraints and (i < int(debug_first_n) or i == n_decoys - 1):
            snap_decoy = _constraint_debug_snapshot(decoy, scorefxn)
            snap_lig = _constraint_debug_snapshot(lig, scorefxn)
            geom = {}
            try:
                if debug_link_specs and state == "unbound":
                    geom = _measure_link_geometry(lig, debug_link_specs, link_csv_path=link_csv_path)
            except Exception:
                geom = {}
            print(f"  [PNear DEBUG] quick decoy#{i} decoy_snapshot={snap_decoy} lig_snapshot={snap_lig} geom={geom}", flush=True)
        try:
            rmsd = rosetta.core.scoring.all_atom_rmsd(ref_lig, lig)
        except Exception:
            # fallback: CA rmsd
            rmsd = rosetta.core.scoring.CA_rmsd(ref_lig, lig)

        e = float(scorefxn(lig))
        energies.append(e)
        rmsds.append(float(rmsd))

    pnear = _compute_pnear_from_ensemble(energies, rmsds, kT=kT, rmsd_lambda=rmsd_lambda)
    E = np.asarray(energies, dtype=float)
    R = np.asarray(rmsds, dtype=float)
    return {
        "PNear": pnear,
        "PNear_n": int(n_decoys),
        "PNear_kT": float(kT),
        "PNear_lambda": float(rmsd_lambda),
        "PNear_chain": ligand_chain_letter,
        "PNear_method": method,
        "PNear_state": state,
        "PNear_sampler": sampler,
        "PNear_Emin": float(np.min(E)) if energies else float("nan"),
        "PNear_Emean": float(np.mean(E)) if energies else float("nan"),
        "PNear_Estd": float(np.std(E)) if energies else float("nan"),
        "PNear_Rmin": float(np.min(R)) if rmsds else float("nan"),
        "PNear_Rmean": float(np.mean(R)) if rmsds else float("nan"),
        "PNear_Rstd": float(np.std(R)) if rmsds else float("nan"),
        "PNear_Rmax": float(np.max(R)) if rmsds else float("nan"),
    }


def _swap_residue_type(pose, seqpos: int, new_name: str):
    """
    Replace pose residue type at seqpos with new_name (must be present in ResidueTypeSet),
    copying existing coordinates where possible.
    """
    from pyrosetta import rosetta

    rts = pose.residue_type_set_for_pose()
    if not rts.has_name(new_name):
        raise RuntimeError(f"ResidueType '{new_name}' not found in ResidueTypeSet (did PyRosetta init load extra_res_fa?)")
    new_rt = rts.name_map(new_name)
    rosetta.core.pose.replace_pose_residue_copying_existing_coordinates(pose, seqpos, new_rt)


def _ensure_ser_thr_sidechain_connectable(pose, seqpos: int, atom_name: str) -> bool:
    """
    Ensure SER/THR sidechain hydroxyl atoms have a Rosetta 'CONNECT' so declare_chemical_bond can work.
    We do this by swapping to custom residue types SERX/THRX (loaded via -extra_res_fa).
    """
    r = pose.residue(seqpos)
    name3 = r.name3()
    atom = atom_name.strip().upper()

    if name3 == "SER" and atom == "OG":
        _swap_residue_type(pose, seqpos, "SERX")
        return True
    if name3 == "THR" and atom in ("OG1", "OG"):
        # Some PDBs may write THR hydroxyl as OG (non-standard); accept both.
        _swap_residue_type(pose, seqpos, "THRX")
        return True
    if name3 == "TYR" and atom == "OH":
        _swap_residue_type(pose, seqpos, "TYRX")
        return True

    return False


def find_residue_index(pose, chain, res_seq):
    """
    辅助函数：根据 Chain 和 ResSeq 查找 Pose 索引
    """
    # 1. 尝试直接使用 pdb2pose
    if chain:
        p = pose.pdb_info().pdb2pose(chain, res_seq)
        if p != 0: return p

    # 2. 遍历查找 (处理 chain 为空或 pdb2pose 失败的情况)
    candidates = []
    for i in range(1, pose.total_residue() + 1):
        if pose.pdb_info().number(i) == res_seq:
            p_chain = pose.pdb_info().chain(i)
            candidates.append((i, p_chain))

    if len(candidates) == 1:
        return candidates[0][0]
    elif len(candidates) > 1:
        if chain:
            for idx, ch in candidates:
                if ch == chain: return idx
    return 0


def safe_declare_bond(pose, p1, a1, p2, a2, strict=True):
    """
    健壮的化学键创建函数 (核心修复版):
    1. 自动处理二硫键
    2. 自动剥离冲突的 N-term/C-term 变体 (解决 SER:Nterm 报错)
    3. 自动添加 SIDECHAIN_CONJUGATION 变体 (解决 LYS/ASP 连接报错)
    """
    if p1 == 0 or p2 == 0: return False

    conf = pose.conformation()
    r1 = pose.residue(p1)
    r2 = pose.residue(p2)

    # CSV bond files use this path too, so handle head-to-tail links here rather
    # than relying only on PDB LINK parsing to remove terminal variants.
    try:
        if _try_head_tail_cyclization(pose, p1, a1, p2, a2):
            print(f"  [Bond Created] 头尾环化成功: {p1}-{p2}", flush=True)
            return True
    except Exception:
        if strict:
            raise
        return False

    # --- 1. 二硫键特判 ---
    if r1.name3() == "CYS" and r2.name3() == "CYS" and a1.strip() == "SG" and a2.strip() == "SG":
        if not r1.is_bonded(r2):
            try:
                conf.form_disulfide(p1, p2)
                print(f"  [Bond Info] 二硫键创建成功: {p1}(CYS)-{p2}(CYS)")
                return True
            except: pass

    # --- 2. 准备工作：判断是否为侧链原子 ---
    backbone_atoms = ["N", "CA", "C", "O", "H", "HA"]
    is_sidechain_1 = a1.strip() not in backbone_atoms
    is_sidechain_2 = a2.strip() not in backbone_atoms

    # --- 2.5. SER/THR 羟基侧链连接：从“跳过”改为“真修复” ---
    # Rosetta 默认数据库里 SER/THR 不提供 SIDECHAIN_CONJUGATION patch，
    # 因此 declare_chemical_bond 会报 "SER doesnt have connection at OG"。
    # 我们通过自定义 residue params (SERX/THRX) 来提供 CONNECT，并在这里自动替换。
    if is_sidechain_1:
        try:
            _ensure_ser_thr_sidechain_connectable(pose, p1, a1)
        except Exception:
            if strict:
                raise
    if is_sidechain_2:
        try:
            _ensure_ser_thr_sidechain_connectable(pose, p2, a2)
        except Exception:
            if strict:
                raise

    # 定义需要清理的终端变体
    term_variants = [
        VariantType.LOWER_TERMINUS_VARIANT,
        VariantType.UPPER_TERMINUS_VARIANT
    ]
    # 尝试添加额外的变体类型（如果存在）
    if hasattr(VariantType, "NtermProteinFull"):
        term_variants.append(VariantType.NtermProteinFull)
    if hasattr(VariantType, "CtermProteinFull"):
        term_variants.append(VariantType.CtermProteinFull)

    # --- 3. 修复变体冲突 ---
    # 对两个残基分别处理
    # Debug: Check expected atom removals for amidation
    expected_removals = {
        "ASP": "OD2",
        "GLU": "OE2",
        "ASN": "ND2",
        "GLN": "NE2",
    }

    for p_idx, is_sidechain in [(p1, is_sidechain_1), (p2, is_sidechain_2)]:
        if is_sidechain:
            r = pose.residue(p_idx)
            r_name3 = r.name3()

            # Debug: Check if atoms that should be removed already exist
            # For Asp/Glu amidation, check if OD2/OE2 exists (should be removed)
            # For Asn/Gln amidation, check if ND2/NE2 exists (should be removed)
            if r_name3 in expected_removals:
                atom_to_remove = expected_removals[r_name3]
                has_atom_to_remove = r.has(atom_to_remove)

                # Check if variant is already applied (most reliable indicator)
                has_variant = pose.residue(p_idx).has_variant_type(VariantType.SIDECHAIN_CONJUGATION)

                # Check for amidation state indicators (atom naming)
                is_already_amidated_by_name = False
                if r_name3 == "ASP":
                    # If has OD (not OD1/OD2), it's already amidation state
                    if r.has("OD") and not r.has("OD1") and not r.has("OD2"):
                        is_already_amidated_by_name = True
                elif r_name3 == "GLU":
                    # If has OE (not OE1/OE2), it's already amidation state
                    if r.has("OE") and not r.has("OE1") and not r.has("OE2"):
                        is_already_amidated_by_name = True

                # Print detailed state information
                if has_variant:
                    # Variant already applied - should be in amidation state
                    if r_name3 == "GLU":
                        if r.has("OE") and not r.has("OE2"):
                            print(f"  [Bond Debug] {r_name3}({p_idx}): Already amidation state (has variant, has OE, no OE2)", flush=True)
                        elif has_atom_to_remove:
                            print(f"  [Bond Debug] {r_name3}({p_idx}): WARNING - Has variant but still has {atom_to_remove} (unexpected!)", flush=True)
                        else:
                            print(f"  [Bond Debug] {r_name3}({p_idx}): Has variant, {atom_to_remove} removed", flush=True)
                    elif r_name3 == "ASP":
                        if r.has("OD") and not r.has("OD2"):
                            print(f"  [Bond Debug] {r_name3}({p_idx}): Already amidation state (has variant, has OD, no OD2)", flush=True)
                        elif has_atom_to_remove:
                            print(f"  [Bond Debug] {r_name3}({p_idx}): WARNING - Has variant but still has {atom_to_remove} (unexpected!)", flush=True)
                        else:
                            print(f"  [Bond Debug] {r_name3}({p_idx}): Has variant, {atom_to_remove} removed", flush=True)
                elif is_already_amidated_by_name:
                    # Atom naming suggests amidation, but variant not applied yet
                    print(f"  [Bond Debug] {r_name3}({p_idx}): Atom naming suggests amidation state (has {'OE' if r_name3=='GLU' else 'OD'}, no {'OE2' if r_name3=='GLU' else 'OD2'}), but variant not applied", flush=True)
                elif has_atom_to_remove:
                    # Normal case: atom exists and will be removed by variant
                    # Note: Even if structure is "chemically" amidation, PDB may still have OE2 coordinates
                    # or Rosetta's standard residue type includes OE2 until variant is applied
                    print(f"  [Bond Debug] {r_name3}({p_idx}): {atom_to_remove} exists in residue type (will be removed when SIDECHAIN_CONJUGATION variant is applied)", flush=True)
                else:
                    # Atom doesn't exist - might be already removed or structure issue
                    print(f"  [Bond Debug] {r_name3}({p_idx}): {atom_to_remove} not found in residue type (may already be removed or structure incomplete)", flush=True)

            # A. 移除冲突的终端变体 (解决 N 端 SER 无法侧链成键的问题)
            for v in term_variants:
                if pose.residue(p_idx).has_variant_type(v):
                    try:
                        pyrosetta.rosetta.core.pose.remove_variant_type_from_pose_residue(pose, v, p_idx)
                    except: pass

            # B. 添加侧链连接变体 (解决 LYS/ASP/GLU 无法连接的问题)
            # 注意：某些残基（如 CYS:disulfide）可能已经通过二硫键变体"占位"，再加 SIDECHAIN_CONJUGATION 会失败
            # 另外，SER 等也可能需要特殊处理
            if pose.residue(p_idx).name3() in ("SER", "THR"):
                # SER/THR 我们使用自定义 residue params (SERX/THRX)，不走 patch 变体。
                continue
            if not pose.residue(p_idx).has_variant_type(VariantType.SIDECHAIN_CONJUGATION):
                # 只有当该残基还没连接或不是特殊类型时才尝试添加
                # 如果是 CYS 且参与二硫键，通常不需要再加 SIDECHAIN_CONJUGATION
                r_name = pose.residue(p_idx).name()
                if "CYS:disulfide" in r_name:
                    continue

                try:
                    pyrosetta.rosetta.core.pose.add_variant_type_to_pose_residue(pose, VariantType.SIDECHAIN_CONJUGATION, p_idx)
                    print(f"  [Bond Debug] Added SIDECHAIN_CONJUGATION variant to {r_name3}({p_idx})", flush=True)
                except Exception as e:
                    # 如果添加变体失败，打印详细信息以便调试（特别是 SER 等特殊残基）
                    r_type = pose.residue(p_idx).type()
                    atom_to_remove = expected_removals.get(r_name3, "N/A")
                    print(f"  [Bond Debug] WARNING: Failed to add SIDECHAIN_CONJUGATION to {r_type.name()} (seq={p_idx}): {e}", flush=True)
                    print(f"  [Bond Debug] This may happen if the atom to remove ({atom_to_remove}) is already missing or structure is incompatible", flush=True)
                    if strict:
                        raise
            else:
                print(f"  [Bond Debug] {r_name3}({p_idx}): Already has SIDECHAIN_CONJUGATION variant", flush=True)

    # --- 4. 建立连接 ---
    try:
        # 再次检查是否已连接
        if pose.residue(p1).is_bonded(pose.residue(p2)):
            print(f"  [Bond Check] 已存在连接: {p1} {r1.name3()} {a1} - {p2} {r2.name3()} {a2}")
            return True

        # 针对 SER/THR 等含羟基侧链的特殊处理
        # 很多时候 Rosetta 需要显式的连接名称或特定的 Variant
        conf.declare_chemical_bond(p1, a1, p2, a2)
        # Verify bond was created successfully
        if not pose.residue(p1).is_bonded(pose.residue(p2)):
            raise RuntimeError(f"Bond declared but not verified: {p1} {r1.name3()} {a1} - {p2} {r2.name3()} {a2}")
        print(f"  [Bond Created] 新建连接成功: {p1} {r1.name3()} {a1} - {p2} {r2.name3()} {a2}")
        return True
    except Exception as e:
        # SER/THR: 尝试在失败后再做一次“替换 + 重试”
        msg = str(e)
        if "doesnt have connection" in msg and (" OG" in msg or " OG1" in msg):
            did_fix = False
            if is_sidechain_1:
                did_fix = _ensure_ser_thr_sidechain_connectable(pose, p1, a1) or did_fix
            if is_sidechain_2:
                did_fix = _ensure_ser_thr_sidechain_connectable(pose, p2, a2) or did_fix
            if did_fix:
                conf = pose.conformation()
                conf.declare_chemical_bond(p1, a1, p2, a2)
                # Verify bond was created successfully
                if not pose.residue(p1).is_bonded(pose.residue(p2)):
                    raise RuntimeError(f"Bond declared (retry) but not verified: {p1} {pose.residue(p1).name3()} {a1} - {p2} {pose.residue(p2).name3()} {a2}")
                print(f"  [Bond Created] (Retry) 新建连接成功: {p1} {pose.residue(p1).name3()} {a1} - {p2} {pose.residue(p2).name3()} {a2}")
                return True

        # 其他类型的错误仍然打印详细信息
        r1_type = pose.residue(p1).type()
        r2_type = pose.residue(p2).type()
        print(f"  [Bond Error] 连接失败 {p1}({r1_type.name()}):{a1} - {p2}({r2_type.name()}):{a2}")
        print(f"    Error Msg: {e}")
        if strict:
            raise
        return False


def apply_pdb_links(pose, pdb_path, strict=True):
    """
    解析 PDB 文件中的 LINK 记录并应用化学键。
    """
    if not os.path.exists(pdb_path):
        return 0

    count = 0
    try:
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith("LINK"):
                    print(f"  [DEBUG] Found LINK line: {line.strip()}")
                    try:
                        # 解析 PDB LINK (列索引从0开始)
                        a1 = line[12:16].strip()
                        c1 = line[21].strip() if line[21].strip() else line[20].strip()
                        r1 = int(line[22:26].strip())

                        a2 = line[42:46].strip()
                        c2 = line[51].strip() if line[51].strip() else line[50].strip()
                        r2 = int(line[52:56].strip())

                        print(f"  [DEBUG] Parsed: {c1}.{r1}.{a1} -> {c2}.{r2}.{a2}")

                        # 查找残基并建立连接
                        p1 = find_residue_index(pose, c1, r1)
                        p2 = find_residue_index(pose, c2, r2)
                        print(f"  [DEBUG] Residue Indices: p1={p1}, p2={p2}")

                        # Special-case: head-to-tail backbone cyclization uses polymeric C--N,
                        # which will fail if the endpoints still carry N/C-terminus variants.
                        a1u = a1.strip().upper()
                        a2u = a2.strip().upper()
                        if (a1u, a2u) in [("C", "N"), ("N", "C")]:
                            pC = int(p1) if a1u == "C" else int(p2)
                            pN = int(p2) if a2u == "N" else int(p1)
                            same_chain = True
                            try:
                                pdb_info = pose.pdb_info()
                                if pdb_info:
                                    same_chain = (pdb_info.chain(pC) == pdb_info.chain(pN))
                            except Exception:
                                pass
                            # Only do this when the endpoints look like real termini.
                            try:
                                is_term_like = pose.residue(pN).is_lower_terminus() and pose.residue(pC).is_upper_terminus()
                            except Exception:
                                # Fallback: variant-type check
                                is_term_like = (
                                    pose.residue(pN).has_variant_type(VariantType.LOWER_TERMINUS_VARIANT)
                                    or (hasattr(VariantType, "NtermProteinFull") and pose.residue(pN).has_variant_type(VariantType.NtermProteinFull))
                                ) and (
                                    pose.residue(pC).has_variant_type(VariantType.UPPER_TERMINUS_VARIANT)
                                    or (hasattr(VariantType, "CtermProteinFull") and pose.residue(pC).has_variant_type(VariantType.CtermProteinFull))
                                )

                            if same_chain and is_term_like:
                                try:
                                    _ensure_head_tail_cyclized(pose, pC=pC, pN=pN)
                                    print(f"  [Bond Created] 头尾环化成功: {pC}({pose.residue(pC).name3()}) C - {pN}({pose.residue(pN).name3()}) N")
                                    count += 1
                                    continue
                                except Exception as e:
                                    print(f"  [Bond Error] 头尾环化失败: {e}")
                                    if strict:
                                        raise
                                    continue

                        if safe_declare_bond(pose, p1, a1, p2, a2, strict=strict):
                            count += 1
                    except Exception as e:
                        print(f"  [DEBUG Link Parse Error] {e}")
                        # 解析错误可以忽略；建键错误在 strict=True 时会在 safe_declare_bond 内抛出
                        if not strict:
                            pass
    except Exception as e:
        print(f"  [Link Read Error] {e}")

    if count > 0:
        print(f"  [Link Info] 从 PDB LINK 记录成功应用了 {count} 个化学键", flush=True)

    return count  # <--- 关键修复：确保有返回值


def apply_custom_bonds(pose, bond_file, strict=True):
    """
    读取键连接文件 (CSV) 并应用 chemical bonds 到 pose。
    """
    if not bond_file or not os.path.exists(bond_file):
        return 0

    count = 0
    try:
        df = pd.read_csv(bond_file)

        # 简单检查列名
        needed = ['res1_chain', 'res1_idx', 'atom1_name', 'res2_chain', 'res2_idx', 'atom2_name']
        if not all(c in df.columns for c in needed):
            print(f"  [Warning] Bond file {os.path.basename(bond_file)} 缺少必要列")
            return 0

        for i, row in df.iterrows():
            if 'is_valid' in row and str(row['is_valid']) == '0':
                continue

            # 读取信息
            c1, r1 = row['res1_chain'], int(row['res1_idx'])
            a1 = row['atom1_name']
            c2, r2 = row['res2_chain'], int(row['res2_idx'])
            a2 = row['atom2_name']

            # 查找残基
            p1 = find_residue_index(pose, c1, r1)
            p2 = find_residue_index(pose, c2, r2)

            # 使用统一的安全连接函数
            if safe_declare_bond(pose, p1, a1, p2, a2, strict=strict):
                count += 1

        if count > 0:
            print(f"  [Bond Info] 成功应用了 {count} 个自定义化学键 ({os.path.basename(bond_file)})", flush=True)

    except Exception as e:
        print(f"  [Bond Error] 读取或处理键文件出错: {e}")
        if strict:
            raise

    return count  # <--- 关键修复：确保有返回值


def _collect_pdb_like_files(struct_folder, output_dir):
    """
    收集 PDB/CIF 文件
    返回排序后的文件列表，确保顺序一致（用于 multi-node round-robin 分配）
    """
    struct_files = []
    cif_tmp_dir = os.path.join(output_dir, "_cif_to_pdb")

    # Use sorted() to ensure consistent file order across runs
    # This is critical for multi-node round-robin assignment to match previous results
    for f in sorted(os.listdir(struct_folder)):
        full = os.path.join(struct_folder, f)
        if not os.path.isfile(full):
            continue

        ext = os.path.splitext(f)[1].lower()
        if ext == ".pdb":
            struct_files.append(full)
        elif ext in [".cif", ".mmcif"]:
            os.makedirs(cif_tmp_dir, exist_ok=True)
            base = os.path.splitext(os.path.basename(f))[0]
            out_pdb = os.path.join(cif_tmp_dir, base + ".pdb")
            if not os.path.exists(out_pdb):
                try:
                    parser = MMCIFParser(QUIET=True)
                    structure = parser.get_structure(base, full)
                    io = PDBIO()
                    io.set_structure(structure)
                    io.save(out_pdb)
                except:
                    continue
            struct_files.append(out_pdb)

    # Return sorted list to ensure consistent order
    # Sort by basename to ensure consistent ordering regardless of path
    return sorted(struct_files, key=lambda x: os.path.basename(x))

# ======================== 氢键和回转半径计算 ========================

def calculate_hydrogen_bonds(pose, target_chain_id=None):
    """
    计算氢键数量，分为链间氢键和目标链内部氢键。

    Args:
        pose: PyRosetta pose 对象
        target_chain_id: 目标链ID（如 "A"），如果为None则只计算链间氢键

    Returns:
        dict with keys:
            - 'inter_chain': 链间氢键数量
            - 'intra_target_chain': 目标链内部氢键数量（如果指定了target_chain_id）
            - 'total': 总氢键数量
    """
    from pyrosetta import rosetta

    try:
        # 获取氢键集合
        hbond_set = pose.get_hbonds()
        num_chains = pose.num_chains()

        # 获取链ID映射
        chain_ids = []
        chain_residue_ranges = {}  # chain_id -> set of residue indices
        if pose.pdb_info():
            for chain_num in range(1, num_chains + 1):
                chain_start = pose.chain_begin(chain_num)
                chain_end = pose.chain_end(chain_num)
                c_id = pose.pdb_info().chain(chain_start)
                if c_id not in chain_ids:
                    chain_ids.append(c_id)
                    chain_residue_ranges[c_id] = set(range(chain_start, chain_end + 1))
        else:
            for chain_num in range(1, num_chains + 1):
                chain_start = pose.chain_begin(chain_num)
                chain_end = pose.chain_end(chain_num)
                c_id = chr(64 + chain_num)
                chain_ids.append(c_id)
                chain_residue_ranges[c_id] = set(range(chain_start, chain_end + 1))

        inter_chain_hbonds = 0
        intra_target_chain_hbonds = 0

        # 获取目标链的残基范围
        target_chain_residues = None
        if target_chain_id and target_chain_id in chain_residue_ranges:
            target_chain_residues = chain_residue_ranges[target_chain_id]

        # --- 修改开始：使用索引遍历 HBondSet ---
        n_hbonds = hbond_set.nhbonds()
        for i in range(1, n_hbonds + 1):
            hbond = hbond_set.hbond(i)

            donor_res = hbond.don_res()
            acceptor_res = hbond.acc_res()

            # 判断是否跨链
            donor_chain = None
            acceptor_chain = None
            # ... (后续逻辑保持不变)
            for c_id, res_range in chain_residue_ranges.items():
                if donor_res in res_range:
                    donor_chain = c_id
                if acceptor_res in res_range:
                    acceptor_chain = c_id

            # 链间氢键
            if donor_chain != acceptor_chain:
                inter_chain_hbonds += 1
            # 目标链内部氢键
            elif target_chain_residues and donor_res in target_chain_residues and acceptor_res in target_chain_residues:
                intra_target_chain_hbonds += 1
        # --- 修改结束 ---

        # 总氢键数量就是所有氢键的数量
        total_hbonds = hbond_set.nhbonds()  # PyRosetta 2026 HBondSet has no __len__

        return {
            'inter_chain': inter_chain_hbonds,
            'intra_target_chain': intra_target_chain_hbonds if target_chain_residues else 0,
            'total': total_hbonds
        }
    except Exception as e:
        print(f"  [Warning] 氢键计算失败: {e}", flush=True)
        return {
            'inter_chain': 0,
            'intra_target_chain': 0,
            'total': 0
        }


def calculate_rg_calpha(pose, target_chain_id=None):
    """
    计算C-alpha回转半径（Radius of Gyration）。
    如果指定了target_chain_id，则只计算目标链的Rg；否则计算整个结构的Rg。

    Args:
        pose: PyRosetta pose 对象
        target_chain_id: 目标链ID（如 "A"），如果为None则计算整个结构的Rg

    Returns:
        float: C-alpha回转半径（单位：Å），如果计算失败返回None
    """
    try:
        import numpy as np

        # 获取目标链的残基范围
        ca_coords = []
        if target_chain_id:
            num_chains = pose.num_chains()
            target_chain_idx = None

            # 找到目标链的索引
            if pose.pdb_info():
                for chain_num in range(1, num_chains + 1):
                    chain_start = pose.chain_begin(chain_num)
                    c_id = pose.pdb_info().chain(chain_start)
                    if c_id == target_chain_id:
                        target_chain_idx = chain_num
                        break
            else:
                # 如果没有pdb_info，使用默认映射
                target_chain_idx = ord(target_chain_id.upper()) - 64

            if target_chain_idx is None:
                return None

            chain_start = pose.chain_begin(target_chain_idx)
            chain_end = pose.chain_end(target_chain_idx)

            # 提取目标链的CA坐标
            for res_idx in range(chain_start, chain_end + 1):
                try:
                    ca_coord = pose.residue(res_idx).xyz("CA")
                    ca_coords.append([ca_coord.x, ca_coord.y, ca_coord.z])
                except:
                    continue
        else:
            # 提取所有链的CA坐标
            for res_idx in range(1, pose.total_residue() + 1):
                try:
                    ca_coord = pose.residue(res_idx).xyz("CA")
                    ca_coords.append([ca_coord.x, ca_coord.y, ca_coord.z])
                except:
                    continue

        if len(ca_coords) < 2:
            return None

        ca_coords = np.array(ca_coords)

        # 计算质心
        centroid = np.mean(ca_coords, axis=0)

        # 计算距离平方
        distances_sq = np.sum((ca_coords - centroid) ** 2, axis=1)

        # 计算回转半径（C-alpha模式，质量均匀分布）
        rg = np.sqrt(np.mean(distances_sq))

        return float(rg)
    except Exception as e:
        print(f"  [Warning] C-alpha回转半径计算失败: {e}", flush=True)
        return None


# ======================== 计算逻辑 ========================

def compute_energy_for_pdb(
    pdb_path,
    relax=True,
    bond_file=None,
    compute_pnear: bool = False,
    pnear_n: int = 50,              # PNear: 采样 decoy 数量（越大越稳，但更慢）
    pnear_kT: float = 1.0,          # PNear: Boltzmann 权重的 kT
    pnear_lambda: float = 1.5,      # PNear: “near” 的 RMSD 尺度参数 λ（Å）
    pnear_chain: str = "A",         # 复合物中环肽配体链（PDB chain letter）；单体时忽略
    pnear_method: str = "fastrelax",# quick 采样内部用：fastrelax 或 min
    pnear_state: str = "unbound",   # unbound=ligand-only（用于构象熵损失）；bound=complex(受体冻结)
    pnear_sampler: str = "quick",   # PNear 采样器：auto/quick/crankshaft/genkic（见 batch_energy 注释）
    # ===== Crosslink constraints (link.csv) =====
    link_constraints: bool = False,         # 是否对交联键加显式几何约束（强烈建议在 PNear/Relax 时打开）
    link_csv_path: str | None = None,       # 规则文件路径；默认用 BondFlow/config/link.csv
    constraint_weight: float = 1.0,         # 约束项权重（同时作用于 atom_pair/angle/dihedral）
    constraint_dist_sigma: float = 0.15,    # 距离约束 sigma (Å)
    constraint_angle_sigma_deg: float = 15.0,   # 角度约束 sigma (deg)
    constraint_dihedral_sigma_deg: float = 10.0,# 二面角约束 sigma (deg)
    constrain_in_relax: bool = True,        # Relax 时是否启用约束
    constrain_in_pnear: bool = True,        # PNear 采样时是否启用约束（unbound 时对 ligand-only）
    auto_head_tail_constraint: bool = False,# 是否自动对每条链的“头尾 C-N”添加约束（即使 PDB 没有 LINK）
    auto_head_tail_bond: bool = False,      # 是否自动创建头尾 C-N 化学键（谨慎使用；适用于确实是头尾环但缺少 LINK 的输入）
    # 结合能：若为 True，则 InterfaceAnalyzer / 差分法仅在「去掉链间 link 几何约束」的 pose 副本上计算；Total_Energy 等仍用原 pose
    exclude_interchain_covalent_from_binding: bool = False,
    pnear_debug_constraints: bool = False,  # 是否打印 PNear 扰动阶段“约束是否生效”的调试信息
    pnear_debug_first_n: int = 3,           # 仅打印前 N 个 decoy + 最后 1 个
    # ===== Energy component extraction =====
    extract_dslf_fa13: bool = False,        # 是否提取二硫键评分 (dslf_fa13)
    extract_interchain_dslf_energy: bool = False,  # 是否提取链间二硫键能量（若不存在可返回惩罚值）
    interchain_dslf_missing_penalty: float = 1e6,  # 无链间二硫键时返回的大惩罚值
    extract_fa_dun: bool = False,           # 是否提取成键残基的 Dunbrack rotamer 能量 (fa_dun)
    extract_packstat: bool = False,         # 是否对目标 chain 计算 PyRosetta PackStat（堆积质量，越高越好）
    target_chain_id: str | None = None,     # 目标 chain ID，用于计算该 chain 单独的能量（稳定性指标）
    # ===== Output =====
    save_relaxed_pdb: bool = False,         # 是否保存 relax 后结构
    relaxed_pdb_dir: str | None = None,     # 保存目录（默认 output_dir/energy_results/relaxed_structures）
    output_dir: str | None = None,          # batch_energy 传入，用于构造默认 relaxed 输出目录
):
    """
    计算单个结构的总能量、结合能；可选计算 PNear（用于估计环肽构象熵相关指标）。

    exclude_interchain_covalent_from_binding:
        若为 True，仅在对 Binding_Energy 使用 pose 副本：清空约束后按 link_specs 只重新添加「同链」交联的
        link.csv 几何约束；链间交联约束不参与结合能。仅在本次计算中确实通过 add_link_constraints_from_rules
        加过约束（link_constraints_added>0）时生效，避免在未加约束时误在 binding 副本上「新加」链内约束。
        化学拓扑（PDB 二硫键等）未移除，dslf 等仍可能含链间贡献。

    PNear 相关参数说明（高层语义）：
    - pnear_state='unbound'：在游离态对环肽本体采样（更贴近“unbound -> bound”的构象熵损失）
    - pnear_state='bound'  ：在复合物中采样（受体冻结），更偏 induced-fit / bound basin
    - pnear_sampler='auto' ：头尾环用 GenKIC，否则用 crankshaft（更适合内酯/异肽/二硫等交联环）
    """
    # 初始化 PyRosetta（多进程模式下每个进程都需要 init 一次；该函数保证每个进程只 init 一次）
    _init_pyrosetta_once()

    scorefxn = pyrosetta.rosetta.core.scoring.get_score_function()
    pdb_name = os.path.splitext(os.path.basename(pdb_path))[0]
    start_time = time.time()
    print(f"启动计算: {pdb_name} | PID={os.getpid()}", flush=True)

    try:
        pose = pose_from_file(pdb_path)

        # ---------- 应用自定义键 (环化/二硫键等) ----------
        bond_count = 0

        # 1. 应用 PDB LINK
        link_cnt = apply_pdb_links(pose, pdb_path, strict=True)
        bond_count += link_cnt # 现在 apply_pdb_links 保证返回 int

        # 2. 应用 CSV Bond 文件
        if bond_file:
            csv_cnt = apply_custom_bonds(pose, bond_file, strict=True)
            bond_count += csv_cnt # 现在 apply_custom_bonds 保证返回 int

        # ---------- Optional: Add explicit constraints for crosslinks (from link.csv) ----------
        # 注意：这些约束只影响 relax / 采样，不会改变化学键本身。
        link_specs = []
        if link_constraints:
            print(f"  [Constraint Debug] Detecting covalent bonds for constraint addition...", flush=True)
            pdb_links = list(_iter_pdb_link_records(pose, pdb_path))
            print(f"  [Constraint Debug] Found {len(pdb_links)} LINK records from PDB file", flush=True)
            link_specs.extend(pdb_links)
            if bond_file:
                csv_links = list(_iter_bond_csv_records(pose, bond_file))
                print(f"  [Constraint Debug] Found {len(csv_links)} bonds from CSV file", flush=True)
                link_specs.extend(csv_links)
            # 额外扫描 pose 中实际存在的 crosslink（覆盖没有 LINK 行但有二硫/头尾环等情况）
            pose_links = list(_iter_crosslinks_in_pose(pose))
            print(f"  [Constraint Debug] Found {len(pose_links)} crosslinks from pose scanning", flush=True)
            link_specs.extend(pose_links)
            print(f"  [Constraint Debug] Total link specifications before deduplication: {len(link_specs)}", flush=True)
        # 对缺少 LINK 的“头尾环”提供兜底：把 (last C) - (first N) 加入约束集合（不一定真的成键）
        if auto_head_tail_constraint:
            for (pC, aC, pN, aN, rC, rN, ch, seqC, seqN) in _iter_head_tail_candidates_from_pose(pose):
                link_specs.append((pC, aC, pN, aN, rC, rN))

        # 如用户明确要求，可尝试自动创建头尾化学键（用于输入缺少 LINK 但几何上已闭合的情况）
        if auto_head_tail_bond:
            for (pC, aC, pN, aN, rC, rN, ch, seqC, seqN) in _iter_head_tail_candidates_from_pose(pose):
                try:
                    # Check distance first to avoid forcing bonds on non-cyclic structures
                    # even if the global flag is enabled.
                    resC_obj = pose.residue(int(pC))
                    resN_obj = pose.residue(int(pN))
                    if resC_obj.has(aC) and resN_obj.has(aN):
                        xyzC = resC_obj.xyz(aC)
                        xyzN = resN_obj.xyz(aN)
                        dist = (xyzC - xyzN).norm()
                        if dist > 2.0: # Use 2.0A as a safe threshold (peptide bond is ~1.33A)
                            print(f"  [Info] Skipping auto head-tail bond for chain {ch}: {pC}({rC}).{aC} - {pN}({rN}).{aN} (dist={dist:.2f} > 3.0 A)", flush=True)
                            continue
                        print(f"  [Info] Applying auto head-tail bond for chain {ch}: {pC}({rC}).{aC} - {pN}({rN}).{aN} (dist={dist:.2f} <= 3.0 A)", flush=True)

                    _ensure_head_tail_cyclized(pose, int(pC), int(pN))
                    # Verify bond was created
                    if not pose.residue(int(pC)).is_bonded(pose.residue(int(pN))):
                        print(f"  [Warning] Head-to-tail bond creation failed for {pC}({rC}) C - {pN}({rN}) N (geometry may be too far)")
                except Exception as e:
                    print(f"  [Warning] Failed to create head-to-tail bond for {pC}({rC}) C - {pN}({rN}) N: {e}")
                    # Don't fail silently - this could cause issues during relax
                    # But we continue to allow processing of other structures

        # 真正添加约束（仅当 link_constraints=True）
        if link_constraints:
            # 去重
            seen = set()
            uniq = []
            for (p1, a1, p2, a2, r1, r2) in link_specs:
                k = (int(p1), a1.strip().upper(), int(p2), a2.strip().upper())
                k2 = (k[2], k[3], k[0], k[1])
                if k in seen or k2 in seen:
                    continue
                seen.add(k)
                uniq.append((p1, a1, p2, a2, r1, r2))
            link_specs = uniq

            print(f"  [Constraint Debug] Adding constraints for {len(link_specs)} unique link specifications", flush=True)
            added_cst = add_link_constraints_from_rules(
                pose,
                link_specs,
                link_csv_path=link_csv_path,
                dist_sigma=constraint_dist_sigma,
                angle_sigma_deg=constraint_angle_sigma_deg,
                dihedral_sigma_deg=constraint_dihedral_sigma_deg,
            )
            # record for debugging
            link_constraints_added = int(added_cst)
            if added_cst > 0:
                from pyrosetta import rosetta
                scorefxn.set_weight(rosetta.core.scoring.atom_pair_constraint, float(constraint_weight))
                scorefxn.set_weight(rosetta.core.scoring.angle_constraint, float(constraint_weight))
                scorefxn.set_weight(rosetta.core.scoring.dihedral_constraint, float(constraint_weight))
                print(f"  [Constraint Debug] Set constraint weights: atom_pair={constraint_weight}, angle={constraint_weight}, dihedral={constraint_weight}", flush=True)

                # Warn if constraint weight is too low
                if float(constraint_weight) < 0.5:
                    print(f"  [Constraint Debug] WARNING: Constraint weight ({constraint_weight}) is very low!", flush=True)
                    print(f"  [Constraint Debug] WARNING: Low weights may not effectively constrain geometry during relax.", flush=True)
                    print(f"  [Constraint Debug] WARNING: Recommended: constraint_weight >= 1.0 (typically 2.0-5.0 for strong constraints)", flush=True)

                # Verify constraint weights are actually set
                w_ap = float(scorefxn.get_weight(rosetta.core.scoring.atom_pair_constraint))
                w_ang = float(scorefxn.get_weight(rosetta.core.scoring.angle_constraint))
                w_dih = float(scorefxn.get_weight(rosetta.core.scoring.dihedral_constraint))
                print(f"  [Constraint Debug] Verified weights in scorefunction: atom_pair={w_ap}, angle={w_ang}, dihedral={w_dih}", flush=True)

                # Calculate constraint energy before relax to verify constraints are active
                try:
                    scorefxn(pose)  # Score the pose to populate energy map
                    emap = pose.energies().total_energies()
                    e_ap = float(emap[rosetta.core.scoring.atom_pair_constraint])
                    e_ang = float(emap[rosetta.core.scoring.angle_constraint])
                    e_dih = float(emap[rosetta.core.scoring.dihedral_constraint])
                    e_cst_total = w_ap * e_ap + w_ang * e_ang + w_dih * e_dih
                    print(f"  [Constraint Debug] Constraint energies BEFORE relax: E_atom_pair={e_ap:.3f}, E_angle={e_ang:.3f}, E_dihedral={e_dih:.3f}", flush=True)
                    print(f"  [Constraint Debug] Weighted constraint energy BEFORE relax: {e_cst_total:.3f}", flush=True)
                    if e_cst_total == 0.0 and (w_ap > 0 or w_ang > 0 or w_dih > 0):
                        print(f"  [Constraint Debug] WARNING: Constraint weights > 0 but constraint energy = 0! Constraints may not be properly connected.", flush=True)
                except Exception as e:
                    print(f"  [Constraint Debug] Could not calculate constraint energy: {e}", flush=True)

                # Calculate and report actual bond distances, angles, and dihedral angles BEFORE relax
                try:
                    from pyrosetta import rosetta
                    rules = _load_link_rules(link_csv_path)
                    print(f"  [Bond Geometry] Calculating actual bond distances, angles, and dihedral angles BEFORE relax:", flush=True)
                    for (p1, a1, p2, a2, r1n3, r2n3) in link_specs:
                        rule, flipped = _best_link_rule(rules, r1n3, r2n3, a1, a2)
                        if rule is None:
                            continue
                        if flipped:
                            p1, a1, p2, a2, r1n3, r2n3 = p2, a2, p1, a1, r2n3, r1n3
                            rule, _ = _best_link_rule(rules, r1n3, r2n3, a1, a2)

                        r1 = pose.residue(int(p1))
                        r2 = pose.residue(int(p2))
                        a1u = a1.strip().upper()
                        a2u = a2.strip().upper()
                        if not r1.has(a1u) or not r2.has(a2u):
                            continue

                        id1 = rosetta.core.id.AtomID(r1.atom_index(a1u), int(p1))
                        id2 = rosetta.core.id.AtomID(r2.atom_index(a2u), int(p2))

                        # Check dihedral 1
                        di_ai = (rule.get("dihedral_1_anchor_i") or "").strip().upper()
                        di_aj = (rule.get("dihedral_1_anchor_j") or "").strip().upper()
                        if di_ai and di_aj:
                            def find_atom_with_alias(residue, atom_name):
                                atom_name = atom_name.strip().upper()
                                if residue.has(atom_name):
                                    return residue.atom_index(atom_name)
                                atom_aliases = {"OE1": "OE", "OD1": "OD"}
                                if atom_name in atom_aliases:
                                    alias_name = atom_aliases[atom_name]
                                    if residue.has(alias_name):
                                        return residue.atom_index(alias_name)
                                return None

                            di_ai_idx = find_atom_with_alias(r1, di_ai)
                            di_aj_idx = find_atom_with_alias(r2, di_aj)
                            if di_ai_idx is not None and di_aj_idx is not None:
                                id0 = rosetta.core.id.AtomID(di_ai_idx, int(p1))
                                id3 = rosetta.core.id.AtomID(di_aj_idx, int(p2))
                                ref_deg = float(rule.get("dihedral_1_ref_deg") or 180.0)
                                is_planar = rule.get("dihedral_1_planar", False)
                                actual_deg = _calculate_dihedral_from_pose(pose, id0, id1, id2, id3)
                                if actual_deg is not None:
                                    # For planar dihedrals, check deviation from both ref_deg and ref_deg+180°
                                    if is_planar:
                                        diff_ref = abs(actual_deg - ref_deg)
                                        if diff_ref > 180:
                                            diff_ref = 360 - diff_ref
                                        ref_plus_180 = (ref_deg + 180.0) % 360.0
                                        diff_ref_180 = abs(actual_deg - ref_plus_180)
                                        if diff_ref_180 > 180:
                                            diff_ref_180 = 360 - diff_ref_180
                                        diff = min(diff_ref, diff_ref_180)
                                    else:
                                        diff = abs(actual_deg - ref_deg)
                                        if diff > 180:
                                            diff = 360 - diff

                                    status = "✓" if diff <= constraint_dihedral_sigma_deg else "✗"
                                    print(f"    [Dihedral Angle] {status} {di_ai}-{a1u}-{a2u}-{di_aj}: actual={actual_deg:.1f}°, ref={ref_deg:.1f}° (planar={is_planar}), diff={diff:.1f}° (sigma={constraint_dihedral_sigma_deg:.1f}°)", flush=True)
                except Exception as e:
                    print(f"  [Bond Geometry] Could not calculate bond geometry before relax: {e}", flush=True)
            else:
                print(f"  [Constraint Debug] WARNING: No constraints were added! Check link.csv rules and atom names.", flush=True)
        else:
            link_constraints_added = 0

        # ---------- Relax ----------
        if relax:
            from pyrosetta.rosetta.protocols.relax import FastRelax
            from pyrosetta import rosetta

            # Create FastRelax (default uses 5 cycles with MonomerRelax2019 script)
            relaxer = FastRelax()
            relaxer.set_scorefxn(scorefxn)

            # Set repeats to 5 (fixed)
            # Note: Some PyRosetta versions may not support set_repeats, so we wrap in try-except
            if link_constraints and constrain_in_relax:
                try:
                    relaxer.set_repeats(5)
                    print(f"  [Relax] Using FastRelax with constraints enabled (weight={constraint_weight}, repeats=5)", flush=True)
                except AttributeError:
                    # If set_repeats doesn't exist, use default (usually 5 cycles)
                    print(f"  [Relax] Using FastRelax with constraints enabled (weight={constraint_weight}, default repeats)", flush=True)

            # 若用户要求"只在采样时约束、relax 不约束"，则临时把约束权重置 0
            if link_constraints and not constrain_in_relax:
                scorefxn.set_weight(rosetta.core.scoring.atom_pair_constraint, 0.0)
                scorefxn.set_weight(rosetta.core.scoring.angle_constraint, 0.0)
                scorefxn.set_weight(rosetta.core.scoring.dihedral_constraint, 0.0)
                print(f"  [Relax] Constraints disabled during relax (constrain_in_relax=False)", flush=True)
            else:
                # Verify constraints are enabled during relax
                w_ap = float(scorefxn.get_weight(rosetta.core.scoring.atom_pair_constraint))
                w_ang = float(scorefxn.get_weight(rosetta.core.scoring.angle_constraint))
                w_dih = float(scorefxn.get_weight(rosetta.core.scoring.dihedral_constraint))
                print(f"  [Relax] Constraint weights during relax: atom_pair={w_ap}, angle={w_ang}, dihedral={w_dih}", flush=True)
                if w_dih == 0.0 and link_constraints:
                    print(f"  [Relax] WARNING: Dihedral constraint weight is 0! Constraints may not be optimized during relax.", flush=True)

            try:
                relaxer.apply(pose)
                print(f"  [Relax] FastRelax completed successfully", flush=True)
            except Exception as e:
                print(f"  [Relax] ERROR: FastRelax failed: {e}", flush=True)
                import traceback
                traceback.print_exc()
                # Don't fail completely, but warn that relax didn't work
                print(f"  [Relax] WARNING: Continuing without relax optimization", flush=True)

            # Verify constraint energies after relax
            if link_constraints and added_cst > 0:
                from pyrosetta import rosetta
                try:
                    scorefxn(pose)  # Score the pose to populate energy map
                    emap = pose.energies().total_energies()
                    w_ap = float(scorefxn.get_weight(rosetta.core.scoring.atom_pair_constraint))
                    w_ang = float(scorefxn.get_weight(rosetta.core.scoring.angle_constraint))
                    w_dih = float(scorefxn.get_weight(rosetta.core.scoring.dihedral_constraint))
                    e_ap = float(emap[rosetta.core.scoring.atom_pair_constraint])
                    e_ang = float(emap[rosetta.core.scoring.angle_constraint])
                    e_dih = float(emap[rosetta.core.scoring.dihedral_constraint])
                    e_cst_total = w_ap * e_ap + w_ang * e_ang + w_dih * e_dih
                    print(f"  [Constraint Debug] Constraint energies AFTER relax: E_atom_pair={e_ap:.3f}, E_angle={e_ang:.3f}, E_dihedral={e_dih:.3f}", flush=True)
                    print(f"  [Constraint Debug] Weighted constraint energy AFTER relax: {e_cst_total:.3f}", flush=True)
                    print(f"  [Constraint Debug] Constraint weights AFTER relax: atom_pair={w_ap}, angle={w_ang}, dihedral={w_dih}", flush=True)
                except Exception as e:
                    print(f"  [Constraint Debug] Could not calculate constraint energy after relax: {e}", flush=True)

                # Calculate and report actual bond distances, angles, and dihedral angles AFTER relax
                try:
                    from pyrosetta import rosetta
                    rules = _load_link_rules(link_csv_path)
                    print(f"  [Bond Geometry] Calculating actual bond distances, angles, and dihedral angles AFTER relax:", flush=True)
                    for (p1, a1, p2, a2, r1n3, r2n3) in link_specs:
                        rule, flipped = _best_link_rule(rules, r1n3, r2n3, a1, a2)
                        if rule is None:
                            continue
                        if flipped:
                            p1, a1, p2, a2, r1n3, r2n3 = p2, a2, p1, a1, r2n3, r1n3
                            rule, _ = _best_link_rule(rules, r1n3, r2n3, a1, a2)

                        r1 = pose.residue(int(p1))
                        r2 = pose.residue(int(p2))
                        a1u = a1.strip().upper()
                        a2u = a2.strip().upper()
                        if not r1.has(a1u) or not r2.has(a2u):
                            continue

                        id1 = rosetta.core.id.AtomID(r1.atom_index(a1u), int(p1))
                        id2 = rosetta.core.id.AtomID(r2.atom_index(a2u), int(p2))

                        # Calculate and print bond distance
                        actual_dist = _calculate_distance_from_pose(pose, id1, id2)
                        ref_dist = float(rule.get("avg_distance", 0.0))
                        dist_diff = abs(actual_dist - ref_dist)
                        dist_status = "✓" if dist_diff <= constraint_dist_sigma else "✗"
                        print(f"    [Bond Distance] {dist_status} {r1n3}({p1}).{a1u}-{r2n3}({p2}).{a2u}: actual={actual_dist:.3f} Å, ref={ref_dist:.3f} Å, diff={dist_diff:.3f} Å (sigma={constraint_dist_sigma:.3f})", flush=True)

                        # Calculate and print bond angles
                        ai_anchor = (rule.get("angle_i_anchor") or "").strip().upper()
                        aj_anchor = (rule.get("angle_j_anchor") or "").strip().upper()

                        def find_atom_with_alias(residue, atom_name):
                            atom_name = atom_name.strip().upper()
                            if residue.has(atom_name):
                                return residue.atom_index(atom_name)
                            atom_aliases = {"OE1": "OE", "OD1": "OD"}
                            if atom_name in atom_aliases:
                                alias_name = atom_aliases[atom_name]
                                if residue.has(alias_name):
                                    return residue.atom_index(alias_name)
                            return None

                        if ai_anchor:
                            ai_idx = find_atom_with_alias(r1, ai_anchor)
                            if ai_idx is not None:
                                id0_angle = rosetta.core.id.AtomID(ai_idx, int(p1))
                                actual_angle_i = _calculate_angle_from_pose(pose, id0_angle, id1, id2)
                                if actual_angle_i is not None:
                                    ref_angle_i_deg = float(rule.get("angle_i_ref_deg") or 120.0)
                                    angle_i_diff = abs(actual_angle_i - ref_angle_i_deg)
                                    angle_i_status = "✓" if angle_i_diff <= constraint_angle_sigma_deg else "✗"
                                    print(f"    [Bond Angle 1] {angle_i_status} {ai_anchor}-{a1u}-{a2u}: actual={actual_angle_i:.1f}°, ref={ref_angle_i_deg:.1f}°, diff={angle_i_diff:.1f}° (sigma={constraint_angle_sigma_deg:.1f}°)", flush=True)

                        if aj_anchor:
                            aj_idx = find_atom_with_alias(r2, aj_anchor)
                            if aj_idx is not None:
                                id3_angle = rosetta.core.id.AtomID(aj_idx, int(p2))
                                actual_angle_j = _calculate_angle_from_pose(pose, id1, id2, id3_angle)
                                if actual_angle_j is not None:
                                    ref_angle_j_deg = float(rule.get("angle_j_ref_deg") or 120.0)
                                    angle_j_diff = abs(actual_angle_j - ref_angle_j_deg)
                                    angle_j_status = "✓" if angle_j_diff <= constraint_angle_sigma_deg else "✗"
                                    print(f"    [Bond Angle 2] {angle_j_status} {a1u}-{a2u}-{aj_anchor}: actual={actual_angle_j:.1f}°, ref={ref_angle_j_deg:.1f}°, diff={angle_j_diff:.1f}° (sigma={constraint_angle_sigma_deg:.1f}°)", flush=True)

                        # Check dihedral 1
                        di_ai = (rule.get("dihedral_1_anchor_i") or "").strip().upper()
                        di_aj = (rule.get("dihedral_1_anchor_j") or "").strip().upper()
                        if di_ai and di_aj:
                            di_ai_idx = find_atom_with_alias(r1, di_ai)
                            di_aj_idx = find_atom_with_alias(r2, di_aj)
                            if di_ai_idx is not None and di_aj_idx is not None:
                                # Get actual atom names (may differ from rule if alias was used)
                                actual_di_ai = r1.atom_name(di_ai_idx).strip()
                                actual_di_aj = r2.atom_name(di_aj_idx).strip()
                                id0 = rosetta.core.id.AtomID(di_ai_idx, int(p1))
                                id3 = rosetta.core.id.AtomID(di_aj_idx, int(p2))
                                ref_deg = float(rule.get("dihedral_1_ref_deg") or 180.0)
                                is_planar = rule.get("dihedral_1_planar", False)
                                actual_deg = _calculate_dihedral_from_pose(pose, id0, id1, id2, id3)
                                if actual_deg is not None:
                                    # For planar dihedrals, check deviation from both ref_deg and ref_deg+180°
                                    if is_planar:
                                        diff_ref = abs(actual_deg - ref_deg)
                                        if diff_ref > 180:
                                            diff_ref = 360 - diff_ref
                                        ref_plus_180 = (ref_deg + 180.0) % 360.0
                                        diff_ref_180 = abs(actual_deg - ref_plus_180)
                                        if diff_ref_180 > 180:
                                            diff_ref_180 = 360 - diff_ref_180
                                        diff = min(diff_ref, diff_ref_180)
                                    else:
                                        diff = abs(actual_deg - ref_deg)
                                        if diff > 180:
                                            diff = 360 - diff
                                    status = "✓" if diff <= constraint_dihedral_sigma_deg else "✗"
                                    # Show actual atom names used
                                    alias_note = f" (rule: {di_ai})" if actual_di_ai != di_ai else ""
                                    print(f"    [Dihedral Angle] {status} {actual_di_ai}{alias_note}-{a1u}-{a2u}-{actual_di_aj}: actual={actual_deg:.1f}°, ref={ref_deg:.1f}° (planar={is_planar}), diff={diff:.1f}° (sigma={constraint_dihedral_sigma_deg:.1f}°)", flush=True)
                except Exception as e:
                    print(f"  [Bond Geometry] Could not calculate bond geometry after relax: {e}", flush=True)

            # relax 后恢复约束权重（供后续 PNear 使用）
            if link_constraints and not constrain_in_relax:
                from pyrosetta import rosetta
                scorefxn.set_weight(rosetta.core.scoring.atom_pair_constraint, float(constraint_weight))
                scorefxn.set_weight(rosetta.core.scoring.angle_constraint, float(constraint_weight))
                scorefxn.set_weight(rosetta.core.scoring.dihedral_constraint, float(constraint_weight))

        # ---------- Post-relax geometry sanity check for crosslinks ----------
        crosslink_geom = {}
        if link_specs:
            crosslink_geom = _measure_link_geometry(pose, link_specs, link_csv_path=link_csv_path)

        # ---------- Optional: save relaxed structure ----------
        if save_relaxed_pdb:
            out_dir = relaxed_pdb_dir
            if out_dir is None:
                # default: <output_dir>/energy_results/relaxed_structures
                if output_dir is not None:
                    out_dir = os.path.join(str(output_dir), "energy_results", "relaxed_structures")
                else:
                    out_dir = os.path.join(os.path.dirname(os.path.abspath(pdb_path)), "_relaxed_structures")
            os.makedirs(out_dir, exist_ok=True)
            out_pdb = os.path.join(out_dir, f"{pdb_name}_relaxed.pdb")
            with _atomic_relaxed_output(out_pdb) as out_pdb:
                pose.dump_pdb(out_pdb)
                # Preserve LINK records so external viewers know about covalent links.
                _inject_link_records_into_pdb(pdb_path, out_pdb)
                # If user requested head-tail constraint/bond, also add a synthetic LINK line for visualization.
                if auto_head_tail_constraint or auto_head_tail_bond:
                    try:
                        # append head-tail LINKs (only if chemically bonded)
                        ht_lines = []
                        for (pC, aC, pN, aN, rC, rN, ch, seqC, seqN) in _iter_head_tail_candidates_from_pose(pose):
                            resC_obj = pose.residue(int(pC))
                            resN_obj = pose.residue(int(pN))
                            # Only add LINK record if the residues are actually bonded in the pose
                            if resC_obj.is_bonded(resN_obj):
                                d = float((resC_obj.xyz("C") - resN_obj.xyz("N")).norm())
                                ht_lines.append(_format_pdb_link_line("C", rC, ch, int(seqC), "N", rN, ch, int(seqN), dist=d))
                        if ht_lines:
                            with open(out_pdb, "r") as f:
                                lines = [ln.rstrip("\n") for ln in f]
                            # insert after headers
                            insert_idx = 0
                            for idx, ln in enumerate(lines[:50]):
                                if ln.startswith(("HEADER", "TITLE", "REMARK", "EXPDTA", "CRYST1", "MODEL")):
                                    insert_idx = idx + 1
                            lines = lines[:insert_idx] + ht_lines + lines[insert_idx:]
                            with open(out_pdb, "w") as f:
                                f.write("\n".join(lines) + "\n")
                    except Exception:
                        pass

        # ---------- 能量计算 ----------
        total_energy = scorefxn(pose)
        num_chains = pose.num_chains()

        binding_energy = 0.0
        E_protein = total_energy
        E_ligand = 0.0

        # 可选：结合能计算用「去掉链间 link 几何约束」的 pose 副本（不改化学拓扑；PDB 二硫/异肽等仍保留）
        # 仅当 relax 前确实通过 add_link_constraints_from_rules 加过约束时才做：否则清空+重加会捏造原 pose 不存在的能量项
        binding_pose = pose
        binding_excludes_interchain = False
        n_interchain_link_specs = 0
        if (
            exclude_interchain_covalent_from_binding
            and num_chains >= 2
            and link_specs
            and int(link_constraints_added) > 0
        ):
            inter_specs = [s for s in link_specs if _link_spec_is_interchain(pose, s)]
            if inter_specs:
                intra_specs = [s for s in link_specs if not _link_spec_is_interchain(pose, s)]
                try:
                    binding_pose = pose.clone()
                    _pose_clear_all_constraints(binding_pose)
                    if intra_specs:
                        add_link_constraints_from_rules(
                            binding_pose,
                            intra_specs,
                            link_csv_path=link_csv_path,
                            dist_sigma=constraint_dist_sigma,
                            angle_sigma_deg=constraint_angle_sigma_deg,
                            dihedral_sigma_deg=constraint_dihedral_sigma_deg,
                        )
                    binding_excludes_interchain = True
                    n_interchain_link_specs = len(inter_specs)
                    print(
                        f"  [Binding] exclude_interchain_covalent_from_binding: "
                        f"{len(inter_specs)} inter-chain link spec(s) dropped, "
                        f"{len(intra_specs)} intra-chain spec(s) on binding pose clone.",
                        flush=True,
                    )
                except Exception as e:
                    print(f"  [Warning] Failed to build binding pose without inter-chain constraints: {e}", flush=True)
                    binding_pose = pose
                    binding_excludes_interchain = False
                    n_interchain_link_specs = 0

        if num_chains >= 2:
            # 获取链ID列表
            chain_ids = []
            try:
                if pose.pdb_info():
                    for chain_num in range(1, num_chains + 1):
                        chain_start = pose.chain_begin(chain_num)
                        c_id = pose.pdb_info().chain(chain_start)
                        if c_id not in chain_ids: chain_ids.append(c_id)
                else:
                    chain_ids = [chr(64 + i) for i in range(1, num_chains + 1)]
            except:
                chain_ids = [chr(64 + i) for i in range(1, num_chains + 1)]

            # 计算结合能（在 binding_pose 上：可与 total_energy 使用的 pose 不同）
            if len(chain_ids) >= 2:
                # 构造 Interface 配置 (e.g., A_B)
                interface_config = f"{chain_ids[0]}_{''.join(chain_ids[1:])}"
                try:
                    interface_analyzer = InterfaceAnalyzerMover(interface_config, False, scorefxn)
                    interface_analyzer.set_pack_rounds(1)
                    interface_analyzer.set_pack_input(True)
                    interface_analyzer.set_compute_packstat(False)
                    interface_analyzer.set_pack_separated(True)
                    interface_analyzer.apply(binding_pose)
                    binding_energy = interface_analyzer.get_interface_dG()
                except Exception as e:
                    print(f"  [Warning] InterfaceAnalyzerMover 失败 ({e})，使用传统方法", flush=True)
                    # 传统方法后备
                    p_pose = binding_pose.split_by_chain(1)
                    l_pose = binding_pose.split_by_chain(2)
                    total_bind = scorefxn(binding_pose)
                    binding_energy = total_bind - (scorefxn(p_pose) + scorefxn(l_pose))
            else:
                p_pose = binding_pose.split_by_chain(1)
                l_pose = binding_pose.split_by_chain(2)
                total_bind = scorefxn(binding_pose)
                binding_energy = total_bind - (scorefxn(p_pose) + scorefxn(l_pose))

        # ---------- 计算目标 chain 单独的能量（稳定性指标）----------
        # 注意：如果 extract_dslf_fa13=True，将从单独提取的 chain 中提取，而不是从复合物中提取
        # 这样更一致，因为二硫键是目标 chain 内部的键，应该反映该 chain 自身的稳定性
        target_chain_energy = None
        target_chain_energy_per_residue = None
        target_chain_num_residues = None
        dslf_fa13 = None  # 初始化，将从目标 chain 中提取（如果启用）
        target_chain_packstat = None  # 目标 chain 的 PackStat（如果启用）
        if target_chain_id is not None:
            try:
                # 获取所有 chain 的 ID
                chain_ids = []
                if pose.pdb_info():
                    for chain_num in range(1, num_chains + 1):
                        chain_start = pose.chain_begin(chain_num)
                        c_id = pose.pdb_info().chain(chain_start)
                        if c_id not in chain_ids:
                            chain_ids.append(c_id)
                else:
                    chain_ids = [chr(64 + i) for i in range(1, num_chains + 1)]

                # 找到目标 chain 的索引
                target_chain_idx = None
                for idx, c_id in enumerate(chain_ids):
                    if c_id == target_chain_id:
                        target_chain_idx = idx + 1  # chain number is 1-based
                        break

                if target_chain_idx is not None:
                    # 提取目标 chain
                    target_pose = pose.split_by_chain(target_chain_idx)

                    # 获取目标 chain 的残基范围（在原始 pose 中的索引）
                    chain_start = pose.chain_begin(target_chain_idx)
                    chain_end = pose.chain_end(target_chain_idx)
                    target_chain_residue_range = set(range(chain_start, chain_end + 1))

                    # 如果之前进行了 relax，也需要对单独 chain 进行 relax
                    # 这样可以得到该 chain 在孤立状态下的最优能量
                    if relax:
                        # 创建新的 scorefxn 用于单独 chain（避免影响原始 scorefxn）
                        # 但是要复制原始 scorefxn 的权重配置，确保一致性
                        target_scorefxn = scorefxn.clone()

                        # 过滤 link_specs，只保留属于目标 chain 的约束
                        target_link_specs = []
                        if link_constraints and link_specs:
                            for (p1, a1, p2, a2, r1, r2) in link_specs:
                                # 检查两个残基是否都在目标 chain 中
                                if int(p1) in target_chain_residue_range and int(p2) in target_chain_residue_range:
                                    # 映射到新的 pose 中的残基索引（split_by_chain 后索引从1开始）
                                    new_p1 = int(p1) - chain_start + 1
                                    new_p2 = int(p2) - chain_start + 1
                                    target_link_specs.append((new_p1, a1, new_p2, a2, r1, r2))

                        # 如果启用 auto_head_tail_constraint，也检查单独 chain 的头尾环
                        if auto_head_tail_constraint:
                            try:
                                for (pC, aC, pN, aN, rC, rN, ch, seqC, seqN) in _iter_head_tail_candidates_from_pose(target_pose):
                                    # 对于单独提取的 chain，所有残基都应该属于该 chain
                                    target_link_specs.append((int(pC), aC, int(pN), aN, rC, rN))
                            except Exception as e:
                                print(f"  [Warning] Failed to detect head-tail candidates for target chain: {e}", flush=True)

                        # 应用约束到单独 chain（如果启用）
                        if link_constraints and target_link_specs:
                            try:
                                add_link_constraints_from_rules(
                                    target_pose,
                                    target_link_specs,
                                    link_csv_path=link_csv_path,
                                    dist_sigma=constraint_dist_sigma,
                                    angle_sigma_deg=constraint_angle_sigma_deg,
                                    dihedral_sigma_deg=constraint_dihedral_sigma_deg,
                                )
                                from pyrosetta import rosetta
                                if constrain_in_relax:
                                    target_scorefxn.set_weight(rosetta.core.scoring.atom_pair_constraint, float(constraint_weight))
                                    target_scorefxn.set_weight(rosetta.core.scoring.angle_constraint, float(constraint_weight))
                                    target_scorefxn.set_weight(rosetta.core.scoring.dihedral_constraint, float(constraint_weight))
                            except Exception as e:
                                print(f"  [Warning] Failed to apply constraints to target chain: {e}", flush=True)

                        # 对单独 chain 进行 relax
                        try:
                            from pyrosetta.rosetta.protocols.relax import FastRelax
                            target_relaxer = FastRelax()
                            target_relaxer.set_scorefxn(target_scorefxn)
                            target_relaxer.apply(target_pose)
                            print(f"  [Info] Relaxed target chain {target_chain_id} separately", flush=True)
                        except Exception as e:
                            print(f"  [Warning] Failed to relax target chain separately: {e}", flush=True)

                    # 计算该 chain 单独的能量（使用原始 scorefxn 或 target_scorefxn）
                    if relax:
                        target_chain_energy = target_scorefxn(target_pose)
                        # 使用 target_scorefxn 计算能量后，才能获取 energies()
                        target_pose_energies = target_pose.energies()
                    else:
                        target_chain_energy = scorefxn(target_pose)
                        # 使用 scorefxn 计算能量后，才能获取 energies()
                        target_pose_energies = target_pose.energies()

                    # 从单独提取的 chain 中提取二硫键能量（如果启用）
                    # 这样更一致，因为二硫键是目标 chain 内部的键，应该反映该 chain 自身的稳定性
                    dslf_fa13 = None
                    if extract_dslf_fa13:
                        try:
                            from pyrosetta import rosetta
                            emap = target_pose_energies.total_energies()
                            dslf_fa13 = float(emap[rosetta.core.scoring.dslf_fa13])
                            print(f"  [Info] Extracted dslf_fa13 from target chain {target_chain_id}: {dslf_fa13:.3f}", flush=True)
                        except Exception as e:
                            print(f"  [Warning] 无法从目标 chain {target_chain_id} 提取 dslf_fa13: {e}", flush=True)
                            dslf_fa13 = None

                    # 获取残基数量（只计算标准氨基酸残基）
                    target_chain_num_residues = target_pose.total_residue()
                    # 计算能量/残基数（每残基能量，更有说服力）
                    if target_chain_num_residues > 0:
                        target_chain_energy_per_residue = target_chain_energy / target_chain_num_residues
                        print(f"  [Info] Target chain {target_chain_id}: energy={target_chain_energy:.2f}, residues={target_chain_num_residues}, energy/residue={target_chain_energy_per_residue:.3f}", flush=True)
                    else:
                        print(f"  [Warning] Target chain {target_chain_id} has 0 residues, cannot calculate energy per residue", flush=True)
                    # 对目标 chain 计算 PackStat（堆积质量，越高越好）
                    if extract_packstat:
                        try:
                            target_chain_packstat = float(_packstat.compute_packing_score(target_pose, oversample=100))
                            print(f"  [Info] Packstat for target chain {target_chain_id}: {target_chain_packstat:.4f}", flush=True)
                        except Exception as e:
                            print(f"  [Warning] 无法计算目标 chain {target_chain_id} 的 Packstat: {e}", flush=True)
                            target_chain_packstat = None
                else:
                    print(f"  [Warning] Target chain {target_chain_id} not found in structure", flush=True)
            except Exception as e:
                print(f"  [Warning] 无法计算目标 chain {target_chain_id} 的能量: {e}", flush=True)
                target_chain_energy = None
                target_chain_energy_per_residue = None
                target_chain_num_residues = None
                target_chain_packstat = None
                # 如果提取失败，dslf_fa13 保持为 None（已在前面初始化）

        # 如果 extract_dslf_fa13=True 但没有指定 target_chain_id，给出警告
        if extract_dslf_fa13 and target_chain_id is None:
            print(f"  [Warning] extract_dslf_fa13=True 但未指定 target_chain_id，无法提取二硫键能量", flush=True)
            dslf_fa13 = None
        # 如果 extract_packstat=True 但没有指定 target_chain_id，给出警告
        if extract_packstat and target_chain_id is None:
            print(f"  [Warning] extract_packstat=True 但未指定 target_chain_id，无法计算 PackStat", flush=True)
            target_chain_packstat = None

        # ---------- 链间二硫键能量（可选） ----------
        interchain_disulfide_energy = None
        interchain_disulfide_n = 0
        if extract_interchain_dslf_energy:
            try:
                inter_pairs = list(_iter_interchain_disulfides_in_pose(pose))
                interchain_disulfide_n = int(len(inter_pairs))
                if interchain_disulfide_n == 0:
                    interchain_disulfide_energy = float(interchain_dslf_missing_penalty)
                    print(
                        f"  [Info] No inter-chain disulfide detected; "
                        f"Interchain_Disulfide_Energy set to penalty={interchain_disulfide_energy:.3f}",
                        flush=True,
                    )
                else:
                    from pyrosetta import rosetta
                    # Ensure energies are up-to-date for per-residue extraction.
                    scorefxn(pose)
                    pose_energies = pose.energies()
                    inter_residues = set()
                    for i, j in inter_pairs:
                        inter_residues.add(int(i))
                        inter_residues.add(int(j))
                    dslf_vals = []
                    for resi in sorted(inter_residues):
                        emap_i = pose_energies.residue_total_energies(int(resi))
                        dslf_vals.append(float(emap_i[rosetta.core.scoring.dslf_fa13]))
                    interchain_disulfide_energy = float(np.sum(np.asarray(dslf_vals, dtype=float)))
                    print(
                        f"  [Info] Inter-chain disulfides={interchain_disulfide_n}, "
                        f"Interchain_Disulfide_Energy={interchain_disulfide_energy:.3f}",
                        flush=True,
                    )
            except Exception as e:
                print(f"  [Warning] 链间二硫键能量提取失败: {e}", flush=True)
                interchain_disulfide_energy = None
                interchain_disulfide_n = 0

        # ---------- 提取成键侧链残基的 fa_dun 能量 ----------
        fa_dun_stats = None
        if extract_fa_dun:
            try:
                from pyrosetta import rosetta
                # 收集所有侧链参与共价键的残基索引
                # 只统计那些侧链原子参与成键的残基（例如 GLU 的 OE1/OE2, LYS 的 NZ, SER/THR/TYR 的 OG/OG1/OH, CYS 的 SG）
                sidechain_bonded_residues = set()
                if link_specs:
                    for (p1, a1, p2, a2, r1, r2) in link_specs:
                        try:
                            res1 = pose.residue(int(p1))
                            res2 = pose.residue(int(p2))

                            # --- 修改开始：使用 atom_is_backbone 取反来判断侧链 ---
                            # 检查第一个残基的成键原子是否是侧链原子
                            if res1.has(a1):
                                atom_idx1 = res1.atom_index(a1)
                                # 如果不是骨架原子，那就是侧链原子
                                if not res1.atom_is_backbone(atom_idx1):
                                    sidechain_bonded_residues.add(int(p1))

                            # 检查第二个残基的成键原子是否是侧链原子
                            if res2.has(a2):
                                atom_idx2 = res2.atom_index(a2)
                                # 如果不是骨架原子，那就是侧链原子
                                if not res2.atom_is_backbone(atom_idx2):
                                    sidechain_bonded_residues.add(int(p2))
                            # --- 修改结束 ---
                        except Exception as e:
                            # 如果无法检查，跳过这个键
                            print(f"  [Warning] 无法检查键 ({p1}:{a1}-{p2}:{a2}) 的侧链状态: {e}", flush=True)
                            continue

                if sidechain_bonded_residues:
                    # 确保能量已计算
                    scorefxn(pose)
                    pose_energies = pose.energies()

                    # 提取每个成键侧链残基的 fa_dun 值
                    fa_dun_values = []
                    fa_dun_by_residue = {}
                    for res_idx in sorted(sidechain_bonded_residues):
                        try:
                            res_energies = pose_energies.residue_total_energies(res_idx)
                            fa_dun_val = float(res_energies[rosetta.core.scoring.fa_dun])
                            fa_dun_values.append(fa_dun_val)
                            res_name = pose.residue(res_idx).name3()
                            fa_dun_by_residue[f"{res_name}{res_idx}"] = fa_dun_val
                        except Exception as e:
                            print(f"  [Warning] 无法提取残基 {res_idx} 的 fa_dun: {e}", flush=True)
                            continue

                    if fa_dun_values:
                        fa_dun_array = np.array(fa_dun_values)
                        fa_dun_stats = {
                            "fa_dun_total": float(np.sum(fa_dun_array)),
                            "fa_dun_mean": float(np.mean(fa_dun_array)),
                            "fa_dun_max": float(np.max(fa_dun_array)),
                            "fa_dun_min": float(np.min(fa_dun_array)),
                            "fa_dun_std": float(np.std(fa_dun_array)),
                            "fa_dun_n_residues": int(len(fa_dun_values)),
                            "fa_dun_by_residue": fa_dun_by_residue,
                        }
                        print(f"  [Info] fa_dun stats for {len(fa_dun_values)} sidechain-bonded residues: total={fa_dun_stats['fa_dun_total']:.3f}, mean={fa_dun_stats['fa_dun_mean']:.3f}, max={fa_dun_stats['fa_dun_max']:.3f}", flush=True)
                    else:
                        print(f"  [Warning] 未找到任何成键侧链残基的 fa_dun 值", flush=True)
                else:
                    print(f"  [Warning] 未检测到任何侧链参与的共价键，无法提取 fa_dun", flush=True)
            except Exception as e:
                print(f"  [Warning] 提取 fa_dun 失败: {e}", flush=True)
                fa_dun_stats = None

        # ---------- 计算氢键和回转半径 ----------
        hbond_info = calculate_hydrogen_bonds(pose, target_chain_id=target_chain_id)
        rg_calpha = calculate_rg_calpha(pose, target_chain_id=target_chain_id)

        elapsed = time.time() - start_time
        print(f" [{pdb_name}] 完成 | Relax={relax} | Total={total_energy:.2f} | dG={binding_energy:.2f}", end="", flush=True)
        if dslf_fa13 is not None:
            print(f" | dslf_fa13={dslf_fa13:.3f}", end="", flush=True)
        if interchain_disulfide_energy is not None:
            print(
                f" | Interchain_Disulfide_Energy={interchain_disulfide_energy:.3f}"
                f" (n={interchain_disulfide_n})",
                end="",
                flush=True,
            )
        if fa_dun_stats is not None:
            print(f" | fa_dun_total={fa_dun_stats['fa_dun_total']:.3f} (n={fa_dun_stats['fa_dun_n_residues']})", end="", flush=True)
        if target_chain_energy is not None:
            print(f" | target_chain_Energy={target_chain_energy:.2f}", end="", flush=True)
        if target_chain_energy_per_residue is not None:
            print(f" | target_chain_Energy_per_Res={target_chain_energy_per_residue:.3f}", end="", flush=True)
        if hbond_info['total'] > 0:
            print(f" | H-bonds: inter={hbond_info['inter_chain']}, intra={hbond_info['intra_target_chain']}, total={hbond_info['total']}", end="", flush=True)
        if rg_calpha is not None:
            print(f" | Rg_Calpha={rg_calpha:.2f}Å", end="", flush=True)
        if target_chain_packstat is not None:
            print(f" | Packstat={target_chain_packstat:.4f}", end="", flush=True)
        print(f" | Time={elapsed:.2f}s", flush=True)

        out = {
            "PDB": pdb_name,
            "Binding_Energy": binding_energy,
            "Total_Energy": total_energy,
            "Has_Ligand": num_chains >= 2,
            "Relaxed": relax,
            "Time_sec": round(elapsed, 2),
            "Binding_Energy_excludes_interchain_covalent": bool(binding_excludes_interchain),
            "Interchain_link_specs_n": int(n_interchain_link_specs),
        }
        # 添加二硫键评分（如果提取）
        if dslf_fa13 is not None:
            out["dslf_fa13"] = dslf_fa13
        if interchain_disulfide_energy is not None:
            out["Interchain_Disulfide_Energy"] = interchain_disulfide_energy
            out["Interchain_Disulfide_n"] = int(interchain_disulfide_n)
        # 添加成键残基的 fa_dun 统计（如果提取）
        if fa_dun_stats is not None:
            out["fa_dun_total"] = fa_dun_stats["fa_dun_total"]
            out["fa_dun_mean"] = fa_dun_stats["fa_dun_mean"]
            out["fa_dun_max"] = fa_dun_stats["fa_dun_max"]
            out["fa_dun_min"] = fa_dun_stats["fa_dun_min"]
            out["fa_dun_std"] = fa_dun_stats["fa_dun_std"]
            out["fa_dun_n_residues"] = fa_dun_stats["fa_dun_n_residues"]
        # 添加目标 chain 单独的能量（如果计算）
        if target_chain_energy is not None:
            out["target_chain_Energy"] = target_chain_energy
        # 添加目标 chain 能量/残基数（如果计算，更有说服力）
        if target_chain_energy_per_residue is not None:
            out["target_chain_Energy_per_Res"] = target_chain_energy_per_residue
        if target_chain_num_residues is not None:
            out["target_chain_Num_Residues"] = target_chain_num_residues
        # 添加氢键统计
        out["Hydrogen_Bonds_Inter_Chain"] = hbond_info['inter_chain']
        out["Hydrogen_Bonds_Intra_Target_Chain"] = hbond_info['intra_target_chain']
        out["Hydrogen_Bonds_Total"] = hbond_info['total']
        # 添加C-alpha回转半径
        if rg_calpha is not None:
            out["Rg_Calpha"] = rg_calpha
        # 添加目标 chain 的 PackStat（堆积质量，越高越好）
        if target_chain_packstat is not None:
            out["Packstat"] = target_chain_packstat
        # debugging / validation fields
        out["Crosslink_constraints_added"] = int(link_constraints_added)
        if link_specs:
            out["Crosslink_specs_n"] = int(len(link_specs))
        out.update(crosslink_geom)
        if compute_pnear:
            try:
                # PNear sampling may run on ligand-only pose; optionally remove constraints for sampling.
                if link_constraints and not constrain_in_pnear:
                    from pyrosetta import rosetta
                    scorefxn.set_weight(rosetta.core.scoring.atom_pair_constraint, 0.0)
                    scorefxn.set_weight(rosetta.core.scoring.angle_constraint, 0.0)
                    scorefxn.set_weight(rosetta.core.scoring.dihedral_constraint, 0.0)
                pnear_res = estimate_pnear(
                    pose=pose,
                    scorefxn=scorefxn,
                    ligand_chain_letter=pnear_chain,
                    n_decoys=pnear_n,
                    kT=pnear_kT,
                    rmsd_lambda=pnear_lambda,
                    method=pnear_method,
                    state=pnear_state,
                    sampler=pnear_sampler,
                    link_constraints=(link_constraints and constrain_in_pnear),
                    link_csv_path=link_csv_path,
                    constraint_weight=constraint_weight,
                    constraint_dist_sigma=constraint_dist_sigma,
                    constraint_angle_sigma_deg=constraint_angle_sigma_deg,
                    constraint_dihedral_sigma_deg=constraint_dihedral_sigma_deg,
                    # unbound 采样时也可对“头尾 C-N”强制加约束（没有显式 crosslink 也能锁住）
                    # 这里复用 auto_head_tail_constraint 的语义（在 estimate_pnear 内部实现为对 base pose 加 spec）
                    auto_head_tail_constraint=auto_head_tail_constraint,
                    debug_constraints=bool(pnear_debug_constraints),
                    debug_first_n=int(pnear_debug_first_n),
                )
                out.update(pnear_res)
                if link_constraints and not constrain_in_pnear:
                    from pyrosetta import rosetta
                    scorefxn.set_weight(rosetta.core.scoring.atom_pair_constraint, float(constraint_weight))
                    scorefxn.set_weight(rosetta.core.scoring.angle_constraint, float(constraint_weight))
                    scorefxn.set_weight(rosetta.core.scoring.dihedral_constraint, float(constraint_weight))
            except Exception as e:
                out.update({
                    "PNear": float("nan"),
                    "PNear_error": str(e),
                    "PNear_n": int(pnear_n),
                    "PNear_kT": float(pnear_kT),
                    "PNear_lambda": float(pnear_lambda),
                    "PNear_chain": pnear_chain,
                    "PNear_method": pnear_method,
                    "PNear_state": pnear_state,
                    "PNear_sampler": pnear_sampler,
                })

        return out

    except Exception as e:
        elapsed = time.time() - start_time
        print(f" [{pdb_name}] 计算出错: {e} (耗时 {elapsed:.2f}s)")
        return {"PDB": pdb_name, "Error": str(e), "Time_sec": round(elapsed, 2)}


def batch_energy(
    pdb_folder,
    output_dir="results",
    num_workers=4,
    relax=True,
    save_results=False,
    compute_pnear: bool = True,     # 是否计算 PNear
    pnear_n: int = 50,               # PNear: 采样 decoy 数量
    pnear_kT: float = 1.0,           # PNear: Boltzmann 权重 kT
    pnear_lambda: float = 1.0,       # PNear: “near” 的 RMSD 尺度 λ（Å）
    pnear_chain: str = "A",          # 复合物：环肽配体链（PDB chain letter），你默认是 A
    pnear_method: str = "fastrelax", # quick 采样内部用：fastrelax 或 min
    pnear_state: str = "unbound",    # 推荐用于构象熵损失：unbound=ligand-only
    pnear_sampler: str = "crankshaft", # 默认改成 crankshaft：对内酯/异肽/二硫等“任意共价交联环”更稳
    # ===== Crosslink constraints (link.csv) =====
    link_constraints: bool = False,
    link_csv_path: str | None = None,
    constraint_weight: float = 1.0,
    constraint_dist_sigma: float = 0.15,
    constraint_angle_sigma_deg: float = 15.0,
    constraint_dihedral_sigma_deg: float = 10.0,
    constrain_in_relax: bool = True,
    constrain_in_pnear: bool = True,
    auto_head_tail_constraint: bool = False,
    auto_head_tail_bond: bool = False,
    pnear_debug_constraints: bool = False,
    pnear_debug_first_n: int = 3,
    # ===== Energy component extraction =====
    extract_dslf_fa13: bool = False,        # 是否提取二硫键评分 (dslf_fa13)
    extract_interchain_dslf_energy: bool = False,  # 是否提取链间二硫键能量（若不存在可返回惩罚值）
    interchain_dslf_missing_penalty: float = 1e6,  # 无链间二硫键时返回的大惩罚值
    extract_fa_dun: bool = False,           # 是否提取成键残基的 Dunbrack rotamer 能量 (fa_dun)
    extract_packstat: bool = False,         # 是否对目标 chain 计算 PyRosetta PackStat（堆积质量，越高越好）
    target_chain_id: str | None = None,     # 目标 chain ID，用于计算该 chain 单独的能量（稳定性指标）
    exclude_interchain_covalent_from_binding: bool = False,
    # ===== Output =====
    save_relaxed_pdb: bool = False,
    relaxed_pdb_dir: str | None = None,
    resume_from_relaxed: bool = False,
    checkpoint_path: str | None = None,
    checkpoint_interval: int = 50,
):
    """
    批量计算入口

    PNear sampler 含义（用于环肽采样生成 decoys）：
    - auto:
        - 若检测到头尾环（N-terminus <-> C-terminus 的 backbone polymeric cyclization）=> 用 genkic
        - 否则（内酯/异肽键/二硫等 sidechain 或 crosslink 闭环）=> 用 crankshaft
    - crankshaft:
        - 使用 cyclic_peptide.CrankshaftFlipMover 做 backbone 翻转扰动 + 最小化
        - 优点：不需要“环闭合求解”，对任意共价交联的环肽更通用（推荐用于 link.csv 的大多数情况）
    - genkic:
        - GeneralizedKIC（广义运动学闭合），更适合“头尾环”的 backbone 闭合采样
        - 对内酯/异肽/二硫等非头尾环交联：需要更复杂的 anchor/fold-tree，当前为实验能力
    - quick:
        - SmallMover + Min/（可选 FastRelax），快速基线；不破坏共价键，但环肽采样效率通常较低
    """
    # 全局初始化一次 PyRosetta（加载本 repo 的自定义 residue types）
    _init_pyrosetta_once()

    output_dir_energy = os.path.join(output_dir, "energy_results")
    os.makedirs(output_dir_energy, exist_ok=True)
    if save_relaxed_pdb and relaxed_pdb_dir is None:
        relaxed_pdb_dir = os.path.join(output_dir_energy, "relaxed_structures")
        os.makedirs(relaxed_pdb_dir, exist_ok=True)

    pdb_files = _collect_pdb_like_files(pdb_folder, output_dir)
    if not pdb_files:
        print("未找到任何 PDB 文件！")
        return pd.DataFrame()

    def _pdb_base_name(value):
        return os.path.splitext(os.path.basename(str(value)))[0].replace("_relaxed", "")

    def _write_checkpoint(df):
        if not checkpoint_path:
            return
        checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_path))
        os.makedirs(checkpoint_dir, exist_ok=True)
        temporary_path = f"{checkpoint_path}.tmp.{os.getpid()}"
        df.to_csv(temporary_path, index=False)
        os.replace(temporary_path, checkpoint_path)

    existing_df = pd.DataFrame()
    completed_pdbs = set()
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            existing_df = pd.read_csv(checkpoint_path)
            if "PDB" in existing_df.columns:
                for row in existing_df.to_dict('records'):
                    if pd.isna(row['PDB']):
                        continue
                    name = _pdb_base_name(row['PDB'])
                    artifact = os.path.join(relaxed_pdb_dir, f'{name}_relaxed.pdb') if save_relaxed_pdb else None
                    if energy_record_complete(row, artifact):
                        completed_pdbs.add(name)
            print(
                f"Loaded {len(completed_pdbs)} completed energy rows from checkpoint: {checkpoint_path}",
                flush=True,
            )
        except Exception as error:
            print(f"Warning: Could not read energy checkpoint {checkpoint_path}: {error}", flush=True)
            existing_df = pd.DataFrame()

    existing_relaxed = {}
    if resume_from_relaxed and relaxed_pdb_dir and os.path.isdir(relaxed_pdb_dir):
        existing_relaxed = {
            _pdb_base_name(path): path
            for path in glob.glob(os.path.join(relaxed_pdb_dir, "*_relaxed.pdb"))
            if os.path.getsize(path) > 0
        }

    print(f"共检测到 {len(pdb_files)} 个结构，将使用 {num_workers} 个进程...\n")

    # 匹配 bond files
    pdb_to_bond = {}
    for pdb in pdb_files:
        d = os.path.dirname(pdb)
        base = os.path.splitext(os.path.basename(pdb))[0]
        candidates = [
            os.path.join(d, f"{base}.txt"),
            os.path.join(d, f"bonds_{base}.txt"),
        ]
        if base.startswith("partial_"):
            clean_base = base.replace("partial_", "")
            candidates.append(os.path.join(d, f"bonds_{clean_base}.txt"))

        found = None
        for c in candidates:
            if os.path.exists(c):
                found = c
                break
        pdb_to_bond[pdb] = found

    job_specs = []
    reused_relaxed_count = 0
    for pdb_file in pdb_files:
        pdb_name = _pdb_base_name(pdb_file)
        if pdb_name in completed_pdbs:
            continue

        relaxed_pdb = existing_relaxed.get(pdb_name)
        if relaxed_pdb:
            job_specs.append((pdb_name, relaxed_pdb, False, False, pdb_to_bond.get(pdb_file)))
            reused_relaxed_count += 1
        else:
            job_specs.append((pdb_name, pdb_file, relax, save_relaxed_pdb, pdb_to_bond.get(pdb_file)))

    if resume_from_relaxed:
        print(
            f"Resume mode: {len(completed_pdbs)} checkpointed, "
            f"{reused_relaxed_count} existing relaxed structures will be scored without FastRelax, "
            f"{len(job_specs) - reused_relaxed_count} structures still need FastRelax.",
            flush=True,
        )

    start_all = time.time()
    results = []
    checkpoint_interval = max(1, int(checkpoint_interval))

    def record_result(result, source_pdb_name, reused_relaxed=False):
        result["PDB"] = source_pdb_name
        if reused_relaxed:
            result["Relaxed"] = True
        results.append(result)
        if checkpoint_path and len(results) % checkpoint_interval == 0:
            checkpoint_df = pd.concat([existing_df, pd.DataFrame(results)], ignore_index=True)
            checkpoint_df = checkpoint_df.drop_duplicates(subset=["PDB"], keep="last")
            _write_checkpoint(checkpoint_df)
            print(
                f"Checkpoint saved: {len(checkpoint_df)} energy rows to {checkpoint_path}",
                flush=True,
            )

    # 串行或并行执行
    # 如果 num_workers=1，直接循环以便于调试
    if num_workers <= 1:
        for pdb_name, input_pdb, job_relax, save_relaxed, bond_file in tqdm(job_specs, desc="Computing (Serial)"):
            record_result(
                compute_energy_for_pdb(
                    input_pdb,
                    job_relax,
                    bond_file,
                    compute_pnear=compute_pnear,
                    pnear_n=pnear_n,
                    pnear_kT=pnear_kT,
                    pnear_lambda=pnear_lambda,
                    pnear_chain=pnear_chain,
                    pnear_method=pnear_method,
                    pnear_state=pnear_state,
                    pnear_sampler=pnear_sampler,
                    link_constraints=link_constraints,
                    link_csv_path=link_csv_path,
                    constraint_weight=constraint_weight,
                    constraint_dist_sigma=constraint_dist_sigma,
                    constraint_angle_sigma_deg=constraint_angle_sigma_deg,
                    constraint_dihedral_sigma_deg=constraint_dihedral_sigma_deg,
                    constrain_in_relax=constrain_in_relax,
                    constrain_in_pnear=constrain_in_pnear,
                    auto_head_tail_constraint=auto_head_tail_constraint,
                    auto_head_tail_bond=auto_head_tail_bond,
                    pnear_debug_constraints=pnear_debug_constraints,
                    pnear_debug_first_n=pnear_debug_first_n,
                    extract_dslf_fa13=extract_dslf_fa13,
                    extract_interchain_dslf_energy=extract_interchain_dslf_energy,
                    interchain_dslf_missing_penalty=interchain_dslf_missing_penalty,
                    extract_fa_dun=extract_fa_dun,
                    extract_packstat=extract_packstat,
                    target_chain_id=target_chain_id,
                    exclude_interchain_covalent_from_binding=exclude_interchain_covalent_from_binding,
                    save_relaxed_pdb=save_relaxed,
                    relaxed_pdb_dir=relaxed_pdb_dir,
                    output_dir=output_dir,
                ),
                pdb_name,
                reused_relaxed=not job_relax,
            )
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(
                    compute_energy_for_pdb,
                    input_pdb,
                    job_relax,
                    bond_file,
                    compute_pnear=compute_pnear,
                    pnear_n=pnear_n,
                    pnear_kT=pnear_kT,
                    pnear_lambda=pnear_lambda,
                    pnear_chain=pnear_chain,
                    pnear_method=pnear_method,
                    pnear_state=pnear_state,
                    pnear_sampler=pnear_sampler,
                    link_constraints=link_constraints,
                    link_csv_path=link_csv_path,
                    constraint_weight=constraint_weight,
                    constraint_dist_sigma=constraint_dist_sigma,
                    constraint_angle_sigma_deg=constraint_angle_sigma_deg,
                    constraint_dihedral_sigma_deg=constraint_dihedral_sigma_deg,
                    constrain_in_relax=constrain_in_relax,
                    constrain_in_pnear=constrain_in_pnear,
                    auto_head_tail_constraint=auto_head_tail_constraint,
                    auto_head_tail_bond=auto_head_tail_bond,
                    pnear_debug_constraints=pnear_debug_constraints,
                    pnear_debug_first_n=pnear_debug_first_n,
                    extract_dslf_fa13=extract_dslf_fa13,
                    extract_interchain_dslf_energy=extract_interchain_dslf_energy,
                    interchain_dslf_missing_penalty=interchain_dslf_missing_penalty,
                    extract_fa_dun=extract_fa_dun,
                    extract_packstat=extract_packstat,
                    target_chain_id=target_chain_id,
                    exclude_interchain_covalent_from_binding=exclude_interchain_covalent_from_binding,
                    save_relaxed_pdb=save_relaxed,
                    relaxed_pdb_dir=relaxed_pdb_dir,
                    output_dir=output_dir,
                ): (pdb_name, not job_relax)
                for pdb_name, input_pdb, job_relax, save_relaxed, bond_file in job_specs
            }
            for f in tqdm(as_completed(futures), total=len(futures), desc="Computing (Parallel)"):
                pdb_name, reused_relaxed = futures[f]
                try:
                    record_result(f.result(), pdb_name, reused_relaxed=reused_relaxed)
                except Exception as error:
                    print(f" [{pdb_name}] Worker failed: {error}", flush=True)
                    record_result({"PDB": pdb_name, "Error": str(error)}, pdb_name, reused_relaxed=reused_relaxed)

    df = pd.concat([existing_df, pd.DataFrame(results)], ignore_index=True)
    if not df.empty and "PDB" in df.columns:
        df = df.drop_duplicates(subset=["PDB"], keep="last")
    elapsed_all = time.time() - start_all
    print(f"\n所有计算完成，总耗时 {elapsed_all / 60:.2f} 分钟")

    if checkpoint_path:
        _write_checkpoint(df)
        print(f"Energy checkpoint saved to: {checkpoint_path}")
    elif save_results:
        output_path = os.path.join(output_dir_energy, "Energy_results.csv")
        df.to_csv(output_path, index=False)
        print(f"能量结果已保存到: {output_path}")

    return df
