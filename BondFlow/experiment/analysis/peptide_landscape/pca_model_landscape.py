"""Build a PCA topology--structure landscape for natural and generated peptides.

The fitted coordinates use one pooled feature space.  Topology and full C-alpha
shape descriptors are standardized independently, balanced by total block RMS,
and weighted with ``sqrt(w)`` and ``sqrt(1-w)`` before a two-component PCA.
The command line entry point also exports a clean Nature-style scatter figure
with deterministic model representatives and small 3-D structural callouts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from matplotlib.colors import to_hex
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .external_model_landscape import import_manifest
from .joint_weight_sweep import weighted_features
from .landscape import (
    _topology_vector,
    independent_cycle_rank,
    write_jsonl,
)
from .replace_bondflow_library import import_refined_design
from .split_linear import sha256


MODEL_SOURCES = ("bondflow", "rfpeptide", "boltzgen")
MODEL_STYLES = {
    "bondflow": {"label": "BondFlow", "color": "#D47A62", "marker": "^"},
    "rfpeptide": {"label": "RFpeptide", "color": "#5B7FA3", "marker": "D"},
    "boltzgen": {"label": "BoltzGen", "color": "#887A9C", "marker": "s"},
}


def weighted_pca_features(topology, shape, weight=0.5):
    """Return calibrated features and explicit block-energy metadata."""
    features, metadata = weighted_features(topology, shape, weight, normalization="balanced")
    n_topology = np.asarray(topology).shape[1]
    top = features[:, :n_topology]
    struct = features[:, n_topology:]
    top_energy = float(np.mean(np.sum(top * top, axis=1)))
    shape_energy = float(np.mean(np.sum(struct * struct, axis=1)))
    total = max(top_energy + shape_energy, np.finfo(float).eps)
    metadata = dict(metadata)
    metadata.update({
        "topology_energy": top_energy,
        "shape_energy": shape_energy,
        "topology_energy_fraction": top_energy / total,
        "shape_energy_fraction": shape_energy / total,
    })
    return features, metadata


def _nearest_unique(points, centers):
    """Assign each KMeans center a distinct nearest observed point."""
    distances = np.sum((centers[:, None, :] - points[None, :, :]) ** 2, axis=2)
    assigned = []
    used = set()
    for center_index in range(len(centers)):
        for candidate in np.argsort(distances[center_index], kind="stable"):
            candidate = int(candidate)
            if candidate not in used:
                used.add(candidate)
                assigned.append(candidate)
                break
    return assigned


def select_model_representatives(records, coords, n_per_source=25, random_state=0):
    """Select nearest actual points to source-specific KMeans centers."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or len(records) != len(coords):
        raise ValueError("Records and coordinates must be aligned 2-D arrays")
    result = {}
    for source in MODEL_SOURCES:
        indices = [i for i, record in enumerate(records) if record.get("source") == source]
        quota = int(n_per_source[source] if isinstance(n_per_source, Mapping)
                    else n_per_source)
        if quota < 1:
            raise ValueError(f"{source} representative count must be positive")
        if len(indices) < quota:
            raise ValueError(f"{source} has {len(indices)} points; need {quota}")
        local = coords[indices]
        model = KMeans(n_clusters=quota, n_init=20, random_state=random_state)
        model.fit(local)
        chosen_local = _nearest_unique(local, model.cluster_centers_)
        result[source] = sorted(indices[i] for i in chosen_local)
    return result


def select_uncovered_high_beta_natural(records, coords, n=4,
                                       generated_sources=("rfpeptide", "boltzgen"),
                                       min_distance=0.30, min_beta=None):
    """Select dispersed, high-cycle-rank PDB points outside model coverage."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or len(records) != len(coords):
        raise ValueError("Records and coordinates must be aligned 2-D arrays")
    if n < 1:
        raise ValueError("n must be positive")
    natural = [i for i, record in enumerate(records) if record.get("source") == "natural"]
    generated_sources = set(generated_sources)
    generated = [i for i, record in enumerate(records)
                 if record.get("source") in generated_sources]
    if not natural or not generated:
        raise ValueError("Natural and generated records are both required")
    natural_beta = np.asarray([
        int(records[i].get("beta1", independent_cycle_rank(records[i])))
        for i in natural
    ], dtype=int)
    maximum_beta = int(natural_beta.max(initial=0))
    threshold = max(5, maximum_beta - 2) if min_beta is None else int(min_beta)
    distances = np.linalg.norm(
        coords[natural, None, :] - coords[generated][None, :, :], axis=2
    ).min(axis=1)
    candidates = [position for position, distance in enumerate(distances)
                  if natural_beta[position] >= threshold and distance >= float(min_distance)]
    if len(candidates) < n:
        raise ValueError(
            f"Only {len(candidates)} candidates meet beta >= {threshold} and "
            f"distance >= {float(min_distance):.3f}; need {n}"
        )
    selected = [max(candidates, key=lambda position: (
        int(natural_beta[position]), float(distances[position]), -natural[position]
    ))]
    while len(selected) < n:
        remaining = [position for position in candidates if position not in selected]
        best = max(remaining, key=lambda position: (
            min(float(np.linalg.norm(coords[natural[position]] - coords[natural[chosen]]))
                for chosen in selected),
            int(natural_beta[position]), float(distances[position]), -natural[position],
        ))
        selected.append(best)
    return [natural[position] for position in selected]


def select_targeted_representatives(records, coords, target_indices, source="bondflow",
                                    n=25, require_clash_free=False, random_state=0):
    """Select source points nearest to spatial clusters of a target source.

    This is useful for asking whether BondFlow occupies the regions populated
    by RFpeptide. The target cloud is summarized by KMeans centers and each
    center is assigned a distinct nearest observed source point.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or len(records) != len(coords):
        raise ValueError("Records and coordinates must be aligned 2-D arrays")
    targets = [int(index) for index in target_indices]
    if not targets:
        raise ValueError("At least one target point is required")
    if any(index < 0 or index >= len(records) for index in targets):
        raise ValueError("Target index is out of range")
    if any(records[index].get("source") == source for index in targets):
        raise ValueError("Target points must come from a different source")
    if any(records[index].get("source") != records[targets[0]].get("source")
           for index in targets):
        raise ValueError("Target points must all come from the same source")
    candidates = [index for index, record in enumerate(records)
                  if record.get("source") == source
                  and (not require_clash_free or record.get("clash_free", False))]
    quota = int(n)
    if quota < 1:
        raise ValueError("Representative count must be positive")
    if len(candidates) < quota:
        qualifier = " clash-free" if require_clash_free else ""
        raise ValueError(f"{source} has {len(candidates)}{qualifier} candidates; need {quota}")
    centers_n = min(quota, len(targets))
    target_points = coords[targets]
    if centers_n == len(targets):
        centers = target_points
    else:
        model = KMeans(n_clusters=centers_n, n_init=20, random_state=random_state)
        model.fit(target_points)
        centers = model.cluster_centers_
    chosen = _nearest_unique(coords[candidates], centers)
    selected = [candidates[position] for position in chosen]

    # If more source markers than target samples were requested, fill the
    # remainder with distinct points closest to the target cloud, preserving
    # the target-coverage objective while satisfying the requested quota.
    if len(selected) < quota:
        candidate_xy = coords[candidates]
        target_xy = coords[targets]
        nearest = np.linalg.norm(candidate_xy[:, None, :] - target_xy[None, :, :], axis=2).min(axis=1)
        selected_set = set(selected)
        for position in np.argsort(nearest, kind="stable"):
            index = candidates[int(position)]
            if index not in selected_set:
                selected.append(index)
                selected_set.add(index)
                if len(selected) == quota:
                    break
    return sorted(selected)


def select_inset_representatives(records, coords, representative_indices, n=8):
    """Choose a deterministic, spatially dispersed subset for structure callouts."""
    if not 6 <= n <= 8:
        raise ValueError("Inset count must be between 6 and 8")
    candidates = sorted(set(int(i) for i in representative_indices))
    if len(candidates) < n:
        raise ValueError("Not enough representative points for inset selection")
    xy = np.asarray(coords, dtype=float)
    scale = np.ptp(xy[candidates], axis=0)
    scale[scale == 0] = 1.0
    normalized = (xy[candidates] - np.mean(xy[candidates], axis=0)) / scale
    selected = []
    # Seed with source centroids in a stable source order, then use maximin spread.
    for source in MODEL_SOURCES:
        source_local = [j for j, i in enumerate(candidates) if records[i].get("source") == source]
        if source_local:
            center = np.mean(normalized[source_local], axis=0)
            selected.append(source_local[int(np.argmin(np.sum((normalized[source_local] - center) ** 2, axis=1)))])
    selected = list(dict.fromkeys(selected))
    if len(selected) > n:
        selected = selected[:n]
    while len(selected) < n:
        remaining = [j for j in range(len(candidates)) if j not in selected]
        distances = np.min(
            np.sum((normalized[remaining, None, :] - normalized[selected][None, :, :]) ** 2, axis=2),
            axis=1,
        ) if selected else np.sum(normalized[remaining] ** 2, axis=1)
        best = remaining[int(np.argmax(distances))]
        selected.append(best)
    return [candidates[j] for j in selected]


def pdb_beta_palette(n):
    """Return an opaque, muted multi-hue gradient for the PDB reference."""
    if n < 1:
        return []
    from matplotlib import colormaps

    base = np.asarray([colormaps["viridis"](position)[:3]
                       for position in np.linspace(0.10, 0.90, n)])
    # Keep the multi-hue ordering while lifting the darkest endpoint for a
    # restrained paper palette. Opaque points prevent density overlap from
    # creating an artificial darker color.
    values = 0.75 * base + 0.25
    return [to_hex(value, keep_alpha=False) for value in values]


def clash_free_from_metrics(metrics):
    """Return true when no nonbonded heavy-atom pair crosses the clash threshold."""
    return int(metrics.get("clash_count", 0)) == 0


def structure_clash_metrics(record, threshold=0.75, severe_threshold=0.70):
    """Measure long-range heavy-atom contacts as a fraction of summed VDW radii.

    Same-residue pairs, adjacent peptide residues, and declared covalent bonds
    are excluded. This targets unintended nonbonded packing clashes in the
    displayed structure rather than normal peptide geometry.
    """
    import gemmi

    path = Path(record.get("structure_path", "")).resolve()
    structure = gemmi.read_structure(str(path))
    chain_id = str(record.get("chain_id") or record.get("peptide_chain") or "A")
    chain = next((chain for chain in structure[0] if chain.name == chain_id), None)
    if chain is None:
        raise ValueError(f"Missing chain {chain_id} in {path}")
    atoms = []
    for residue in chain:
        residue_number = int(residue.seqid.num)
        for atom in residue:
            if atom.element.name == "H" or atom.element.vdw_r <= 0:
                continue
            atoms.append((residue_number, str(atom.name).strip().upper(),
                          float(atom.element.vdw_r),
                          float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)))
    declared = {
        tuple(sorted(((int(bond["res1"]), str(bond["atom1"]).upper()),
                      (int(bond["res2"]), str(bond["atom2"]).upper()))))
        for bond in record.get("bonds", [])
    }
    clash_count = 0
    severe_count = 0
    minimum_ratio = math.inf
    examples = []
    for index, left in enumerate(atoms):
        for right in atoms[index + 1:]:
            if left[0] == right[0] or abs(left[0] - right[0]) <= 1:
                continue
            identity = tuple(sorted(((left[0], left[1]), (right[0], right[1]))))
            if identity in declared:
                continue
            distance = math.sqrt(sum((left[coordinate] - right[coordinate]) ** 2
                                     for coordinate in (3, 4, 5)))
            ratio = distance / max(left[2] + right[2], 1e-8)
            minimum_ratio = min(minimum_ratio, ratio)
            if ratio < threshold:
                clash_count += 1
                if ratio < severe_threshold:
                    severe_count += 1
                if len(examples) < 5:
                    examples.append({"left": [left[0], left[1]], "right": [right[0], right[1]],
                                     "distance": distance, "vdw_ratio": ratio})
    if not math.isfinite(minimum_ratio):
        minimum_ratio = None
    return {
        "clash_threshold": float(threshold),
        "severe_clash_threshold": float(severe_threshold),
        "clash_count": int(clash_count),
        "severe_clash_count": int(severe_count),
        "minimum_vdw_ratio": minimum_ratio,
        "clash_examples": examples,
        "clash_free": clash_count == 0,
    }


def annotate_structure_clashes(records, workers=1):
    """Attach clash metrics to BondFlow records while preserving row order."""
    indices = [index for index, record in enumerate(records)
               if record.get("source") == "bondflow"]
    if not indices:
        return records
    if workers <= 1:
        metrics = [structure_clash_metrics(records[index]) for index in indices]
    else:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(indices)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            metrics = list(pool.map(structure_clash_metrics,
                                    [records[index] for index in indices], chunksize=8))
    for index, result in zip(indices, metrics):
        records[index].update(result)
    return records


def select_bondflow_callouts(records, coords, representative_indices, n=6):
    """Split BondFlow landmarks between left/right panels and order by height."""
    coords = np.asarray(coords, dtype=float)
    candidates = [int(index) for index in representative_indices
                  if records[int(index)].get("clash_free", True)]
    if n != 6 or len(candidates) < n:
        raise ValueError("Exactly six inset points are required from at least six representatives")
    if any(records[index].get("source") != "bondflow" for index in candidates):
        raise ValueError("Structural callouts must be BondFlow records")
    if len(candidates) > n:
        points = np.asarray(coords[candidates], dtype=float)
        distances = np.sum((points[:, None] - points[None, :]) ** 2, axis=2)
        # Keep one clash-free point toward the upper-right of the BondFlow
        # cloud, then maximize the remaining spread around that anchor.
        span = np.ptp(points, axis=0)
        span[span == 0] = 1.0
        normalized = (points - points.min(axis=0)) / span
        upper_right = max(
            range(len(candidates)),
            key=lambda position: (float(normalized[position].sum()), -candidates[position]),
        )
        selected = [int(upper_right)]
        while len(selected) < n:
            remaining = [position for position in range(len(candidates))
                         if position not in selected]
            best = max(remaining, key=lambda position: (
                min(distances[position, chosen] for chosen in selected),
                -candidates[position],
            ))
            selected.append(best)
        candidates = [candidates[position] for position in selected]
    horizontal = sorted(candidates, key=lambda index: (coords[index, 0], index))
    left = horizontal[:3]
    right = horizontal[-3:]
    left.sort(key=lambda index: (-coords[index, 1], index))
    right.sort(key=lambda index: (-coords[index, 1], index))
    return {"left": left, "right": right}


def _pymol_quote(value):
    # PyMOL's command parser keeps shell-style quotes in filenames. The project
    # paths use no spaces; escape any future spaces instead.
    return str(value).replace("\\", "\\\\").replace(" ", "\\ ")


def _pymol_residue_map(structure_path, label_chain):
    """Map mmCIF label residue indices to the author indices used by PyMOL."""
    path = Path(structure_path)
    if path.suffix.lower() not in {".cif", ".mmcif"}:
        return {}
    try:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict
        data = MMCIF2Dict(str(path))
        labels = data.get("_atom_site.label_asym_id", [])
        label_residues = data.get("_atom_site.label_seq_id", [])
        auth_residues = data.get("_atom_site.auth_seq_id", [])
    except (ImportError, KeyError, OSError, TypeError, ValueError):
        return {}
    mapping = {}
    for label, label_residue, auth_residue in zip(labels, label_residues, auth_residues):
        if label != str(label_chain) or label_residue in {".", "?"}:
            continue
        mapping.setdefault(int(float(label_residue)), str(auth_residue))
    return mapping


def build_pymol_script(records, inset_indices, image_paths, render_settings=None):
    """Create a headless PyMOL script for Baker-style cartoon callout renders."""
    if len(inset_indices) != len(image_paths):
        raise ValueError("Each inset structure needs one output image")
    settings = {
        "color": "#D47A62", "stick_radius": 0.12, "zoom_buffer": 3.5,
        "width": 720, "height": 900, "dpi": 180, "rotations": {},
        "save_sessions": True,
    }
    if render_settings:
        unknown = set(render_settings) - set(settings)
        if unknown:
            raise ValueError(f"Unknown PyMOL render settings: {sorted(unknown)}")
        settings.update(render_settings)
    from matplotlib.colors import to_rgb

    rgb = ", ".join(f"{component:.6f}" for component in to_rgb(settings["color"]))
    crosslink_colors = {
        "disulfide": "#F0C84B",
        "isopeptide": "#397FB3",
        "lactone": "#D95C5C",
        "head_tail": "#4B5563",
        "other": "#525866",
    }
    lines = [
        "reinitialize",
        "bg_color white",
        "set ray_opaque_background, 0",
        "set antialias, 2",
        "set orthoscopic, 1",
        "set ray_shadows, 0",
        "set specular, 0.25",
        "set shininess, 12",
        "set ambient, 0.38",
        "set direct, 0.72",
        "set cartoon_fancy_helices, 1",
        "set cartoon_smooth_loops, 1",
        "set cartoon_flat_sheets, 0",
        "set cartoon_sampling, 14",
        "set cartoon_transparency, 0",
        f"set_color bf_cartoon, [{rgb}]",
    ]
    for bond_type, color in crosslink_colors.items():
        bond_rgb = ", ".join(f"{component:.6f}" for component in to_rgb(color))
        lines.append(f"set_color bf_{bond_type}, [{bond_rgb}]")
    for render_index, (record_index, image_path) in enumerate(zip(inset_indices, image_paths)):
        record = records[int(record_index)]
        structure_path = Path(record.get("structure_path", "")).resolve()
        if not structure_path.is_file():
            raise FileNotFoundError(f"Missing BondFlow structure: {structure_path}")
        label_chain = str(record.get("chain_id") or record.get("peptide_chain") or "A")
        chain = str(record.get("auth_chain_id") or label_chain)
        residue_map = _pymol_residue_map(structure_path, label_chain)
        if residue_map and record.get("bonds"):
            required_residues = {int(bond[key]) for bond in record["bonds"]
                                 for key in ("res1", "res2")}
            missing_residues = sorted(required_residues - residue_map.keys())
            if missing_residues:
                raise ValueError(
                    f"mmCIF residue map for {record.get('id', structure_path)} "
                    f"does not contain label residues {missing_residues}"
                )
        lines.extend([
            "delete all",
            f"load {_pymol_quote(structure_path)}, peptide",
            "hide everything, peptide",
            f"select peptide_chain, peptide and chain {chain}",
            "show cartoon, peptide_chain",
            "color bf_cartoon, peptide_chain",
            "set cartoon_color, bf_cartoon, peptide_chain",
            "set cartoon_smooth_loops, 1, peptide_chain",
            "set cartoon_transparency, 0, peptide_chain",
        ])
        for bond_index, bond in enumerate(record.get("bonds", [])):
            left_residue = residue_map.get(int(bond["res1"]), str(int(bond["res1"])))
            right_residue = residue_map.get(int(bond["res2"]), str(int(bond["res2"])))
            left = (f"peptide and chain {chain} and resi {left_residue} "
                    f"and name {str(bond['atom1']).upper()}")
            right = (f"peptide and chain {chain} and resi {right_residue} "
                     f"and name {str(bond['atom2']).upper()}")
            left_sel = f"({left})"
            right_sel = f"({right})"
            name = f"crosslink_{render_index}_{bond_index}"
            bond_type = str(bond.get("type", "other"))
            color_name = bond_type if bond_type in crosslink_colors else "other"
            # Sidechain crosslinks are shown without backbone atoms. A
            # head-to-tail closure is the exception and keeps both terminal
            # residue backbones visible.
            atom_selection = f"{left_sel} or {right_sel}"
            display_selection = (f"byres ({atom_selection})"
                                 if bond_type == "head_tail"
                                 else f"byres ({atom_selection}) and not name N+CA+C+O")
            lines.extend([
                f"bond {left_sel}, {right_sel}",
                f"select {name}, {atom_selection}",
                f"show sticks, {display_selection}",
                f"set stick_radius, {float(settings['stick_radius'])}, {display_selection}",
                f"color bf_{color_name}, {display_selection}",
            ])
            if bond_type == "isopeptide":
                lines.extend([
                    f"show spheres, {atom_selection}",
                    f"set sphere_scale, 0.22, {atom_selection}",
                    f"color bf_{color_name}, {atom_selection}",
                ])
        lines.append("orient peptide_chain")
        rotation = settings["rotations"].get(record.get("id", ""), (0, 0, 0))
        if len(rotation) != 3:
            raise ValueError("PyMOL rotations must have x, y, z angles in degrees")
        for axis, angle in zip("xyz", rotation):
            if float(angle):
                lines.append(f"turn {axis}, {float(angle)}")
        lines.extend([
            f"zoom peptide_chain, {float(settings['zoom_buffer'])}",
        ])
        if settings["save_sessions"]:
            session_path = Path(image_path).with_suffix(".pse").resolve()
            lines.append(f"save {_pymol_quote(session_path)}")
        lines.extend([
            f"png {_pymol_quote(Path(image_path).resolve())}, {int(settings['width'])}, "
            f"{int(settings['height'])}, {int(settings['dpi'])}, 1",
        ])
    lines.append("quit")
    return "\n".join(lines) + "\n"


def find_pymol_executable():
    # Prefer the open-source conda build, which has no evaluation watermark.
    candidates = [
        Path.home() / ".conda/envs/alloviz/bin/pymol",
        Path.home() / ".conda/envs/pymol/bin/pymol",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    executable = shutil.which("pymol")
    if executable:
        return executable
    raise FileNotFoundError("PyMOL executable was not found")


def render_pymol_cartoon_images(records, inset_indices, output_root, render_settings=None,
                                image_prefix="bondflow_cartoon"):
    output_root = Path(output_root)
    render_root = output_root / "pymol_cartoon"
    render_root.mkdir(parents=True, exist_ok=True)
    image_paths = [render_root / f"{image_prefix}_{i + 1}.png"
                   for i in range(len(inset_indices))]
    script_path = render_root / "render_cartoon.pml"
    script_path.write_text(build_pymol_script(records, inset_indices, image_paths,
                                             render_settings=render_settings))
    completed = subprocess.run([find_pymol_executable(), "-cq", str(script_path)],
                               capture_output=True, text=True, check=False)
    missing = [str(path) for path in image_paths if not path.is_file() or path.stat().st_size == 0]
    if completed.returncode or missing:
        raise RuntimeError("PyMOL cartoon rendering failed: " +
                           (completed.stderr[-2000:] or completed.stdout[-2000:] or str(missing)))
    (render_root / "pymol.log").write_text(completed.stdout + completed.stderr)
    return {int(index): path for index, path in zip(inset_indices, image_paths)}


def _bondflow_job(job):
    path, library_id, peptide_chain = job
    return import_refined_design(path, library_id, peptide_chain)


def import_new_bondflow(root, workers=32, peptide_chain="A", library_id="monomer_20261203"):
    root = Path(root).resolve()
    paths = sorted(root.glob("final_refined_structure_*.pdb"),
                   key=lambda path: int(path.stem.rsplit("_", 1)[-1]))
    if not paths:
        raise ValueError(f"No BondFlow PDB structures found under {root}")
    jobs = [(str(path), library_id, peptide_chain) for path in paths]
    count = min(max(1, int(workers)), len(jobs))
    if count == 1:
        records = [_bondflow_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=count,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            records = list(pool.map(_bondflow_job, jobs, chunksize=8))
    return records


def _safe_bondflow_job(job):
    """Import one structure while preserving malformed-file errors as records."""
    path, library_id, peptide_chain = job
    path = Path(path).resolve()
    try:
        record = import_refined_design(path, library_id, peptide_chain)
    except Exception as exc:
        return {
            "id": f"bondflow:{library_id}__{path.stem}",
            "source": "bondflow",
            "model_id": "bondflow",
            "dataset_id": library_id,
            "design_id": f"{library_id}__{path.stem}",
            "structure_path": str(path),
            "chain_id": peptide_chain,
            "peptide_chain": peptide_chain,
            "status": "failed",
            "valid": False,
            "error": f"{type(exc).__name__}: {exc}",
            "rejection_reasons": ["import_error"],
            "topology_status": "unknown",
            "topology_type": "unknown",
        }
    record["source"] = "bondflow"
    return record


def import_new_bondflow_roots(roots, workers=32, peptide_chain="A", library_ids=None):
    """Import multiple BondFlow libraries with collision-free IDs.

    Each root is scanned independently. A malformed sidecar becomes a rejected
    record instead of aborting the whole cohort, while successfully imported
    records retain the existing strict validity flags.
    """
    roots = [Path(root).resolve() for root in roots]
    if not roots:
        raise ValueError("At least one BondFlow root is required")
    if library_ids is None:
        library_ids = [root.parent.name for root in roots]
    if len(library_ids) != len(roots):
        raise ValueError("library_ids must have one entry per BondFlow root")
    jobs = []
    for root, library_id in zip(roots, library_ids):
        paths = sorted(root.glob("final_refined_structure_*.pdb"),
                       key=lambda path: int(path.stem.rsplit("_", 1)[-1]))
        if not paths:
            raise ValueError(f"No BondFlow PDB structures found under {root}")
        jobs.extend((str(path), str(library_id), peptide_chain) for path in paths)
    count = min(max(1, int(workers)), len(jobs))
    if count == 1:
        return [_safe_bondflow_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=count,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_safe_bondflow_job, jobs, chunksize=8))


def _record_has_bond_type(record, bond_type):
    return any(str(bond.get("type", "other")) == str(bond_type)
               for bond in record.get("bonds", []))


def select_bondflow_coverage(records, coords, n=30,
                             required_types=("disulfide", "head_tail", "isopeptide", "lactone"),
                             allow_invalid_required=False, preferred_ids=(), excluded_ids=()):
    """Select a spatially broad BondFlow subset with required topology types.

    Required types are seeded first, preferring records that pass the existing
    validity checks. If a required type has no valid candidate, the caller must
    explicitly allow a flagged candidate; the selected record keeps its validity
    metadata for downstream reporting.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or len(records) != len(coords):
        raise ValueError("Records and coordinates must be aligned 2-D arrays")
    if int(n) < 1:
        raise ValueError("n must be positive")
    excluded = {str(value) for value in excluded_ids}
    candidates = [index for index, record in enumerate(records)
                  if record.get("source") == "bondflow"
                  and str(record.get("id", "")) not in excluded
                  and np.isfinite(coords[index]).all()]
    if len(candidates) < int(n):
        raise ValueError(f"Only {len(candidates)} BondFlow candidates; need {n}")
    by_id = {str(record.get("id", "")): index for index, record in enumerate(records)}
    selected = []
    for record_id in preferred_ids:
        index = by_id.get(str(record_id))
        if index is None:
            raise ValueError(f"Preferred BondFlow structure is missing: {record_id}")
        if index not in candidates:
            raise ValueError(f"Preferred BondFlow structure is not a finite candidate: {record_id}")
        if index not in selected:
            selected.append(index)
    if len(selected) > int(n):
        raise ValueError("preferred_ids cannot exceed the requested selection count")
    center = np.mean(coords[candidates], axis=0)

    def choose(pool):
        pool = [index for index in pool if index not in selected]
        if not pool:
            return None
        if selected:
            distances = np.linalg.norm(coords[pool, None, :] - coords[selected][None, :, :], axis=2)
            scores = distances.min(axis=1)
        else:
            scores = np.linalg.norm(coords[pool] - center, axis=1)
        return max(pool, key=lambda index: (float(scores[pool.index(index)]),
                                             bool(records[index].get("valid", False)),
                                             -index))

    # Prefer a valid seed for every requested topology. Rare types are seeded
    # first so that a broad type does not consume a point needed by a rare one.
    type_order = sorted(dict.fromkeys(required_types),
                        key=lambda kind: (sum(_record_has_bond_type(records[index], kind)
                                              and bool(records[index].get("valid", False))
                                              for index in candidates), str(kind)))
    for bond_type in type_order:
        valid_pool = [index for index in candidates
                      if records[index].get("valid", False)
                      and _record_has_bond_type(records[index], bond_type)]
        pool = valid_pool
        if not pool and allow_invalid_required:
            pool = [index for index in candidates if _record_has_bond_type(records[index], bond_type)]
        if not pool:
            raise ValueError(f"No candidate for required BondFlow topology: {bond_type}")
        chosen = choose(pool)
        if chosen is not None:
            selected.append(chosen)

    valid_candidates = [index for index in candidates
                        if records[index].get("valid", False) and index not in selected]
    while len(selected) < int(n) and valid_candidates:
        chosen = choose(valid_candidates)
        selected.append(chosen)
        valid_candidates.remove(chosen)
    if len(selected) < int(n):
        remaining = [index for index in candidates if index not in selected]
        while len(selected) < int(n) and remaining:
            chosen = choose(remaining)
            selected.append(chosen)
            remaining.remove(chosen)
    if len(selected) != int(n):
        raise ValueError(f"Unable to select {n} distinct BondFlow records")
    return sorted(selected)


def load_natural_reference(reference_root, reference_joint):
    reference_root = Path(reference_root).resolve()
    reference_joint = Path(reference_joint).resolve()
    records = [json.loads(line) for line in
               (reference_root / "topology_structure_axes_records.jsonl").read_text().splitlines()
               if line.strip()]
    with np.load(reference_root / "topology_structure_axes_features.npz") as cached:
        topology = cached["topology_features"].copy()
        ids = cached["ids"].astype(str).tolist()
    with np.load(reference_joint / "joint_features.npz") as cached:
        shape = cached["shape"].copy()
        row_index = cached["row_index"].copy()
    if ids != [str(record.get("id", "")) for record in records]:
        raise ValueError("Reference records and IDs are misaligned")
    if not np.array_equal(row_index, np.arange(len(records))):
        raise ValueError("Reference shape rows are not sequential")
    natural = [i for i, record in enumerate(records) if record.get("source") == "natural"]
    if len(natural) != 13930:
        raise ValueError(f"Expected 13,930 natural reference chains, found {len(natural)}")
    return ([records[i] for i in natural], topology[natural], shape[natural],
            {"n_reference_records": len(records), "n_natural": len(natural),
             "reference_root": str(reference_root), "reference_joint": str(reference_joint)})


def _record_shape(record):
    shape = record.get("_shape_feature")
    array = np.asarray(shape, dtype=float)
    if array.shape != (133,) or not np.isfinite(array).all():
        raise ValueError(f"Record has invalid shape feature: {record.get('id')}")
    return array


def _prepare_record(record, source):
    normalized = dict(record)
    normalized["source"] = source
    normalized["beta1"] = independent_cycle_rank(normalized)
    normalized["map_eligible"] = bool(normalized.get("status", "ok") == "ok"
                                      and normalized.get("coordinates_n") == normalized.get("length")
                                      and np.isfinite(_record_shape(normalized)).all())
    normalized.setdefault("chemically_valid", bool(normalized.get("valid", False)))
    return normalized


def select_chemically_valid_map_records(records):
    """Keep records with complete coordinates and an explicit valid chemistry flag."""
    return [record for record in records
            if bool(record.get("map_eligible")) and bool(record.get("chemically_valid"))]


def build_dataset(reference_root, reference_joint, bondflow_root, rf_manifest,
                  boltzgen_manifest, workers=32):
    natural, natural_topology, natural_shape, reference_meta = load_natural_reference(
        reference_root, reference_joint)
    bondflow_all = import_new_bondflow(bondflow_root, workers=workers)
    bondflow_valid = [record for record in bondflow_all if record.get("valid")]
    if len(bondflow_valid) < 25:
        raise ValueError(f"Only {len(bondflow_valid)} chemically valid BondFlow records")
    rf_all = [_prepare_record(record, "rfpeptide")
              for record in import_manifest(rf_manifest, "rfpeptide", workers=workers)]
    boltz_all = [_prepare_record(record, "boltzgen")
                 for record in import_manifest(boltzgen_manifest, "boltzgen", workers=workers)]
    generated = ([ _prepare_record(record, "bondflow") for record in bondflow_valid ] +
                 select_chemically_valid_map_records(rf_all) +
                 select_chemically_valid_map_records(boltz_all))
    records = natural + generated
    topology = np.vstack([natural_topology] + [_topology_vector(record)[None, :] for record in generated])
    shape = np.vstack([natural_shape] + [_record_shape(record)[None, :] for record in generated])
    if topology.shape[0] != len(records) or shape.shape[0] != len(records):
        raise ValueError("Feature rows do not match records")
    return records, topology, shape, {
        **reference_meta,
        "bondflow_candidates": len(bondflow_all),
        "bondflow_chemically_valid": len(bondflow_valid),
        "source_counts": dict(Counter(record["source"] for record in records)),
        "external_manifest_counts": {"rfpeptide": len(rf_all), "boltzgen": len(boltz_all)},
        "external_chemically_valid_counts": {
            "rfpeptide": len(select_chemically_valid_map_records(rf_all)),
            "boltzgen": len(select_chemically_valid_map_records(boltz_all)),
        },
    }, bondflow_all


def _structure_color(record):
    return MODEL_STYLES.get(record.get("source"), {"color": "#6E9E9B"})["color"]


def _save_figure(fig, output, stem):
    fig.savefig(output / f"{stem}.png", dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(output / f"{stem}.svg", facecolor="white", bbox_inches="tight")


def plot_map_only(records, coords, representative_indices, output, plot_settings=None):
    """Save the central PCA map without rings, leaders, images, or labels."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.cm import ScalarMappable

    output = Path(output)
    settings = {
        "pdb_alpha": 0.5,
        "pdb_point_size": 5.0,
        "model_point_size": 54,
        "model_alpha": 0.95,
        "figure_size": (9.2, 7.2),
        "title": "Topology–structure design landscape",
        "pdb_legend_color": "#A4C8C4",
        "pdb_label": "PDB reference",
        "colorbar_title": "PDB β₁",
        "pdb_palette": None,
        "model_styles": MODEL_STYLES,
        "distinguish_bondflow_clashes": False,
        "show_bondflow": True,
    }
    if plot_settings:
        unknown = set(plot_settings) - set(settings)
        if unknown:
            raise ValueError(f"Unknown map-only plot settings: {sorted(unknown)}")
        settings.update(plot_settings)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "regular"})
    fig, scatter_ax = plt.subplots(figsize=settings["figure_size"], facecolor="white")
    source = np.asarray([record.get("source", "natural") for record in records])
    beta = np.asarray([record.get("beta1", independent_cycle_rank(record)) for record in records], dtype=int)
    maximum_beta = max(0, int(beta[source == "natural"].max(initial=0)))
    pdb_palette = settings["pdb_palette"] or pdb_beta_palette(maximum_beta + 1)
    if len(pdb_palette) != maximum_beta + 1:
        raise ValueError("pdb_palette must contain one color for each beta1 rank")
    cmap = ListedColormap(pdb_palette, name="pdb_beta1_multihue")
    norm = BoundaryNorm(np.arange(-0.5, maximum_beta + 1.5), cmap.N)
    for rank in sorted(set(beta[source == "natural"])):
        index = np.flatnonzero((source == "natural") & (beta == rank))
        scatter_ax.scatter(coords[index, 0], coords[index, 1], s=settings["pdb_point_size"],
                           marker="o", color=cmap(norm(rank)), alpha=settings["pdb_alpha"],
                           linewidths=0, rasterized=True)
    styles = settings["model_styles"]
    legend_extra_handles = []
    for model in MODEL_SOURCES:
        if model == "bondflow" and not settings["show_bondflow"]:
            continue
        indices = representative_indices[model]
        style = styles[model]
        if model == "bondflow" and settings["distinguish_bondflow_clashes"]:
            clean = [index for index in indices if records[index].get("clash_free", False)]
            flagged = [index for index in indices if not records[index].get("clash_free", False)]
            if clean:
                scatter_ax.scatter(coords[clean, 0], coords[clean, 1], s=settings["model_point_size"],
                                   marker=style["marker"], color=style["color"], edgecolors="white",
                                   linewidths=0.55, alpha=settings["model_alpha"], zorder=5,
                                   label=style["label"])
            if flagged:
                scatter_ax.scatter(coords[flagged, 0], coords[flagged, 1], s=settings["model_point_size"],
                                   marker=style["marker"], facecolors="none", edgecolors=style["color"],
                                   linewidths=1.0, alpha=settings["model_alpha"], zorder=5)
                legend_extra_handles.append(Line2D([], [], marker=style["marker"], linestyle="",
                    markerfacecolor="none", markeredgecolor=style["color"], markersize=7,
                    label="BondFlow with detected clashes"))
            continue
        scatter_ax.scatter(coords[indices, 0], coords[indices, 1], s=settings["model_point_size"],
                           marker=style["marker"], color=style["color"], edgecolors="white",
                           linewidths=0.55, alpha=settings["model_alpha"], zorder=5,
                           label=style["label"])
    scatter_ax.set_xlabel("PCA 1", fontsize=11, labelpad=8)
    scatter_ax.set_ylabel("PCA 2", fontsize=11, labelpad=8)
    scatter_ax.grid(color="#E5E7EB", linewidth=0.55, alpha=0.65)
    scatter_ax.set_facecolor("white")
    for spine in scatter_ax.spines.values():
        spine.set_visible(False)
    scatter_ax.tick_params(length=0, colors="#6B7280")
    handles = [Line2D([], [], marker="o", linestyle="", color=settings["pdb_legend_color"],
                      alpha=settings["pdb_alpha"], markersize=5, label=settings["pdb_label"])]
    legend_models = [name for name in MODEL_SOURCES
                     if name != "bondflow" or settings["show_bondflow"]]
    handles += [Line2D([], [], marker=styles[name]["marker"], linestyle="",
                       markerfacecolor=styles[name]["color"], markeredgecolor="white",
                       markersize=7, label=styles[name]["label"])
                for name in legend_models]
    handles += legend_extra_handles
    scatter_ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=8.5,
                      handletextpad=0.6, borderpad=0.2)
    scalar = ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, ax=scatter_ax, fraction=0.045, pad=0.025,
                            ticks=np.arange(maximum_beta + 1))
    colorbar.ax.set_title(settings["colorbar_title"], fontsize=8, pad=4)
    colorbar.ax.tick_params(labelsize=7, length=2, colors="#6B7280")
    fig.suptitle(settings["title"], fontsize=13, color="#374151", y=0.98)
    _save_figure(fig, output, "pca_map_only")
    plt.close(fig)


def plot_landscape(records, coords, representative_indices, callout_sides,
                   cartoon_images, output, plot_settings=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.cm import ScalarMappable
    from PIL import Image

    output = Path(output)
    settings = {
        "pdb_alpha": 0.5,
        "pdb_point_size": 5.0,
        "model_point_size": 54,
        "model_alpha": 0.95,
        "callout_ring_size": 92,
        "leader_line_width": 0.58,
        "leader_alpha": 0.72,
        "figure_size": (16.8, 10.2),
        "width_ratios": (1.35, 5.6, 1.35, 0.18),
        "height_ratios": (1, 1, 1),
        "wspace": 0.16,
        "hspace": 0.12,
        "title": "Topology–structure design landscape",
        "pdb_legend_color": "#A4C8C4",
        "pdb_label": "PDB reference",
        "colorbar_title": "PDB β₁",
        "callout_color": MODEL_STYLES["bondflow"]["color"],
        "pdb_palette": None,
        "model_styles": MODEL_STYLES,
        "distinguish_bondflow_clashes": False,
        "show_callout_labels": True,
        "callout_colors": None,
        "callout_label_overrides": None,
        "show_bondflow": True,
        "figure_stem": "pca_nature_figure",
    }
    if plot_settings:
        unknown = set(plot_settings) - set(settings)
        if unknown:
            raise ValueError(f"Unknown plot settings: {sorted(unknown)}")
        settings.update(plot_settings)
    if any(len(callout_sides[side]) > 3 for side in ("left", "right")):
        raise ValueError("The landscape supports at most 3 callouts per side")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "regular"})
    fig = plt.figure(figsize=settings["figure_size"], facecolor="white")
    grid = fig.add_gridspec(3, 4, width_ratios=settings["width_ratios"],
                            height_ratios=settings["height_ratios"],
                            wspace=settings["wspace"], hspace=settings["hspace"],
                            left=0.035, right=0.975, top=0.94, bottom=0.07)
    left_axes = [fig.add_subplot(grid[row, 0]) for row in range(3)]
    scatter_ax = fig.add_subplot(grid[:, 1])
    right_axes = [fig.add_subplot(grid[row, 2]) for row in range(3)]
    colorbar_ax = fig.add_subplot(grid[:, 3])
    source = np.asarray([record.get("source", "natural") for record in records])
    beta = np.asarray([record.get("beta1", independent_cycle_rank(record)) for record in records], dtype=int)
    maximum_beta = max(0, int(beta[source == "natural"].max(initial=0)))
    pdb_palette = settings["pdb_palette"] or pdb_beta_palette(maximum_beta + 1)
    if len(pdb_palette) != maximum_beta + 1:
        raise ValueError("pdb_palette must contain one color for each beta1 rank")
    cmap = ListedColormap(pdb_palette, name="pdb_beta1_multihue")
    norm = BoundaryNorm(np.arange(-0.5, maximum_beta + 1.5), cmap.N)
    pdb_alpha = float(settings["pdb_alpha"])
    if not 0 <= pdb_alpha <= 1:
        raise ValueError("pdb_alpha must be in [0, 1]")
    for rank in sorted(set(beta[source == "natural"])):
        index = np.flatnonzero((source == "natural") & (beta == rank))
        scatter_ax.scatter(coords[index, 0], coords[index, 1], s=settings["pdb_point_size"], marker="o",
                           color=cmap(norm(rank)), alpha=pdb_alpha,
                           linewidths=0, rasterized=True)
    styles = settings["model_styles"]
    legend_extra_handles = []
    for model in MODEL_SOURCES:
        if model == "bondflow" and not settings["show_bondflow"]:
            continue
        indices = representative_indices[model]
        style = styles[model]
        if model == "bondflow" and settings["distinguish_bondflow_clashes"]:
            clash_free_indices = [i for i in indices if records[i].get("clash_free", False)]
            clash_indices = [i for i in indices if not records[i].get("clash_free", False)]
            if clash_free_indices:
                scatter_ax.scatter(coords[clash_free_indices, 0], coords[clash_free_indices, 1],
                                   s=settings["model_point_size"], marker=style["marker"],
                                   color=style["color"], edgecolors="white", linewidths=0.55,
                                   alpha=settings["model_alpha"], zorder=5, label=style["label"])
            if clash_indices:
                scatter_ax.scatter(coords[clash_indices, 0], coords[clash_indices, 1],
                                   s=settings["model_point_size"], marker=style["marker"],
                                   facecolors="none", edgecolors=style["color"], linewidths=1.0,
                                   alpha=settings["model_alpha"], zorder=5)
                legend_extra_handles.append(Line2D(
                    [], [], marker=style["marker"], linestyle="", markerfacecolor="none",
                    markeredgecolor=style["color"], markersize=7,
                    label="BondFlow with detected clashes",
                ))
            continue
        scatter_ax.scatter(coords[indices, 0], coords[indices, 1], s=settings["model_point_size"], marker=style["marker"],
                           color=style["color"], edgecolors="white", linewidths=0.55,
                           alpha=settings["model_alpha"], zorder=5, label=style["label"])
    callout_indices = callout_sides["left"] + callout_sides["right"]
    callout_points = np.asarray([coords[index] for index in callout_indices], dtype=float)
    callout_colors = settings["callout_colors"]
    if callout_colors is None:
        scatter_ax.scatter(callout_points[:, 0], callout_points[:, 1],
                           s=settings["callout_ring_size"], marker="o", facecolors="none",
                           edgecolors=settings["callout_color"], linewidths=0.95, zorder=8)
    else:
        for index in callout_indices:
            scatter_ax.scatter(coords[index, 0], coords[index, 1],
                               s=settings["callout_ring_size"], marker="o", facecolors="none",
                               edgecolors=callout_colors.get(index, settings["callout_color"]),
                               linewidths=0.95, zorder=8)
    scatter_ax.set_xlabel("PCA 1", fontsize=11, labelpad=8)
    scatter_ax.set_ylabel("PCA 2", fontsize=10, labelpad=8)
    scatter_ax.yaxis.label.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 2})
    scatter_ax.grid(color="#E5E7EB", linewidth=0.55, alpha=0.65)
    scatter_ax.set_facecolor("white")
    for spine in scatter_ax.spines.values():
        spine.set_visible(False)
    scatter_ax.tick_params(length=0, colors="#6B7280")
    handles = [Line2D([], [], marker="o", linestyle="", color=settings["pdb_legend_color"], alpha=pdb_alpha,
                      markersize=5, label=settings["pdb_label"])]
    legend_models = [name for name in MODEL_SOURCES
                     if name != "bondflow" or settings["show_bondflow"]]
    handles += [Line2D([], [], marker=styles[name]["marker"], linestyle="",
                       markerfacecolor=styles[name]["color"], markeredgecolor="white",
                       markersize=7, label=styles[name]["label"])
                for name in legend_models]
    handles += legend_extra_handles
    scatter_ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=8.5,
                      handletextpad=0.6, borderpad=0.2)
    scalar = ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, cax=colorbar_ax, ticks=np.arange(maximum_beta + 1))
    colorbar.ax.set_title(settings["colorbar_title"], fontsize=8, pad=4)
    colorbar.ax.tick_params(labelsize=7, length=2, colors="#6B7280")
    if set(callout_indices) != set(cartoon_images):
        raise ValueError("Callout image keys must match the callout point indices")
    for ax in left_axes + right_axes:
        ax.set_axis_off()
    for side, axes, x_anchor in (("left", left_axes, 1.0), ("right", right_axes, 0.0)):
        side_indices = callout_sides[side]
        if len(side_indices) == 1:
            side_axes = [axes[1]]
        elif len(side_indices) == 2:
            side_axes = [axes[0], axes[2]]
        else:
            side_axes = axes[:len(side_indices)]
        for ax, index in zip(side_axes, side_indices):
            image = Image.open(cartoon_images[index]).convert("RGBA")
            ax.imshow(image)
            ax.set_axis_off()
            if settings["show_callout_labels"]:
                label_overrides = settings["callout_label_overrides"] or {}
                if index in label_overrides:
                    label = str(label_overrides[index])
                elif records[index].get("source") == "natural":
                    label = f"PDB {records[index].get('id', '')} · β₁={beta[index]}"
                else:
                    model_label = styles.get(records[index].get("source"), {}).get("label", "Model")
                    label = f"{model_label} · {records[index].get('topology_type', 'unknown')}"
                ax.set_title(label, fontsize=7.1, color="#374151", pad=1)
            # Use the exact same data-space coordinate as the callout ring.
            point = np.asarray(coords[index], dtype=float)
            connection = ConnectionPatch(
                xyA=point, coordsA=scatter_ax.transData,
                xyB=(x_anchor, 0.5), coordsB=ax.transAxes,
                color=(settings["callout_color"] if callout_colors is None else
                       callout_colors.get(index, settings["callout_color"])),
                linewidth=settings["leader_line_width"],
                alpha=settings["leader_alpha"],
                shrinkA=0.0, shrinkB=0.0,
                zorder=6, clip_on=False,
            )
            scatter_ax.add_artist(connection)
    fig.text(0.5, 0.985, settings["title"], ha="center", va="top",
             fontsize=13, color="#374151")
    _save_figure(fig, output, settings["figure_stem"])
    plt.close(fig)


def replot_saved_landscape(output_root):
    """Re-render the existing PCA map without refitting or changing coordinates."""
    output = Path(output_root).resolve()
    records = [json.loads(line) for line in (output / "pca_records.jsonl").read_text().splitlines()
               if line.strip()]
    with np.load(output / "pca_features.npz") as cache:
        coords = cache["coords"].copy()
        row_index = cache["row_index"].copy()
    if not np.array_equal(row_index, np.arange(len(records))) or coords.shape != (len(records), 2):
        raise ValueError("Saved PCA records and coordinates are not aligned")
    representatives = [json.loads(line) for line in
                       (output / "representatives.jsonl").read_text().splitlines() if line.strip()]
    model_reps = {source: [int(row["row_index"]) for row in representatives
                           if row["source"] == source] for source in MODEL_SOURCES}
    if any(len(indices) != 25 for indices in model_reps.values()):
        raise ValueError("Saved representative list does not have 25 rows per model")
    annotate_structure_clashes(records, workers=32)
    write_jsonl(records, output / "pca_records.jsonl")
    bondflow = [index for index, record in enumerate(records)
                if record.get("source") == "bondflow"]
    callout_sides = select_bondflow_callouts(records, coords, bondflow, n=6)
    inset_indices = callout_sides["left"] + callout_sides["right"]
    cartoon_images = render_pymol_cartoon_images(records, inset_indices, output)
    plot_landscape(records, coords, model_reps, callout_sides, cartoon_images, output)
    summary_path = output / "pca_model_summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update({
        "inset_count": len(inset_indices),
        "inset_ids": [records[index].get("id", "") for index in inset_indices],
        "inset_layout": {side: [records[index].get("id", "") for index in indices]
                         for side, indices in callout_sides.items()},
        "structure_renderer": "Open-source PyMOL 3.1 Cartoon with explicit sidechain crosslink sticks",
        "pdb_beta_colorbar": "Independent cycle rank beta1 with an opaque multi-hue viridis gradient",
        "pdb_point_alpha": 0.5,
        "bondflow_callout_clash_policy": "No nonbonded heavy-atom pair below 0.75 of summed van der Waals radii; same/adjacent residues and declared bonds excluded",
        "pdb_beta_palette": pdb_beta_palette(max(1, max((record.get("beta1", 0)
            for record in records if record.get("source") == "natural"), default=0) + 1)),
        "coordinate_policy": "Reused saved PCA coordinates; no refit",
    })
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def export_rows(records, coords, representative_indices, output):
    with (Path(output) / "pca_coordinates.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row_index", "id", "source", "length", "topology_type", "topology_status",
                         "chemically_valid", "beta1", "pca1", "pca2", "representative"])
        selected = {index for indices in representative_indices.values() for index in indices}
        for index, (record, xy) in enumerate(zip(records, coords)):
            writer.writerow([index, record.get("id", ""), record.get("source", ""), record.get("length", ""),
                             record.get("topology_type", ""), record.get("topology_status", ""),
                             bool(record.get("chemically_valid", record.get("valid", False))),
                             int(record.get("beta1", independent_cycle_rank(record))), float(xy[0]),
                             float(xy[1]), index in selected])


def run_pipeline(reference_root, reference_joint, bondflow_root, rf_manifest, boltzgen_manifest,
                 output_root, workers=32, weight=0.5, random_state=0):
    output = Path(output_root).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    started = time.monotonic()
    records, topology, shape, summary, bondflow_all = build_dataset(
        reference_root, reference_joint, bondflow_root, rf_manifest, boltzgen_manifest, workers=workers)
    features, weight_meta = weighted_pca_features(topology, shape, weight=weight)
    with threadpool_limits(limits=1):
        pca = PCA(n_components=2, random_state=random_state)
        coords = pca.fit_transform(features)
    for record, xy in zip(records, coords):
        record["beta1"] = independent_cycle_rank(record)
        record["pca1"], record["pca2"] = float(xy[0]), float(xy[1])
    annotate_structure_clashes(records, workers=workers)
    model_reps = select_model_representatives(records, coords, n_per_source=25,
                                              random_state=random_state)
    callout_sides = select_bondflow_callouts(
        records, coords,
        [index for index, record in enumerate(records) if record.get("source") == "bondflow"],
        n=6,
    )
    inset_indices = callout_sides["left"] + callout_sides["right"]
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, output / "pca_records.jsonl")
    write_jsonl(bondflow_all, output / "bondflow_candidates.jsonl")
    np.savez_compressed(output / "pca_features.npz", topology=topology.astype(np.float32),
                        shape=shape.astype(np.float32), weighted=features,
                        coords=coords, row_index=np.arange(len(records)))
    export_rows(records, coords, model_reps, output)
    representative_rows = []
    for source, indices in model_reps.items():
        for rank, index in enumerate(indices, 1):
            representative_rows.append({"source": source, "rank": rank, "row_index": index,
                                         "id": records[index].get("id", ""),
                                         "structure_path": records[index].get("structure_path", ""),
                                         "pca1": float(coords[index, 0]), "pca2": float(coords[index, 1]),
                                         "topology_type": records[index].get("topology_type", ""),
                                         "beta1": int(records[index]["beta1"])})
    write_jsonl(representative_rows, output / "representatives.jsonl")
    cartoon_images = render_pymol_cartoon_images(records, inset_indices, output)
    plot_landscape(records, coords, model_reps, callout_sides, cartoon_images, output)
    summary.update({
        "weight": weight, "weight_metadata": weight_meta,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "n_records": len(records), "n_pdb": sum(r.get("source") == "natural" for r in records),
        "representative_counts": {source: len(indices) for source, indices in model_reps.items()},
        "inset_count": len(inset_indices),
        "inset_ids": [records[index].get("id", "") for index in inset_indices],
        "inset_layout": {side: [records[index].get("id", "") for index in indices]
                         for side, indices in callout_sides.items()},
        "structure_renderer": "Open-source PyMOL 3.1 Cartoon with explicit sidechain crosslink sticks",
        "pdb_beta_colorbar": "Independent cycle rank beta1 with an opaque multi-hue viridis gradient",
        "pdb_point_alpha": 0.5,
        "bondflow_callout_clash_policy": "No nonbonded heavy-atom pair below 0.75 of summed van der Waals radii; same/adjacent residues and declared bonds excluded",
        "pca": {"n_components": 2, "random_state": random_state, "feature_weight": "sqrt(w), sqrt(1-w)"},
        "seconds": time.monotonic() - started,
        "source_styles": MODEL_STYLES,
        "pdb_beta_palette": pdb_beta_palette(max(1, max((r.get("beta1", 0) for r in records if r.get("source") == "natural"), default=0) + 1)),
    })
    (output / "pca_model_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    project = Path(__file__).resolve().parents[4]
    default_output = project / "outputs/peptide_landscape_pca_models_20261205_final_valid"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path,
                        default=project / "outputs/peptide_landscape_monomer_20261203_20261204")
    parser.add_argument("--reference-joint", type=Path,
                        default=project / "outputs/peptide_landscape_monomer_20261203_20261204/joint_umap_n100_md03_spectral_e800")
    parser.add_argument("--bondflow-root", type=Path,
                        default=project / "BondFlow/experiment/monomer_20261203/post_refine")
    parser.add_argument("--rf-manifest", type=Path)
    parser.add_argument("--boltzgen-manifest", type=Path)
    parser.add_argument("--output-root", type=Path, default=default_output)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument("--replot-figure", action="store_true",
                        help="Re-render the saved PCA coordinates and representative structures")
    args = parser.parse_args(argv)
    if args.replot_figure:
        print(json.dumps(replot_saved_landscape(args.output_root), indent=2), flush=True)
        return
    if args.rf_manifest is None or args.boltzgen_manifest is None:
        parser.error("--rf-manifest and --boltzgen-manifest are required for a new PCA run")
    if args.workers < 1 or not 0 <= args.weight <= 1:
        parser.error("workers must be positive and weight must be in [0, 1]")
    summary = run_pipeline(args.reference_root, args.reference_joint, args.bondflow_root,
                           args.rf_manifest, args.boltzgen_manifest, args.output_root,
                           workers=args.workers, weight=args.weight)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
