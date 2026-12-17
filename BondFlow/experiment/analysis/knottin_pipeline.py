#!/usr/bin/env python3
"""
Complete pipeline for generating and evaluating knottin binders with disulfide bonds.

Pipeline steps:
1. Generate knottin binders using Sampler (conda apm_env)
2. Evaluate with PyRosetta (energy + SAP, conda analysis)
3. Extract target chain, run HighFold prediction, calculate scRMSD (backbone RMSD), sidechain RMSD and PLDDT
4. Aggregate all metrics to CSV
5. Filter by thresholds and copy passed structures
"""
import sys
# 强制重定向 stdout 到无缓存模式
sys.stdout.reconfigure(line_buffering=True)
import os
import sys
import glob
import argparse
import subprocess
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
from Bio import PDB
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1
import json
import multiprocessing
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# Configure Python to use unbuffered output for real-time printing
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None
sys.stderr.reconfigure(line_buffering=True) if hasattr(sys.stderr, 'reconfigure') else None

# Add project root to path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get("BOND_FLOW_ROOT", os.path.abspath(os.path.join(SCRIPT_DIR, "../../..")))
CONDA_EXECUTABLE = os.environ.get("BOND_FLOW_CONDA_EXE", "conda")
sys.path.insert(0, PROJECT_ROOT)

# Import evaluation modules
from BondFlow.experiment.analysis.energy import batch_energy, _collect_pdb_like_files
from BondFlow.experiment.analysis.knottin_distributed import (
    canonical_name, energy_cache_complete, record_errors,
)
from BondFlow.experiment.analysis.calc_sap import (
    calculate_sap_metrics,
    extract_chain,
    detect_disulfides_safe,
    worker_init,
)
from BondFlow.experiment.analysis.evaluate_knottins import (
    get_structure_info,
    get_best_plddt_and_structure,
)

# HighFold paths
COLABFOLD_ENV_PATH = os.path.join(PROJECT_ROOT, "HighFold2/localcolabfold/colabfold-conda")
COLABFOLD_BIN = os.path.join(COLABFOLD_ENV_PATH, "bin/colabfold_batch")
COLABFOLD_SEARCH_BIN = os.path.join(COLABFOLD_ENV_PATH, "bin/colabfold_search")
COLABFOLD_DATA_DIR = os.path.join(PROJECT_ROOT, "HighFold2/localcolabfold/colabfold")
# Try to determine conda environment name
# Option 1: If COLABFOLD_ENV_PATH is a conda env, try to get its name
# Option 2: Use conda run -p <path> to use the environment by path
# Option 3: Use the environment's python directly
COLABFOLD_ENV_NAME = os.path.basename(COLABFOLD_ENV_PATH)  # e.g., "colabfold-conda"
# Alternative: use conda run -p for path-based activation
USE_CONDA_RUN = True  # Set to False to use direct path execution

RESULT_BACKUPS_DONE = set()
COMPLEX_METRIC_COLUMNS = [
    "Complex_iPTM",
    "Complex_pTM",
    "Complex_PLDDT",
    "Complex_IPAE_mean",
    "Complex_IPAE_min",
    "Complex_IPAE_median",
]
COMPLEX_CORE_METRIC_COLUMNS = [
    "Complex_iPTM",
    "Complex_IPAE_mean",
    "Complex_IPAE_min",
    "Complex_IPAE_median",
]


def backup_existing_file(file_path, reason="result"):
    """Back up an existing output file once per run before overwriting it."""
    if not file_path or not os.path.exists(file_path):
        return None
    abs_path = os.path.abspath(file_path)
    if abs_path in RESULT_BACKUPS_DONE:
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = os.environ.get("SLURM_PROCID") or str(os.getpid())
    backup_path = f"{file_path}.bak_{timestamp}_{run_id}"
    counter = 1
    while os.path.exists(backup_path):
        backup_path = f"{file_path}.bak_{timestamp}_{run_id}_{counter}"
        counter += 1

    shutil.copy2(file_path, backup_path)
    RESULT_BACKUPS_DONE.add(abs_path)
    print(f"[Backup] Existing {reason} file backed up: {backup_path}", flush=True)
    return backup_path


def backup_existing_result_files(output_dir):
    """Back up pipeline CSV outputs before this run can update them."""
    for filename in ["all_metrics.csv", "passed_structures.csv"]:
        backup_existing_file(os.path.join(output_dir, filename), reason="pipeline result")
    for node_csv in sorted(glob.glob(os.path.join(output_dir, "all_metrics_node_*.csv"))):
        backup_existing_file(node_csv, reason="node result")


def _get_parser(file_path):
    """Get appropriate parser (PDB or MMCIF) based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".cif", ".mmcif"]:
        return MMCIFParser(QUIET=True)
    else:
        return PDB.PDBParser(QUIET=True)


def extract_chain_a_pdb(input_pdb, output_pdb, chain_id="A"):
    """Extract specified chain from PDB/CIF file and save to new PDB file.

    For CIF files, uses auth_asym_id (what users expect) instead of label_asym_id
    (what BioPython uses by default).
    """
    ext = os.path.splitext(input_pdb)[1].lower()
    target_chain = None

    # For CIF files, we need to handle auth_asym_id vs label_asym_id
    if ext in [".cif", ".mmcif"]:
        try:
            # Parse CIF and get the mmcif_dict to access auth_asym_id
            parser = MMCIFParser(QUIET=True)
            structure = parser.get_structure('struct', input_pdb)
            mmcif_dict = parser._mmcif_dict
            model = structure[0]

            # Get auth_asym_id mapping (this is what users expect)
            if '_atom_site.auth_asym_id' in mmcif_dict:
                auth_asym_ids = mmcif_dict['_atom_site.auth_asym_id']
                label_asym_ids = mmcif_dict.get('_atom_site.label_asym_id', [])

                # Find which label_asym_id corresponds to the requested auth_asym_id
                # Create mapping: find atoms that belong to the requested auth_asym_id
                atom_indices = []
                for i, auth_id in enumerate(auth_asym_ids):
                    if str(auth_id).strip() == str(chain_id).strip():
                        atom_indices.append(i)

                if not atom_indices:
                    print(f"Warning: Chain {chain_id} (auth_asym_id) not found in {input_pdb}")
                    return False

                # Get the label_asym_id for the first matching atom
                first_idx = atom_indices[0]
                label_chain_id = label_asym_ids[first_idx] if first_idx < len(label_asym_ids) else None

                # Find chain by label_asym_id in structure
                if label_chain_id:
                    for chain in model:
                        if chain.id == label_chain_id:
                            target_chain = chain
                            break

                if target_chain is None:
                    print(f"Warning: Chain {chain_id} (auth_asym_id) found but corresponding label_asym_id chain not found in structure")
                    return False

                # Rename chain to use auth_asym_id for consistency
                target_chain.id = chain_id
            else:
                # Fallback: use standard parsing
                for chain in model:
                    if chain.id == chain_id:
                        target_chain = chain
                        break

                if target_chain is None:
                    print(f"Warning: Chain {chain_id} not found in {input_pdb}")
                    return False
        except Exception as e:
            print(f"Error extracting chain {chain_id} from CIF {input_pdb}: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        # For PDB files, use standard parsing
        parser = PDB.PDBParser(QUIET=True)
        try:
            structure = parser.get_structure('struct', input_pdb)
            model = structure[0]

            # Find chain
            for chain in model:
                if chain.id == chain_id:
                    target_chain = chain
                    break

            if target_chain is None:
                print(f"Warning: Chain {chain_id} not found in {input_pdb}")
                return False
        except Exception as e:
            print(f"Error extracting chain {chain_id} from {input_pdb}: {e}")
            return False

    # Create new structure with only the target chain
    io = PDB.PDBIO()
    try:
        new_structure = PDB.Structure.Structure('knottin')
        new_model = PDB.Model.Model(0)
        new_model.add(target_chain)
        new_structure.add(new_model)

        # Save
        io.set_structure(new_structure)
        io.save(output_pdb)
        return True
    except Exception as e:
        print(f"Error saving extracted chain {chain_id} to {output_pdb}: {e}")
        return False


def get_sequence_from_pdb(pdb_path):
    """Extract amino acid sequence from PDB/CIF file."""
    parser = _get_parser(pdb_path)
    try:
        structure = parser.get_structure('struct', pdb_path)
        model = structure[0]
        chain = list(model)[0]  # Get first chain

        seq = ""
        for residue in chain.get_residues():
            if PDB.is_aa(residue, standard=True):
                seq += seq1(residue.get_resname())
        return seq
    except Exception as e:
        print(f"Error extracting sequence from {pdb_path}: {e}")
        return None


def calculate_sc_rmsd(ref_pdb, pred_pdb):
    """Calculate Self-Consistency RMSD (backbone RMSD) between reference and predicted structures.

    scRMSD typically refers to backbone RMSD (N, CA, C, O atoms).
    """
    ref_parser = _get_parser(ref_pdb)
    pred_parser = _get_parser(pred_pdb)

    try:
        ref_structure = ref_parser.get_structure('ref', ref_pdb)
        pred_structure = pred_parser.get_structure('pred', pred_pdb)

        ref_model = ref_structure[0]
        pred_model = pred_structure[0]

        ref_chain = list(ref_model)[0]
        pred_chain = list(pred_model)[0]

        ref_residues = [r for r in ref_chain.get_residues() if PDB.is_aa(r, standard=True)]
        pred_residues = [r for r in pred_chain.get_residues() if PDB.is_aa(r, standard=True)]

        if len(ref_residues) != len(pred_residues):
            print(f"  [WARNING] Residue count mismatch for scRMSD: ref={len(ref_residues)}, pred={len(pred_residues)}", flush=True)
            return None

        # Collect backbone atoms (N, CA, C, O) for alignment
        backbone_atoms = {'N', 'CA', 'C', 'O'}  # Standard backbone atoms
        bb_atoms_ref = []
        bb_atoms_pred = []

        for r1, r2 in zip(ref_residues, pred_residues):
            for atom_name in backbone_atoms:
                if atom_name in r1 and atom_name in r2:
                    bb_atoms_ref.append(r1[atom_name])
                    bb_atoms_pred.append(r2[atom_name])

        if len(bb_atoms_ref) < 3:
            print(f"  [WARNING] Insufficient backbone atoms for scRMSD alignment: {len(bb_atoms_ref)} < 3", flush=True)
            return None

        # Align by backbone atoms (N, CA, C, O) - more appropriate for backbone RMSD
        # This ensures alignment uses the same atoms as RMSD calculation
        superimposer = PDB.Superimposer()
        superimposer.set_atoms(bb_atoms_ref, bb_atoms_pred)
        superimposer.apply(pred_model.get_atoms())  # This modifies pred_model coordinates in place

        # Calculate backbone RMSD (N, CA, C, O atoms) - this is scRMSD
        # After alignment, bb_atoms_pred coordinates are already aligned
        # We can use the same atom lists since superimposer.apply() modified them in place
        if len(bb_atoms_ref) == 0:
            print(f"  [WARNING] No backbone atoms found for scRMSD calculation", flush=True)
            return None

        # Calculate RMSD using aligned coordinates
        coords_ref = np.array([atom.coord for atom in bb_atoms_ref])
        coords_pred = np.array([atom.coord for atom in bb_atoms_pred])  # Already aligned

        rmsd = np.sqrt(np.mean(np.sum((coords_ref - coords_pred)**2, axis=1)))
        return float(rmsd)

    except Exception as e:
        print(f"  [ERROR] Exception calculating scRMSD: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return None


def is_backbone_atom(atom_name):
    """
    Check if an atom name is a standard backbone atom.

    Args:
        atom_name: Atom name (e.g., "C", "N", "CA", "O", "CB")

    Returns:
        bool: True if it's a backbone atom
    """
    backbone_atoms = {"N", "CA", "C", "O", "H", "HA", "HA2", "HA3"}
    # Remove any leading/trailing spaces and check
    atom_clean = atom_name.strip().upper()
    return atom_clean in backbone_atoms


def is_standard_peptide_bond(atom1, atom2, res1, res2, resnum1, resnum2, chain1, chain2):
    """
    Check if a C-N bond is a standard peptide bond between adjacent residues.

    Args:
        atom1, atom2: Atom names
        res1, res2: Residue names
        resnum1, resnum2: Residue numbers (as strings, may contain insertion codes)
        chain1, chain2: Chain IDs

    Returns:
        bool: True if it's a standard peptide bond
    """
    # Standard peptide bond: C (carboxyl) of residue i to N (amino) of residue i+1
    # Both atoms should be backbone atoms, and residues should be adjacent
    if chain1 != chain2:
        return False

    # Check if both are backbone atoms
    if not (is_backbone_atom(atom1) and is_backbone_atom(atom2)):
        return False

    # Check if it's C-N or N-C
    if not ((atom1.strip().upper() == "C" and atom2.strip().upper() == "N") or
            (atom1.strip().upper() == "N" and atom2.strip().upper() == "C")):
        return False

    # Try to parse residue numbers (handle insertion codes)
    try:
        # Extract numeric part (remove insertion codes like "46A")
        num1 = int(''.join(filter(str.isdigit, resnum1)) or '0')
        num2 = int(''.join(filter(str.isdigit, resnum2)) or '0')
        # Standard peptide bond: adjacent residues (difference of 1)
        return abs(num1 - num2) == 1
    except (ValueError, TypeError):
        # If parsing fails, assume it's not a standard peptide bond
        return False


def parse_link_records(pdb_path, chain_id=None):
    """
    Parse LINK records from a PDB file and categorize bonds.

    Supports both backbone and sidechain amide/lactone bonds.

    Args:
        pdb_path: Path to PDB file
        chain_id: Optional chain ID to filter links (if None, counts all chains)

    Returns:
        dict with keys:
            - 'disulfide': count of disulfide bonds (SG-SG)
            - 'amide': count of amide bonds (C-N, includes both backbone and sidechain)
            - 'lactone': count of lactone bonds (C-O, includes both backbone and sidechain)
            - 'covalent': total count of covalent bonds (disulfide + amide + lactone)
            - 'total': total count of all LINK records
            - 'all_links': list of all link records as dicts
    """
    result = {
        'disulfide': 0,
        'amide': 0,
        'lactone': 0,
        'covalent': 0,  # Total covalent bonds (disulfide + amide + lactone)
        'total': 0,
        'all_links': []
    }

    try:
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith("LINK"):
                    # PDB LINK record format (PDB 3.3 specification):
                    # LINK        atom1  res1 chain1 resnum1     atom2  res2 chain2 resnum2
                    # Example:    LINK         SG   CYS A  46                SG   CYS A  50
                    # Columns:    12-15  17-19  21   22-25       42-45  47-49  51   52-55
                    if len(line) < 56:
                        continue

                    # First atom
                    atom1 = line[12:16].strip().upper() if len(line) > 15 else ""  # 12-15 (4 chars)
                    res1 = line[17:20].strip() if len(line) > 19 else ""          # 17-19 (3 chars)
                    chain1 = line[21:22].strip() if len(line) > 21 else ""        # 21 (1 char)
                    resnum1 = line[22:26].strip() if len(line) > 25 else ""       # 22-25 (4 chars)

                    # Second atom
                    atom2 = line[42:46].strip().upper() if len(line) > 45 else ""  # 42-45 (4 chars)
                    res2 = line[47:50].strip() if len(line) > 49 else ""          # 47-49 (3 chars)
                    chain2 = line[51:52].strip() if len(line) > 51 else ""        # 51 (1 char)
                    resnum2 = line[52:56].strip() if len(line) > 55 else ""       # 52-55 (4 chars)

                    # Filter by chain_id if specified
                    if chain_id is not None:
                        if chain1 != chain_id and chain2 != chain_id:
                            continue

                    link_info = {
                        'atom1': atom1,
                        'res1': res1,
                        'chain1': chain1,
                        'resnum1': resnum1,
                        'atom2': atom2,
                        'res2': res2,
                        'chain2': chain2,
                        'resnum2': resnum2
                    }
                    result['all_links'].append(link_info)
                    result['total'] += 1

        # Deduplicate links: same bond may appear multiple times in PDB file
        # Create a set of unique bonds (considering both directions A-B and B-A as the same)
        unique_links = {}
        for link in result['all_links']:
            # Create a canonical key (smaller tuple first to handle both directions)
            key1 = (link['atom1'], link['res1'], link['chain1'], link['resnum1'],
                    link['atom2'], link['res2'], link['chain2'], link['resnum2'])
            key2 = (link['atom2'], link['res2'], link['chain2'], link['resnum2'],
                    link['atom1'], link['res1'], link['chain1'], link['resnum1'])
            unique_key = min(key1, key2)  # Use smaller tuple for canonical representation

            # Keep the first occurrence
            if unique_key not in unique_links:
                unique_links[unique_key] = link

        # Update all_links to only contain unique links
        result['all_links'] = list(unique_links.values())
        result['total'] = len(result['all_links'])

        # Now categorize unique bonds
        # Helper functions
        def is_carbon_atom(atom_name):
            return atom_name.startswith("C") and atom_name != "CA"

        def is_nitrogen_atom(atom_name):
            return atom_name.startswith("N")

        def is_oxygen_atom(atom_name):
            return atom_name.startswith("O")

        # Categorize each unique bond
        for link in result['all_links']:
            atom1 = link['atom1']
            atom2 = link['atom2']
            res1 = link['res1']
            res2 = link['res2']
            resnum1 = link['resnum1']
            resnum2 = link['resnum2']
            chain1 = link['chain1']
            chain2 = link['chain2']

            atom1_clean = atom1.strip().upper()
            atom2_clean = atom2.strip().upper()

            # Disulfide bond: SG-SG
            if atom1_clean == "SG" and atom2_clean == "SG":
                result['disulfide'] += 1
                result['covalent'] += 1
            # Amide bond: C-N or N-C (includes both backbone and sidechain)
            elif (is_carbon_atom(atom1_clean) and is_nitrogen_atom(atom2_clean)) or \
                 (is_nitrogen_atom(atom1_clean) and is_carbon_atom(atom2_clean)):
                # Check if it's a standard peptide bond (backbone C-N between adjacent residues)
                if not is_standard_peptide_bond(atom1, atom2, res1, res2, resnum1, resnum2, chain1, chain2):
                    result['amide'] += 1
                    result['covalent'] += 1
            # Lactone bond (ester bond): C-O or O-C (includes both backbone and sidechain)
            elif (is_carbon_atom(atom1_clean) and is_oxygen_atom(atom2_clean)) or \
                 (is_oxygen_atom(atom1_clean) and is_carbon_atom(atom2_clean)):
                # Count as lactone if between different residues or different chains
                if resnum1 != resnum2 or chain1 != chain2:
                    result['lactone'] += 1
                    result['covalent'] += 1
                # Also count if it's in the same residue but not backbone atoms
                elif not (is_backbone_atom(atom1) and is_backbone_atom(atom2)):
                    result['lactone'] += 1
                    result['covalent'] += 1
    except Exception as e:
        print(f"  [WARNING] Error parsing LINK records from {pdb_path}: {e}", flush=True)
        return result

    return result


def filter_by_link_requirements(pdb_files, min_disulfide=0, min_amide=0, min_lactone=0, min_covalent=0, chain_id=None):
    """
    Filter PDB files based on LINK record requirements.

    Args:
        pdb_files: List of PDB file paths
        min_disulfide: Minimum number of disulfide bonds required
        min_amide: Minimum number of amide bonds required
        min_lactone: Minimum number of lactone bonds required
        min_covalent: Minimum total number of covalent bonds (disulfide + amide + lactone) required
        chain_id: Optional chain ID to filter links

    Returns:
        tuple: (filtered_pdb_files, filtered_out_info)
            - filtered_pdb_files: List of PDB files that pass the filter
            - filtered_out_info: List of dicts with info about filtered out files
    """
    filtered_pdb_files = []
    filtered_out_info = []

    print(f"\nFiltering structures by LINK requirements:", flush=True)
    print(f"  Minimum disulfide bonds: {min_disulfide}", flush=True)
    print(f"  Minimum amide bonds: {min_amide}", flush=True)
    print(f"  Minimum lactone bonds: {min_lactone}", flush=True)
    print(f"  Minimum total covalent bonds: {min_covalent}", flush=True)
    if chain_id:
        print(f"  Filtering links for chain: {chain_id}", flush=True)
    print("", flush=True)

    for pdb_file in pdb_files:
        pdb_name = os.path.basename(pdb_file)
        link_info = parse_link_records(pdb_file, chain_id=chain_id)

        passes = True
        reasons = []

        if link_info['disulfide'] < min_disulfide:
            passes = False
            reasons.append(f"disulfide bonds ({link_info['disulfide']} < {min_disulfide})")

        if link_info['amide'] < min_amide:
            passes = False
            reasons.append(f"amide bonds ({link_info['amide']} < {min_amide})")

        if link_info['lactone'] < min_lactone:
            passes = False
            reasons.append(f"lactone bonds ({link_info['lactone']} < {min_lactone})")

        if link_info['covalent'] < min_covalent:
            passes = False
            reasons.append(f"total covalent bonds ({link_info['covalent']} < {min_covalent})")

        if passes:
            filtered_pdb_files.append(pdb_file)
            print(f"  ✓ {pdb_name}: disulfide={link_info['disulfide']}, amide={link_info['amide']}, lactone={link_info['lactone']}, total_covalent={link_info['covalent']}", flush=True)
        else:
            filtered_out_info.append({
                'pdb': pdb_name,
                'disulfide': link_info['disulfide'],
                'amide': link_info['amide'],
                'lactone': link_info['lactone'],
                'covalent': link_info['covalent'],
                'reasons': ', '.join(reasons)
            })
            print(f"  ✗ {pdb_name}: Filtered out - {', '.join(reasons)}", flush=True)

    print(f"\nFiltering complete: {len(filtered_pdb_files)}/{len(pdb_files)} structures passed", flush=True)
    if filtered_out_info:
        print(f"  {len(filtered_out_info)} structures filtered out", flush=True)

    return filtered_pdb_files, filtered_out_info


def calculate_sidechain_rmsd(ref_pdb, pred_pdb):
    """Calculate sidechain RMSD between reference and predicted structures."""
    ref_parser = _get_parser(ref_pdb)
    pred_parser = _get_parser(pred_pdb)

    try:
        ref_structure = ref_parser.get_structure('ref', ref_pdb)
        pred_structure = pred_parser.get_structure('pred', pred_pdb)

        ref_model = ref_structure[0]
        pred_model = pred_structure[0]

        ref_chain = list(ref_model)[0]
        pred_chain = list(pred_model)[0]

        ref_residues = [r for r in ref_chain.get_residues() if PDB.is_aa(r, standard=True)]
        pred_residues = [r for r in pred_chain.get_residues() if PDB.is_aa(r, standard=True)]

        if len(ref_residues) != len(pred_residues):
            print(f"  [WARNING] Residue count mismatch for sidechain RMSD: ref={len(ref_residues)}, pred={len(pred_residues)}", flush=True)
            return None

        # Align by CA atoms first
        ref_ca = []
        pred_ca = []
        for r1, r2 in zip(ref_residues, pred_residues):
            if 'CA' in r1 and 'CA' in r2:
                ref_ca.append(r1['CA'])
                pred_ca.append(r2['CA'])

        if len(ref_ca) < 3:
            print(f"  [WARNING] Insufficient CA atoms for sidechain RMSD alignment: {len(ref_ca)} < 3", flush=True)
            return None

        superimposer = PDB.Superimposer()
        superimposer.set_atoms(ref_ca, pred_ca)
        superimposer.apply(pred_model.get_atoms())

        # Calculate sidechain RMSD (all non-backbone atoms)
        sc_atoms_ref = []
        sc_atoms_pred = []
        backbone_atoms = {'N', 'CA', 'C', 'O', 'H', 'HA'}

        for r1, r2 in zip(ref_residues, pred_residues):
            for atom1 in r1:
                if atom1.name not in backbone_atoms:
                    if atom1.name in r2:
                        sc_atoms_ref.append(atom1)
                        sc_atoms_pred.append(r2[atom1.name])

        if len(sc_atoms_ref) == 0:
            print(f"  [WARNING] No sidechain atoms found for sidechain RMSD calculation", flush=True)
            return None

        # Calculate RMSD
        coords_ref = np.array([atom.coord for atom in sc_atoms_ref])
        coords_pred = np.array([atom.coord for atom in sc_atoms_pred])

        rmsd = np.sqrt(np.mean(np.sum((coords_ref - coords_pred)**2, axis=1)))
        return float(rmsd)

    except Exception as e:
        print(f"  [ERROR] Exception calculating sidechain RMSD: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return None


def preload_msa_database(db_path, wait_seconds=10):
    """
    Preload MSA database into memory using vmtouch for faster access.

    Args:
        db_path: Path to the MSA database directory
        wait_seconds: Number of seconds to wait after starting vmtouch daemon for initial loading (default: 10)
    """
    if not db_path or not os.path.exists(db_path):
        print(f"Warning: Database path {db_path} does not exist, skipping preload", flush=True)
        return False

    print(f"Preloading MSA database from {db_path}...", flush=True)
    try:
        # Find all .idx and .ffindex files
        find_cmd = [
            "find", db_path,
            "-name", "*.idx", "-o", "-name", "*.ffindex"
        ]
        find_process = subprocess.Popen(
            find_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        stdout, stderr = find_process.communicate()

        if find_process.returncode != 0:
            print(f"Warning: Failed to find database files: {stderr.decode()}", flush=True)
            return False

        files = stdout.decode().strip().split('\n')
        files = [f for f in files if f]  # Remove empty strings

        if not files:
            print(f"Warning: No .idx or .ffindex files found in {db_path}", flush=True)
            return False

        # Use vmtouch to preload files
        # -d: daemon mode (runs in background)
        # -l: lock pages in memory
        # -t: touch files (load into memory)
        # -v: verbose output
        # Note: vmtouch is in the same conda environment as HighFold (colabfold-conda)
        vmtouch_cmd = [
            CONDA_EXECUTABLE, "run", "-p", COLABFOLD_ENV_PATH,
            "--no-capture-output",
            "vmtouch", "-v", "-t", "-d", "-l"
        ] + files

        print(f"Running vmtouch on {len(files)} database files (using HighFold conda environment)...", flush=True)

        # Run vmtouch in daemon mode - it should return quickly
        # We don't wait for it to complete, just start it and continue
        try:
            # Start vmtouch process and don't wait for it
            # In daemon mode, vmtouch will return quickly and continue in background
            vmtouch_process = subprocess.Popen(
                vmtouch_cmd,
                stdout=subprocess.DEVNULL,  # Discard output to avoid blocking
                stderr=subprocess.DEVNULL,
            )

            # Give it a moment to start (very short, just to ensure it launched)
            import time
            time.sleep(90)

            # Check if process is still running (if it crashed immediately, poll() returns exit code)
            return_code = vmtouch_process.poll()
            if return_code is None:
                # Process is still running (good, daemon started)
                print(f"vmtouch daemon started successfully (running in background)", flush=True)
                return True
            else:
                # Process finished immediately (might be an error, but could also be normal for daemon mode)
                print(f"vmtouch process finished with code {return_code} (daemon may have started)", flush=True)
                return True  # Assume it's OK, daemon might have started before exiting

        except Exception as e:
            print(f"  [vmtouch] Error starting vmtouch: {e}", flush=True)
            import traceback
            traceback.print_exc()
            return False

    except FileNotFoundError:
        print(f"Warning: vmtouch not found in PATH. Database preload skipped.", flush=True)
        print(f"  Install vmtouch or ensure it's in PATH for faster MSA searches.", flush=True)
        return False
    except Exception as e:
        print(f"Warning: Error during database preload: {e}", flush=True)
        return False


def run_highfold_for_sequence(seq, ss_pairs, is_cyclic, output_dir, gpu_id=0, msa_mode="single_sequence", msa_threads=None, max_msa=None, msa_db_path=None, num_recycle=None, num_samples=None):
    """
    Run HighFold prediction for a sequence using conda environment.

    Args:
        seq: Amino acid sequence
        ss_pairs: Disulfide bond pairs (1-based indices)
        is_cyclic: Whether the sequence is cyclic
        output_dir: Output directory for results
        gpu_id: GPU ID to use, or "cpu" for CPU mode
        msa_mode: MSA mode for colabfold (default: "single_sequence")
        msa_threads: Number of threads for MSA search (MMseqs2) per job
        max_msa: MSA depth in format "max-seq:max-extra-seq" (e.g., "512:5120")
        msa_db_path: Path to local MSA database (if provided, uses colabfold_search for local MSA)
        num_recycle: Number of recycle iterations (default: None, uses ColabFold default)
        num_samples: Number of model samples/predictions (default: None, uses ColabFold default, typically 1)
    """
    import uuid
    import subprocess

    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(output_dir, f"job_{job_id}")
    os.makedirs(job_dir, exist_ok=True)

    # Create fasta file (needed for colabfold_search, and as fallback for server-based search)
    fasta_path = os.path.join(job_dir, "input.fasta")
    with open(fasta_path, "w") as f:
        f.write(f">target\n{seq}\n")

    # Default input file is fasta (for server-based search)
    input_file = fasta_path

    # Build command with conda environment activation
    # Use conda run with environment path (-p) which is more reliable
    env = os.environ.copy()
    # Handle CPU mode: if gpu_id is "cpu", set CUDA_VISIBLE_DEVICES to empty string
    if gpu_id == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        # Ensure JAX uses CPU
        if "JAX_PLATFORMS" not in env:
            env["JAX_PLATFORMS"] = "cpu"
        print(f"  [CPU] Running HighFold in CPU mode", flush=True)
        # Note: JAX_CPU_THREADS will be set later, after MSA_THREADS (if any) is set
        # This ensures MSA search uses MSA_THREADS, while JAX prediction uses JAX_CPU_THREADS
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # Add the conda environment's bin to PATH as backup
    env["PATH"] = f"{COLABFOLD_ENV_PATH}/bin:{env.get('PATH', '')}"

    # XLA/JAX optimization for multi-process execution
    # 1. Shared compilation cache to avoid redundant compilation across processes
    xla_cache_dir = os.path.join(PROJECT_ROOT, ".xla_cache")
    os.makedirs(xla_cache_dir, exist_ok=True)
    env["XLA_PERSISTENT_CACHE_PATH"] = xla_cache_dir

    # 2. Memory management: reduce per-process memory allocation
    # Default JAX allocates 75% of GPU memory per process, which causes OOM with 8 processes
    # Value should be set by main() based on jobs_per_gpu before calling this function
    # If not set, use conservative default: 0.1 per process

    # IMPORTANT: Remove deprecated XLA_PYTHON_CLIENT_MEM_FRACTION if present.
    # In CPU mode, remove GPU memory fraction variables entirely to avoid JAX
    # CUDA plugin configuration checks before it settles on the CPU backend.
    if gpu_id == "cpu":
        env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
        env.pop("XLA_CLIENT_MEM_FRACTION", None)
    else:
        env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)

    if gpu_id != "cpu" and "XLA_CLIENT_MEM_FRACTION" not in env:
        env["XLA_CLIENT_MEM_FRACTION"] = "0.1"

    # 3. Enable preallocation but with reduced fraction
    if "XLA_PYTHON_CLIENT_PREALLOCATE" not in env:
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"

    # 4. XLA compilation flags to reduce compilation time and memory
    xla_flags = env.get("XLA_FLAGS", "")
    if "--xla_gpu_enable_triton_gemm=false" not in xla_flags:
        if xla_flags:
            env["XLA_FLAGS"] = f"{xla_flags} --xla_gpu_enable_triton_gemm=false"
        else:
            env["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"

    # 5. Disable JAX compilation warnings (reduce log spam)
    if "JAX_COMPILATION_CACHE_DIR" not in env:
        env["JAX_COMPILATION_CACHE_DIR"] = xla_cache_dir

    # If msa_db_path is provided and msa_mode is not single_sequence, use local MSA search
    if msa_db_path and msa_mode != "single_sequence":
        # Step 1: Run colabfold_search to generate .a3m files locally
        msa_output_dir = os.path.join(job_dir, "msa_results")
        os.makedirs(msa_output_dir, exist_ok=True)

        # Map msa_mode to colabfold_search parameters
        # mmseqs2_uniref: only UniRef (--use-env 0)
        # mmseqs2_uniref_env: UniRef + environmental sequences (--use-env 1)
        use_env = "1" if msa_mode == "mmseqs2_uniref_env" else "0"

        search_cmd = [
            CONDA_EXECUTABLE, "run", "-p", COLABFOLD_ENV_PATH,
            "--no-capture-output",
            COLABFOLD_SEARCH_BIN,
            fasta_path,
            msa_db_path,
            msa_output_dir,
            "--use-env", use_env,
            "--use-templates", "0",
            "--db-load-mode", "2",
        ]

        # Add threads if specified
        if msa_threads is not None:
            search_cmd.extend(["--threads", str(msa_threads)])
        else:
            # Default to 32 threads if not specified
            search_cmd.extend(["--threads", "32"])

        device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
        print(f"  {device_label} Running local MSA search with colabfold_search...", flush=True)
        try:
            search_process = subprocess.Popen(
                search_cmd, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
            )

            # Stream output
            for line in search_process.stdout:
                line = line.rstrip()
                print(f"  {device_label} [MSA] {line}", flush=True)

            search_return_code = search_process.wait()
            if search_return_code != 0:
                print(f"  {device_label} Error: colabfold_search failed (return code {search_return_code})", flush=True)
                return None, None
        except Exception as e:
            print(f"  {device_label} Exception running colabfold_search: {e}", flush=True)
            return None, None

        # Step 2: Run colabfold_batch with the precomputed .a3m file
        # colabfold_batch can take .a3m files directly as input: colabfold_batch my_custom.a3m output_directory
        import glob
        a3m_files = glob.glob(os.path.join(msa_output_dir, "*.a3m"))
        if not a3m_files:
            # Also check recursively and for files with 'a3m' in name
            a3m_files = []
            for root, dirs, files in os.walk(msa_output_dir):
                for f in files:
                    if f.endswith('.a3m') or 'a3m' in f.lower():
                        a3m_files.append(os.path.join(root, f))

        if not a3m_files:
            device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
            print(f"  {device_label} Error: No .a3m files found in {msa_output_dir}", flush=True)
            return None, None

        # Use the first .a3m file (colabfold_search typically creates one per sequence)
        input_a3m = a3m_files[0]
        device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
        print(f"  {device_label} Using precomputed MSA file: {os.path.basename(input_a3m)}", flush=True)

        # Build colabfold_batch command with .a3m file as input
        # When using .a3m file directly, we don't need --msa-mode (it will use the provided MSA)
        cmd = [
            CONDA_EXECUTABLE, "run", "-p", COLABFOLD_ENV_PATH,
            "--no-capture-output",
            COLABFOLD_BIN,
            "--data", COLABFOLD_DATA_DIR,
        ]

        # Add MSA depth if specified
        if max_msa is not None:
            cmd.extend(["--max-msa", max_msa])

        # Add recycle and sample parameters if specified
        if num_recycle is not None:
            cmd.extend(["--num-recycle", str(num_recycle)])
        if num_samples is not None:
            cmd.extend(["--num-models", str(num_samples)])

        # Use .a3m file as input instead of fasta
        input_file = input_a3m
    else:
        # Original behavior: use colabfold_batch with server or local MMseqs2
        cmd = [
            CONDA_EXECUTABLE, "run", "-p", COLABFOLD_ENV_PATH,
            "--no-capture-output",
            COLABFOLD_BIN,
            "--data", COLABFOLD_DATA_DIR,
            "--msa-mode", msa_mode,
        ]

        # Add MSA depth if specified
        if max_msa is not None and msa_mode != "single_sequence":
            cmd.extend(["--max-msa", max_msa])

        # Add recycle and sample parameters if specified
        if num_recycle is not None:
            cmd.extend(["--num-recycle", str(num_recycle)])
        if num_samples is not None:
            cmd.extend(["--num-models", str(num_samples)])

        # Force local MSA search to avoid timeout with remote server
        if msa_mode != "single_sequence":
            # Disable remote MSA server, force local MMseqs2
            env["COLABFOLD_MSA_SERVER"] = ""
            env["MMSEQS_SERVER"] = ""
            # Ensure local MMseqs2 is in PATH
            mmseqs_dir = os.path.join(PROJECT_ROOT, "HighFold2/localcolabfold/colabfold-conda/bin")
            if os.path.exists(mmseqs_dir):
                env["PATH"] = mmseqs_dir + ":" + env.get("PATH", "")
            # Disable server fallback (force local only)
            env["COLABFOLD_NO_SERVER"] = "1"

        # Set threads for CPU mode and MSA search
        # Priority: JAX_CPU_THREADS (if set in CPU mode) > MSA_THREADS > system default
        if gpu_id == "cpu" and "JAX_CPU_THREADS" in os.environ:
            # In CPU mode, if JAX_CPU_THREADS is set, use it for both MSA and JAX
            # This ensures consistent thread usage across the entire prediction process
            env["OMP_NUM_THREADS"] = os.environ["JAX_CPU_THREADS"]
            if msa_mode != "single_sequence":
                env["MMSEQS_NUM_THREADS"] = os.environ["JAX_CPU_THREADS"]
            print(f"  [CPU] Using {os.environ['JAX_CPU_THREADS']} CPU threads for both MSA and JAX prediction", flush=True)
        elif msa_threads is not None and msa_mode != "single_sequence":
            # If not in CPU mode or JAX_CPU_THREADS not set, use MSA_THREADS for MSA search
            # MMseqs2 uses OMP_NUM_THREADS for parallelization
            env["OMP_NUM_THREADS"] = str(msa_threads)
            # Some versions also use MMSEQS_NUM_THREADS
            env["MMSEQS_NUM_THREADS"] = str(msa_threads)

    if ss_pairs:
        cmd.append("--disulfide-bond-pairs")
        cmd.extend([str(x) for x in ss_pairs])
        print(f"  [DEBUG] Adding disulfide bond pairs to HighFold command: {ss_pairs}", flush=True)
    else:
        print(f"  [DEBUG] No disulfide bond pairs to add to HighFold command", flush=True)

    if is_cyclic:
        cmd.append("--head-to-tail")
    else:
        cmd.append("--no-head-to-tail")

    # Use input file (either .a3m for local MSA or .fasta for server-based search)
    cmd.append(input_file)
    cmd.append(job_dir)

    try:
        # Use Popen for real-time output streaming
        device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
        print(f"  {device_label} Starting HighFold prediction for {job_id}...", flush=True)
        process = subprocess.Popen(
            cmd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,  # Merge stderr to stdout
            universal_newlines=True,
            bufsize=1,  # Line buffered
        )

        # Real-time output streaming
        output_lines = []
        for line in process.stdout:
            line = line.rstrip()
            device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
            print(f"  {device_label} {line}", flush=True)
            output_lines.append(line)

        # Wait for process to complete
        return_code = process.wait()

        if return_code != 0:
            error_msg = "\n".join(output_lines[-20:])  # Last 20 lines for error context
            device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
            print(f"  {device_label} Error running HighFold for job {job_id} (return code {return_code})", flush=True)
            print(f"  {device_label} Last output: {error_msg}", flush=True)
            return None, None

    except subprocess.TimeoutExpired:
        device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
        print(f"  {device_label} HighFold prediction timeout for job {job_id}", flush=True)
        return None, None
    except Exception as e:
        device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
        print(f"  {device_label} Exception running HighFold for job {job_id}: {e}", flush=True)
        return None, None

    plddt, best_pdb = get_best_plddt_and_structure(job_dir)
    return plddt, best_pdb


def parse_chain_id_list(chain_ids):
    """Parse comma/colon/space separated chain IDs."""
    if isinstance(chain_ids, (list, tuple)):
        return [str(chain_id).strip() for chain_id in chain_ids if str(chain_id).strip()]
    normalized = str(chain_ids or "").replace(";", ",").replace(":", ",").replace(" ", ",")
    return [chain_id.strip() for chain_id in normalized.split(",") if chain_id.strip()]


def complex_metrics_are_complete(metrics):
    return all(pd.notna(metrics.get(col)) for col in COMPLEX_CORE_METRIC_COLUMNS)


def get_chain_sequence_for_complex(pdb_path, output_dir, pdb_name, chain_id):
    chain_dir = os.path.join(output_dir, "complex_chain_extracted")
    os.makedirs(chain_dir, exist_ok=True)
    safe_chain_id = str(chain_id).replace("/", "_")
    chain_pdb = os.path.join(chain_dir, f"{pdb_name}_chain{safe_chain_id}.pdb")
    if not os.path.exists(chain_pdb):
        if not extract_chain_a_pdb(pdb_path, chain_pdb, chain_id):
            return None
    return get_sequence_from_pdb(chain_pdb)


def run_highfold_for_complex_sequences(
    chain_sequences,
    output_dir,
    gpu_id=0,
    msa_mode="single_sequence",
    msa_threads=None,
    max_msa=None,
    msa_db_path=None,
    num_recycle=None,
    num_samples=None,
):
    """Run HighFold2/ColabFold complex prediction using colon-separated multimer FASTA."""
    complex_sequence = ":".join(chain_sequences)
    print(f"  [Complex] Running HighFold2 complex prediction for {len(chain_sequences)} chain(s)", flush=True)
    return run_highfold_for_sequence(
        complex_sequence,
        ss_pairs=[],
        is_cyclic=False,
        output_dir=output_dir,
        gpu_id=gpu_id,
        msa_mode=msa_mode,
        msa_threads=msa_threads,
        max_msa=max_msa,
        msa_db_path=msa_db_path,
        num_recycle=num_recycle,
        num_samples=num_samples,
    )


def find_score_json_for_prediction(job_dir, best_pdb):
    """Find the ColabFold scores JSON matching the best ranked PDB."""
    search_dirs = []
    if best_pdb:
        search_dirs.append(os.path.dirname(best_pdb))
    search_dirs.append(job_dir)

    rank_patterns = []
    best_name = os.path.basename(best_pdb) if best_pdb else ""
    for tag in ["rank_001", "rank_002", "rank_003", "rank_004", "rank_005", "rank_1", "rank_2", "rank_3", "rank_4", "rank_5"]:
        if tag in best_name:
            rank_patterns.append(f"*scores*{tag}*.json")
    rank_patterns.extend(["*scores*rank_001*.json", "*scores*rank_1*.json", "*scores*.json"])

    for directory in search_dirs:
        for pattern in rank_patterns:
            matches = sorted(glob.glob(os.path.join(directory, pattern)))
            if matches:
                return matches[0]

    for pattern in rank_patterns:
        matches = sorted(glob.glob(os.path.join(job_dir, "**", pattern), recursive=True))
        if matches:
            return matches[0]
    return None


def load_json_file(json_path):
    try:
        with open(json_path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"  [Complex] Warning: failed to read JSON {json_path}: {e}", flush=True)
        return {}


def find_pae_json(job_dir, best_pdb=None):
    search_dirs = []
    if best_pdb:
        search_dirs.append(os.path.dirname(best_pdb))
    search_dirs.append(job_dir)

    patterns = ["*predicted_aligned_error*.json", "*pae*.json"]
    for directory in search_dirs:
        for pattern in patterns:
            matches = sorted(glob.glob(os.path.join(directory, pattern)))
            if matches:
                return matches[0]
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.join(job_dir, "**", pattern), recursive=True))
        if matches:
            return matches[0]
    return None


def parse_complex_highfold_metrics(job_dir, chain_lengths):
    """Parse iPTM and interface PAE metrics from an existing HighFold2 complex run."""
    metrics = {col: None for col in COMPLEX_METRIC_COLUMNS}
    if not os.path.exists(job_dir):
        metrics["Complex_HighFold_Error"] = "Complex HighFold directory not found"
        return metrics

    avg_plddt, best_pdb = get_best_plddt_and_structure(job_dir)
    if best_pdb is None:
        metrics["Complex_HighFold_Error"] = "No ranked complex prediction found"
        return metrics

    score_json = find_score_json_for_prediction(job_dir, best_pdb)
    score_data = load_json_file(score_json) if score_json else {}
    if score_json is None:
        print(f"  [Complex] Warning: score JSON not found in {job_dir}", flush=True)

    def to_float(value):
        try:
            if value is None:
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    metrics["Complex_iPTM"] = to_float(score_data.get("iptm"))
    metrics["Complex_pTM"] = to_float(score_data.get("ptm"))

    plddt_values = score_data.get("plddt")
    if isinstance(plddt_values, list) and plddt_values:
        metrics["Complex_PLDDT"] = float(np.mean(plddt_values))
    elif avg_plddt is not None:
        metrics["Complex_PLDDT"] = float(avg_plddt)

    pae = score_data.get("pae") or score_data.get("predicted_aligned_error")
    if pae is None:
        pae_json = find_pae_json(job_dir, best_pdb)
        pae_data = load_json_file(pae_json) if pae_json else {}
        pae = pae_data.get("predicted_aligned_error") or pae_data.get("pae")

    if pae is None:
        metrics["Complex_HighFold_Error"] = "PAE not found in complex prediction"
        return metrics

    try:
        pae_array = np.asarray(pae, dtype=float)
    except Exception as e:
        metrics["Complex_HighFold_Error"] = f"Failed to parse PAE matrix: {e}"
        return metrics

    total_len = int(sum(chain_lengths))
    if len(chain_lengths) < 2:
        metrics["Complex_HighFold_Error"] = "Need binder plus at least one receptor chain for IPAE"
        return metrics
    if pae_array.ndim != 2 or pae_array.shape[0] < total_len or pae_array.shape[1] < total_len:
        metrics["Complex_HighFold_Error"] = f"PAE shape {pae_array.shape} shorter than expected sequence length {total_len}"
        return metrics

    binder_len = int(chain_lengths[0])
    receptor_start = binder_len
    receptor_end = total_len
    binder_to_receptor = pae_array[:binder_len, receptor_start:receptor_end].reshape(-1)
    receptor_to_binder = pae_array[receptor_start:receptor_end, :binder_len].reshape(-1)
    interface_pae = np.concatenate([binder_to_receptor, receptor_to_binder])
    interface_pae = interface_pae[np.isfinite(interface_pae)]

    if interface_pae.size == 0:
        metrics["Complex_HighFold_Error"] = "Empty interface PAE block"
        return metrics

    metrics["Complex_IPAE_mean"] = float(np.mean(interface_pae))
    metrics["Complex_IPAE_min"] = float(np.min(interface_pae))
    metrics["Complex_IPAE_median"] = float(np.median(interface_pae))
    return metrics


def evaluate_complex_structure(
    relaxed_pdb_path,
    output_dir,
    gpu_id=0,
    binder_chain_id="A",
    receptor_chain_ids=None,
    msa_mode="single_sequence",
    msa_threads=None,
    max_msa=None,
    msa_db_path=None,
    num_recycle=None,
    num_samples=None,
    recompute_complex_highfold=False,
):
    """Evaluate a relaxed complex with HighFold2 and return iPTM/IPAE metrics."""
    pdb_name = os.path.basename(relaxed_pdb_path).replace("_relaxed.pdb", "").replace(".pdb", "")
    results = {"PDB": pdb_name}
    receptor_chain_ids = parse_chain_id_list(receptor_chain_ids or "B")
    chain_ids = [binder_chain_id] + receptor_chain_ids

    chain_sequences = []
    chain_lengths = []
    for chain_id in chain_ids:
        seq = get_chain_sequence_for_complex(relaxed_pdb_path, output_dir, pdb_name, chain_id)
        if not seq:
            results.update({col: None for col in COMPLEX_METRIC_COLUMNS})
            results["Complex_HighFold_Error"] = f"Failed to extract sequence for chain {chain_id}"
            return results
        chain_sequences.append(seq)
        chain_lengths.append(len(seq))

    complex_dir = os.path.join(output_dir, "highfold_complex", pdb_name)
    os.makedirs(complex_dir, exist_ok=True)

    metrics = parse_complex_highfold_metrics(complex_dir, chain_lengths)
    if recompute_complex_highfold or not complex_metrics_are_complete(metrics):
        run_highfold_for_complex_sequences(
            chain_sequences,
            complex_dir,
            gpu_id=gpu_id,
            msa_mode=msa_mode,
            msa_threads=msa_threads,
            max_msa=max_msa,
            msa_db_path=msa_db_path,
            num_recycle=num_recycle,
            num_samples=num_samples,
        )
        metrics = parse_complex_highfold_metrics(complex_dir, chain_lengths)

    results.update(metrics)
    results["Complex_Binder_Chain"] = binder_chain_id
    results["Complex_Receptor_Chains"] = ",".join(receptor_chain_ids)
    results["Complex_Binder_Length"] = chain_lengths[0]
    results["Complex_Receptor_Length"] = int(sum(chain_lengths[1:]))
    return results


def evaluate_single_structure_worker(args):
    """Worker function for parallel HighFold evaluation."""
    # Ensure unbuffered output in worker process
    import sys
    sys.stdout = sys.__stdout__  # Use original stdout
    sys.stderr = sys.__stderr__  # Use original stderr

    relaxed_pdb, output_dir, gpu_id, chain_id, msa_mode, msa_threads, max_msa, msa_db_path, num_recycle, num_samples, no_disulfide_constraints, no_cyclic_constraints = args
    pdb_name = os.path.basename(relaxed_pdb).replace("_relaxed.pdb", "").replace(".pdb", "")
    device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
    print(f"{device_label} Processing {pdb_name}...", flush=True)
    try:
        result = evaluate_single_structure(
            pdb_path=relaxed_pdb,
            relaxed_pdb_path=relaxed_pdb,
            output_dir=output_dir,
            gpu_id=gpu_id,
            chain_id=chain_id,
            msa_mode=msa_mode,
            msa_threads=msa_threads,
            max_msa=max_msa,
            msa_db_path=msa_db_path,
            num_recycle=num_recycle,
            num_samples=num_samples,
            no_disulfide_constraints=no_disulfide_constraints,
            no_cyclic_constraints=no_cyclic_constraints,
        )
        print(f"[GPU {gpu_id}] Completed {pdb_name}", flush=True)
        return result
    except Exception as e:
        print(f"[GPU {gpu_id}] Error processing {pdb_name}: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return {"PDB": pdb_name, "Error": str(e)}


def initialize_highfold_cpu_worker(cpu_sets, counter):
    """Bind each HighFold worker to its own CPUs within the Slurm allocation."""
    with counter.get_lock():
        slot = counter.value
        counter.value += 1
    os.sched_setaffinity(0, cpu_sets[slot % len(cpu_sets)])


def highfold_cpu_pool_options(is_cpu_mode, num_workers):
    if not is_cpu_mode:
        return {}
    allowed = sorted(os.sched_getaffinity(0))
    threads = int(os.environ.get("JAX_CPU_THREADS", "2"))
    if threads < 1 or num_workers * threads > len(allowed):
        raise ValueError(f"HighFold requests {num_workers} x {threads} CPUs but affinity has {len(allowed)}")
    cpu_sets = [tuple(allowed[i * threads:(i + 1) * threads]) for i in range(num_workers)]
    return dict(initializer=initialize_highfold_cpu_worker,
                initargs=(cpu_sets, multiprocessing.Value("i", 0)))


def run_highfold_parallel(
    relaxed_pdb_files,
    output_dir,
    gpu_ids,
    jobs_per_gpu=1,
    chain_id="A",
    msa_mode="single_sequence",
    msa_threads=None,
    max_msa=None,
    msa_db_path=None,
    num_recycle=None,
    num_samples=None,
    no_disulfide_constraints=False,
    no_cyclic_constraints=False
):
    """Run HighFold predictions in parallel across multiple GPUs (or CPU in CPU mode)."""
    # Check if we're in CPU mode
    is_cpu_mode = len(gpu_ids) > 0 and gpu_ids[0] == "cpu"

    # Setup GPU/CPU queue
    manager = multiprocessing.Manager()
    device_queue = manager.Queue()
    for gid in gpu_ids:
        for _ in range(jobs_per_gpu):
            # In CPU mode, store "cpu" as string; otherwise convert to int
            if is_cpu_mode:
                device_queue.put("cpu")
            else:
                device_queue.put(int(gid.strip()))

    # Prepare tasks with GPU/CPU assignment
    tasks = []
    for relaxed_pdb in relaxed_pdb_files:
        device_id = device_queue.get()
        tasks.append((relaxed_pdb, output_dir, device_id, chain_id, msa_mode, msa_threads, max_msa, msa_db_path, num_recycle, num_samples, no_disulfide_constraints, no_cyclic_constraints))
        device_queue.put(device_id)  # Return device to queue for reuse

    # Actually, we'll use a simpler approach: round-robin device assignment
    num_workers = len(gpu_ids) * jobs_per_gpu
    tasks_with_device = []
    for i, relaxed_pdb in enumerate(relaxed_pdb_files):
        device_idx = i % len(gpu_ids)
        # In CPU mode, use "cpu"; otherwise convert to int
        if is_cpu_mode:
            device_id = "cpu"
        else:
            device_id = int(gpu_ids[device_idx])
        tasks_with_device.append((relaxed_pdb, output_dir, device_id, chain_id, msa_mode, msa_threads, max_msa, msa_db_path, num_recycle, num_samples, no_disulfide_constraints, no_cyclic_constraints))

    device_label = "CPU workers" if is_cpu_mode else f"{len(gpu_ids)} GPUs"
    print(f"Distributing {len(tasks_with_device)} tasks across {device_label}...")

    # Run in parallel
    results = []
    print(f"Starting {len(tasks_with_device)} HighFold predictions with {num_workers} workers...", flush=True)

    with ProcessPoolExecutor(max_workers=num_workers,
                             **highfold_cpu_pool_options(is_cpu_mode, num_workers)) as executor:
        futures = {
            executor.submit(evaluate_single_structure_worker, task): task[0]
            for task in tasks_with_device
        }

        completed = 0
        for future in as_completed(futures):
            pdb_path = futures[future]
            completed += 1
            try:
                result = future.result()
                if result:
                    results.append(result)
                    pdb_name = os.path.basename(pdb_path).replace("_relaxed.pdb", "").replace(".pdb", "")
                    plddt = result.get('PLDDT', 'N/A')
                    sc_rmsd = result.get('scRMSD', 'N/A')
                    sidechain_rmsd = result.get('sidechainRMSD', 'N/A')
                    print(f"[{completed}/{len(tasks_with_device)}] ✓ {pdb_name}: PLDDT={plddt}, scRMSD={sc_rmsd}, sidechainRMSD={sidechain_rmsd}", flush=True)
                else:
                    pdb_name = os.path.basename(pdb_path).replace("_relaxed.pdb", "").replace(".pdb", "")
                    print(f"[{completed}/{len(tasks_with_device)}] ✗ {pdb_name}: Failed", flush=True)
            except Exception as e:
                pdb_name = os.path.basename(pdb_path).replace("_relaxed.pdb", "").replace(".pdb", "")
                print(f"[{completed}/{len(tasks_with_device)}] ✗ {pdb_name}: Exception - {e}", flush=True)
                import traceback
                traceback.print_exc()

    print(f"HighFold predictions complete: {len(results)}/{len(tasks_with_device)} successful", flush=True)
    return results


def evaluate_complex_structure_worker(args):
    """Worker function for parallel HighFold2 complex evaluation."""
    import sys
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__

    (
        relaxed_pdb,
        output_dir,
        gpu_id,
        binder_chain_id,
        receptor_chain_ids,
        msa_mode,
        msa_threads,
        max_msa,
        msa_db_path,
        num_recycle,
        num_samples,
        recompute_complex_highfold,
    ) = args

    pdb_name = os.path.basename(relaxed_pdb).replace("_relaxed.pdb", "").replace(".pdb", "")
    device_label = f"[CPU]" if gpu_id == "cpu" else f"[GPU {gpu_id}]"
    print(f"{device_label} Processing complex metrics for {pdb_name}...", flush=True)
    try:
        result = evaluate_complex_structure(
            relaxed_pdb_path=relaxed_pdb,
            output_dir=output_dir,
            gpu_id=gpu_id,
            binder_chain_id=binder_chain_id,
            receptor_chain_ids=receptor_chain_ids,
            msa_mode=msa_mode,
            msa_threads=msa_threads,
            max_msa=max_msa,
            msa_db_path=msa_db_path,
            num_recycle=num_recycle,
            num_samples=num_samples,
            recompute_complex_highfold=recompute_complex_highfold,
        )
        print(f"{device_label} Completed complex metrics for {pdb_name}", flush=True)
        return result
    except Exception as e:
        print(f"{device_label} Error processing complex metrics for {pdb_name}: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return {"PDB": pdb_name, "Complex_HighFold_Error": str(e)}


def run_complex_highfold_parallel(
    relaxed_pdb_files,
    output_dir,
    gpu_ids,
    jobs_per_gpu=1,
    binder_chain_id="A",
    receptor_chain_ids=None,
    msa_mode="single_sequence",
    msa_threads=None,
    max_msa=None,
    msa_db_path=None,
    num_recycle=None,
    num_samples=None,
    recompute_complex_highfold=False,
):
    """Run HighFold2 complex predictions in parallel across GPUs or CPU workers."""
    is_cpu_mode = len(gpu_ids) > 0 and gpu_ids[0] == "cpu"
    num_workers = len(gpu_ids) * jobs_per_gpu
    tasks_with_device = []
    for i, relaxed_pdb in enumerate(relaxed_pdb_files):
        device_idx = i % len(gpu_ids)
        device_id = "cpu" if is_cpu_mode else int(gpu_ids[device_idx])
        tasks_with_device.append((
            relaxed_pdb,
            output_dir,
            device_id,
            binder_chain_id,
            receptor_chain_ids,
            msa_mode,
            msa_threads,
            max_msa,
            msa_db_path,
            num_recycle,
            num_samples,
            recompute_complex_highfold,
        ))

    device_label = "CPU workers" if is_cpu_mode else f"{len(gpu_ids)} GPUs"
    print(f"Distributing {len(tasks_with_device)} complex tasks across {device_label}...", flush=True)
    print(f"Starting {len(tasks_with_device)} HighFold2 complex predictions with {num_workers} workers...", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=num_workers,
                             **highfold_cpu_pool_options(is_cpu_mode, num_workers)) as executor:
        futures = {
            executor.submit(evaluate_complex_structure_worker, task): task[0]
            for task in tasks_with_device
        }
        completed = 0
        for future in as_completed(futures):
            pdb_path = futures[future]
            completed += 1
            pdb_name = os.path.basename(pdb_path).replace("_relaxed.pdb", "").replace(".pdb", "")
            try:
                result = future.result()
                if result:
                    results.append(result)
                    iptm = result.get("Complex_iPTM", "N/A")
                    ipae = result.get("Complex_IPAE_mean", "N/A")
                    print(f"[{completed}/{len(tasks_with_device)}] ✓ {pdb_name}: Complex_iPTM={iptm}, Complex_IPAE_mean={ipae}", flush=True)
                else:
                    print(f"[{completed}/{len(tasks_with_device)}] ✗ {pdb_name}: Failed", flush=True)
            except Exception as e:
                print(f"[{completed}/{len(tasks_with_device)}] ✗ {pdb_name}: Exception - {e}", flush=True)
                import traceback
                traceback.print_exc()

    print(f"HighFold2 complex predictions complete: {len(results)}/{len(tasks_with_device)} successful", flush=True)
    return results


def evaluate_single_structure(
    pdb_path,
    relaxed_pdb_path,
    output_dir,
    gpu_id=0,
    chain_id="A",
    msa_mode="single_sequence",
    msa_threads=None,
    max_msa=None,
    msa_db_path=None,
    num_recycle=None,
    num_samples=None,
    no_disulfide_constraints=False,
    no_cyclic_constraints=False
):
    """Evaluate a single structure: HighFold prediction, scRMSD (backbone RMSD) and sidechain RMSD."""
    pdb_name = os.path.basename(pdb_path).replace("_relaxed.pdb", "").replace(".pdb", "")
    results = {"PDB": pdb_name}

    # 1. Extract target chain
    chain_dir = os.path.join(output_dir, f"chain{chain_id}_extracted")
    os.makedirs(chain_dir, exist_ok=True)
    chain_pdb = os.path.join(chain_dir, f"{pdb_name}_chain{chain_id}.pdb")
    if not extract_chain_a_pdb(relaxed_pdb_path, chain_pdb, chain_id):
        results["Error"] = f"Failed to extract chain {chain_id}"
        return results

    # 2. Get sequence and structure info
    seq = get_sequence_from_pdb(chain_pdb)
    if seq is None:
        results["Error"] = "Failed to extract sequence"
        return results
    results["Sequence"] = seq
    results["Seq_Length"] = len(seq)

    # Get structure info (disulfide bonds, cyclization)
    info = get_structure_info(chain_pdb)
    if info is None:
        results["Error"] = "Failed to get structure info"
        return results

    seq_info, ss_pairs, is_cyclic, ref_ca_atoms = info
    results["IsCyclic"] = is_cyclic
    results["NumSS"] = len(ss_pairs) // 2

    # Parse LINK records and add covalent bond metrics
    link_info = parse_link_records(relaxed_pdb_path, chain_id=chain_id)
    results["Disulfide_Bonds"] = link_info['disulfide']
    results["Amide_Bonds"] = link_info['amide']
    results["Lactone_Bonds"] = link_info['lactone']
    results["Covalent_Bonds"] = link_info['covalent']  # Total covalent bonds

    # Override with user-specified options
    if no_disulfide_constraints:
        ss_pairs = []
        print(f"  [DEBUG] User override: --no-disulfide-constraints enabled, disabling disulfide bonds for {pdb_name}", flush=True)
    else:
        # Debug: Print disulfide bond information
        if ss_pairs:
            print(f"  [DEBUG] Detected {len(ss_pairs) // 2} disulfide bond(s) for {pdb_name}: {ss_pairs}", flush=True)
        else:
            print(f"  [DEBUG] No disulfide bonds detected for {pdb_name}", flush=True)

    if no_cyclic_constraints:
        is_cyclic = False
        print(f"  [DEBUG] User override: --no-cyclic-constraints enabled, disabling cyclization for {pdb_name}", flush=True)

    # 3. Run HighFold prediction (check if results already exist)
    highfold_dir = os.path.join(output_dir, "highfold", pdb_name)
    os.makedirs(highfold_dir, exist_ok=True)

    # Check if HighFold results already exist
    plddt, pred_pdb = get_best_plddt_and_structure(highfold_dir)

    if plddt is None or pred_pdb is None:
        # Results don't exist, run HighFold prediction
        plddt, pred_pdb = run_highfold_for_sequence(
            seq, ss_pairs, is_cyclic, highfold_dir, gpu_id, msa_mode, msa_threads, max_msa, msa_db_path, num_recycle, num_samples
        )

    if plddt is None or pred_pdb is None:
        results["PLDDT"] = None
        results["scRMSD"] = None
        results["sidechainRMSD"] = None
        results["HighFold_Error"] = "Prediction failed"
    else:
        results["PLDDT"] = float(plddt)

        # Calculate scRMSD (backbone RMSD) and sidechain RMSD (check if chain_pdb and pred_pdb exist)
        if not os.path.exists(chain_pdb):
            print(f"  [WARNING] Chain PDB not found: {chain_pdb}", flush=True)
            results["scRMSD"] = None
            results["sidechainRMSD"] = None
            results["RMSD_Error"] = f"Chain PDB not found: {chain_pdb}"
        elif not os.path.exists(pred_pdb):
            print(f"  [WARNING] Predicted PDB not found: {pred_pdb}", flush=True)
            results["scRMSD"] = None
            results["sidechainRMSD"] = None
            results["RMSD_Error"] = f"Predicted PDB not found: {pred_pdb}"
        else:
            # Calculate scRMSD (backbone RMSD: N, CA, C, O atoms)
            sc_rmsd = calculate_sc_rmsd(chain_pdb, pred_pdb)
            if sc_rmsd is None:
                print(f"  [WARNING] Failed to calculate scRMSD for {pdb_name}", flush=True)
            results["scRMSD"] = sc_rmsd if sc_rmsd is not None else None

            # Calculate sidechain RMSD (all non-backbone atoms)
            sidechain_rmsd = calculate_sidechain_rmsd(chain_pdb, pred_pdb)
            if sidechain_rmsd is None:
                print(f"  [WARNING] Failed to calculate sidechain RMSD for {pdb_name}", flush=True)
            results["sidechainRMSD"] = sidechain_rmsd if sidechain_rmsd is not None else None

    return results


def main():
    print("enter main function")
    parser = argparse.ArgumentParser(
        description="Complete pipeline for knottin binder generation and evaluation"
    )

    # Generation (Step 1)
    parser.add_argument(
        "--generate", action="store_true",
        help="Generate structures using Sampler (requires conda apm_env)"
    )
    parser.add_argument(
        "--gen_config", type=str,
        help="YAML config file for generation"
    )
    parser.add_argument(
        "--gen_output_dir", type=str,
        help="Output directory for generated structures"
    )

    # Evaluation (Steps 2-3)
    parser.add_argument(
        "--input_dir", type=str, required=True,
        help="Input directory containing PDB files (generated or existing)"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for evaluation results"
    )
    parser.add_argument(
        "--chain", default="A",
        help="Target chain ID (default: A)"
    )
    parser.add_argument(
        "--gpu_id", type=int, default=0,
        help="GPU ID for HighFold prediction (deprecated, use --gpus instead)"
    )
    parser.add_argument(
        "--gpus", type=str, default=None,
        help="Comma-separated list of GPU IDs for parallel HighFold prediction (e.g. '0,1,2,3')"
    )
    parser.add_argument(
        "--jobs_per_gpu", type=int, default=1,
        help="Number of concurrent HighFold jobs per GPU (default: 1)"
    )
    parser.add_argument(
        "--n_cores", type=int, default=4,
        help="Number of CPU cores for parallel processing"
    )

    # HighFold MSA options
    parser.add_argument(
        "--msa-mode", default="single_sequence",
        choices=["single_sequence", "mmseqs2_uniref_env", "mmseqs2_uniref"],
        help="MSA mode: 'single_sequence' (no MSA, fast), 'mmseqs2_uniref_env' (with MSA, slower but more accurate), 'mmseqs2_uniref' (UniRef only)"
    )
    parser.add_argument(
        "--msa-threads", type=int, default=None,
        help="Number of threads for MSA search (MMseqs2) per job. If not set, uses all available CPU cores. Only applies when using MSA modes or local MSA database."
    )
    parser.add_argument(
        "--max-msa", type=str, default=None,
        help="MSA depth in format 'max-seq:max-extra-seq' (e.g., '512:5120'). Default is ColabFold default (typically '512:5120' for AlphaFold2). max-seq: sequence clusters, max-extra-seq: extra sequences. Only applies when using MSA modes."
    )
    parser.add_argument(
        "--msa-db-path", type=str, default=None,
        help="Path to local MSA database directory. If provided, uses colabfold_search for local MSA generation instead of server-based search. Database will be preloaded into memory using vmtouch for faster access."
    )
    parser.add_argument(
        "--msa-db-preload-wait", type=int, default=None,
        help="Deprecated: No longer waits after starting vmtouch daemon. Kept for compatibility."
    )
    parser.add_argument(
        "--num-recycle", type=int, default=None,
        help="Number of recycle iterations for HighFold/ColabFold (default: None, uses ColabFold default, typically 3)"
    )
    parser.add_argument(
        "--num-samples", type=int, default=None,
        help="Number of model samples/predictions for HighFold/ColabFold (default: None, uses ColabFold default, typically 1)"
    )
    parser.add_argument(
        "--run-complex-highfold", action="store_true", default=False,
        help="Run optional HighFold2/ColabFold complex prediction and add Complex_iPTM/IPAE metrics"
    )
    parser.add_argument(
        "--complex-binder-chain", type=str, default=None,
        help="Binder chain used in complex HighFold2 prediction. Defaults to --chain."
    )
    parser.add_argument(
        "--complex-receptor-chains", type=str, default="B",
        help="Comma-separated receptor chain IDs for complex HighFold2 prediction (default: B)"
    )
    parser.add_argument(
        "--complex-only-missing", action="store_true", default=False,
        help="Only compute complex metrics for structures missing Complex_iPTM/IPAE in all_metrics.csv"
    )
    parser.add_argument(
        "--recompute-complex-highfold", action="store_true", default=False,
        help="Ignore existing complex metrics/caches and rerun HighFold2 complex prediction"
    )

    # Energy calculation options
    parser.add_argument(
        "--relax", action="store_true", default=True,
        help="Run FastRelax before energy calculation"
    )
    parser.add_argument(
        "--resume-from-relaxed", action="store_true", default=False,
        help="Reuse existing *_relaxed.pdb files for energy scoring and FastRelax only missing structures. Energy rows are checkpointed per node."
    )
    parser.add_argument(
        "--link_config", type=str,
        help="Path to link.csv config file"
    )
    parser.add_argument(
        "--constraint-weight", type=float, default=1.0,
        help="Constraint weight for crosslink geometric constraints (default: 1.0). Higher values enforce stricter constraints."
    )
    parser.add_argument(
        "--constraint-dihedral-sigma", type=float, default=10.0,
        help="Dihedral constraint sigma in degrees (default: 10.0). Larger values allow more flexibility."
    )
    parser.add_argument(
        "--constrain-in-relax", action="store_true", default=True,
        help="Enable constraints during relax (default: True). Set to False to disable constraints during relax."
    )
    parser.add_argument(
        "--extract_dslf_fa13", action="store_true", default=False,
        help="Extract disulfide bond score (dslf_fa13) from Rosetta energy calculation"
    )
    parser.add_argument(
        "--extract_interchain_dslf_energy", action="store_true", default=False,
        help="Extract inter-chain disulfide energy from Rosetta scoring; if no inter-chain disulfide exists, returns a large penalty"
    )
    parser.add_argument(
        "--interchain_dslf_missing_penalty", type=float, default=1e6,
        help="Penalty value used for Interchain_Disulfide_Energy when no inter-chain disulfide is detected (default: 1e6)"
    )
    parser.add_argument(
        "--extract_fa_dun", action="store_true", default=False,
        help="Extract Dunbrack rotamer energy (fa_dun) for sidechain-bonded residues from Rosetta energy calculation"
    )
    parser.add_argument(
        "--extract_packstat", action="store_true", default=False,
        help="Compute PyRosetta PackStat for target chain (packing quality, higher is better)"
    )
    parser.add_argument(
        "--exclude-interchain-covalent-from-binding",
        action="store_true",
        default=False,
        help="When computing Binding_Energy only: use a pose clone with link.csv-style constraints between chains removed (intra-chain constraints re-applied). Total_Energy / relax still use the full pose. Does not remove covalent topology (e.g. disulfide) from Rosetta scoring.",
    )
    parser.add_argument(
        "--no-disulfide-constraints", action="store_true", default=False,
        help="Disable disulfide bond constraints in HighFold prediction (overrides auto-detection)"
    )
    parser.add_argument(
        "--no-cyclic-constraints", action="store_true", default=False,
        help="Disable head-to-tail cyclization constraints in energy calculation and HighFold prediction (overrides auto-detection)"
    )

    # LINK record parsing (for statistics, covalent bond metrics are added to results)
    # Note: These parameters are deprecated and kept for compatibility only.
    # Covalent bond metrics (Disulfide_Bonds, Amide_Bonds, Lactone_Bonds, Covalent_Bonds)
    # are now automatically added to evaluation results and can be used in --thresholds for filtering.
    parser.add_argument(
        "--min-disulfide", type=int, default=0,
        help="[DEPRECATED] No longer used for filtering. Covalent bond metrics are added to results and can be used in --thresholds."
    )
    parser.add_argument(
        "--min-amide", type=int, default=0,
        help="[DEPRECATED] No longer used for filtering. Covalent bond metrics are added to results and can be used in --thresholds."
    )
    parser.add_argument(
        "--min-lactone", type=int, default=0,
        help="[DEPRECATED] No longer used for filtering. Covalent bond metrics are added to results and can be used in --thresholds."
    )
    parser.add_argument(
        "--min-covalent", type=int, default=0,
        help="[DEPRECATED] No longer used for filtering. Covalent bond metrics are added to results and can be used in --thresholds."
    )

    # Filtering (Step 4-5)
    parser.add_argument(
        "--thresholds", type=str,
        help="JSON string with threshold values. Supported metrics include: Total_Energy, Binding_Energy, SAP_total, SAP_mean, PLDDT, scRMSD, sidechainRMSD, dslf_fa13, Interchain_Disulfide_Energy, target_chain_Energy, target_chain_Energy_per_Res, Packstat, Disulfide_Bonds, Amide_Bonds, Lactone_Bonds, Covalent_Bonds, Hydrogen_Bonds_Inter_Chain, Hydrogen_Bonds_Intra_Target_Chain, Hydrogen_Bonds_Total, Rg_Calpha, Complex_iPTM, Complex_PLDDT, Complex_IPAE_mean, Complex_IPAE_min, Complex_IPAE_median. Example: '{\"PLDDT\": 70, \"scRMSD\": 3, \"Complex_iPTM\": 0.6, \"Complex_IPAE_mean\": 10}'"
    )
    parser.add_argument(
        "--passed_dir", type=str,
        help="Directory to copy passed structures (original)"
    )
    parser.add_argument(
        "--passed_relax_dir", type=str,
        help="Directory to copy passed relaxed structures"
    )

    args = parser.parse_args()
    if args.complex_binder_chain is None:
        args.complex_binder_chain = args.chain

    # Multi-node support: detect SLURM environment and split tasks if needed
    def get_slurm_node_info():
        """Get SLURM node information for multi-node execution."""
        slurm_procid = os.environ.get("SLURM_PROCID")  # Process ID (0 to NTASKS-1)
        slurm_ntasks = os.environ.get("SLURM_NTASKS")  # Total number of tasks
        slurm_nodeid = os.environ.get("SLURM_NODEID")  # Node ID (0 to NNODES-1)
        slurm_nnodes = os.environ.get("SLURM_NNODES")  # Total number of nodes
        slurm_job_id = os.environ.get("SLURM_JOB_ID")  # Job ID

        # Mixed-resource orchestration has already assigned an isolated input shard.
        # Preserve native remote Slurm splitting when called without the coordinator.
        is_multi_node = (
            os.environ.get("BOND_FLOW_EXTERNAL_SHARD") != "1" and
            slurm_procid is not None and
            slurm_ntasks is not None and
            slurm_nnodes is not None and
            int(slurm_nnodes) > 1
        )

        if is_multi_node:
            return {
                "is_multi_node": True,
                "procid": int(slurm_procid),
                "ntasks": int(slurm_ntasks),
                "nodeid": int(slurm_nodeid) if slurm_nodeid else None,
                "nnodes": int(slurm_nnodes),
                "job_id": slurm_job_id,
            }
        else:
            return {
                "is_multi_node": False,
                "procid": None,
                "ntasks": None,
                "nodeid": None,
                "nnodes": None,
                "job_id": None,
            }

    def split_tasks_for_node(items, node_info):
        """Split task list for multi-node execution."""
        if not node_info["is_multi_node"]:
            return items

        procid = node_info["procid"]
        ntasks = node_info["ntasks"]

        # Round-robin assignment: each process gets every nth item
        # Process 0 gets items 0, ntasks, 2*ntasks, ...
        # Process 1 gets items 1, ntasks+1, 2*ntasks+1, ...
        node_items = [items[i] for i in range(len(items)) if i % ntasks == procid]

        print(f"[Multi-node] Node {node_info.get('nodeid', procid)} (process {procid}/{ntasks-1}): "
              f"processing {len(node_items)}/{len(items)} tasks", flush=True)
        return node_items

    slurm_info = get_slurm_node_info()
    if slurm_info["is_multi_node"]:
        print(f"\n{'='*80}", flush=True)
        print(f"Multi-node execution detected:", flush=True)
        print(f"  Job ID: {slurm_info['job_id']}", flush=True)
        print(f"  Total nodes: {slurm_info['nnodes']}", flush=True)
        print(f"  Total tasks: {slurm_info['ntasks']}", flush=True)
        print(f"  Current node: {slurm_info.get('nodeid', 'N/A')}", flush=True)
        print(f"  Current process: {slurm_info['procid']}/{slurm_info['ntasks']-1}", flush=True)
        # Print environment variables for debugging
        import socket
        hostname = socket.gethostname()
        print(f"  Hostname: {hostname}", flush=True)
        print(f"  SLURM_PROCID: {os.environ.get('SLURM_PROCID', 'N/A')}", flush=True)
        print(f"  SLURM_NODEID: {os.environ.get('SLURM_NODEID', 'N/A')}", flush=True)
        print(f"  SLURM_NNODES: {os.environ.get('SLURM_NNODES', 'N/A')}", flush=True)
        print(f"  SLURM_NTASKS: {os.environ.get('SLURM_NTASKS', 'N/A')}", flush=True)
        print(f"{'='*80}\n", flush=True)

    # Preload MSA database at the very beginning only when external MSA is enabled.
    # This allows the database to load in background while we do energy calculations
    if args.msa_mode != "single_sequence" and args.msa_db_path:
        print("\n" + "=" * 80, flush=True)
        print("Preloading MSA database (running in background during energy calculation)...", flush=True)
        print("=" * 80, flush=True)
        preload_msa_database(args.msa_db_path, wait_seconds=args.msa_db_preload_wait)
        print("", flush=True)  # Empty line for readability
    elif args.msa_mode == "single_sequence":
        args.msa_db_path = None
        args.max_msa = None
        args.msa_threads = None

    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    energy_dir = os.path.join(args.output_dir, "energy_results")
    relaxed_dir = os.path.join(energy_dir, "relaxed_structures")
    highfold_dir = os.path.join(args.output_dir, "highfold")
    chain_dir = os.path.join(args.output_dir, f"chain{args.chain}_extracted")
    os.makedirs(relaxed_dir, exist_ok=True)
    os.makedirs(highfold_dir, exist_ok=True)
    os.makedirs(chain_dir, exist_ok=True)
    backup_existing_result_files(args.output_dir)

    # Step 1: Generate structures (if requested)
    print("decide to generate structures")
    if args.generate:
        if not args.gen_config or not args.gen_output_dir:
            print("Error: --gen_config and --gen_output_dir required for generation")
            sys.exit(1)

        print("=" * 80)
        print("Step 1: Generating knottin binders...")
        print("=" * 80)

        # Activate conda environment and run generation
        gen_script = os.path.join(PROJECT_ROOT, "BondFlow", "sample.py")
        cmd = [
            CONDA_EXECUTABLE, "run", "-n", "apm_env",
            "python", gen_script,
            "--cfg", args.gen_config,
        ]

        # Set output directory in config or via environment
        env = os.environ.copy()
        if args.gen_output_dir:
            env["OUTPUT_DIR"] = args.gen_output_dir

        print(f"Running: {' '.join(cmd)}", flush=True)
        try:
            # Run generation with real-time output
            process = subprocess.Popen(
                cmd, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
            )

            # Stream output in real-time
            for line in process.stdout:
                print(f"  [GEN] {line.rstrip()}", flush=True)

            return_code = process.wait()
            if return_code != 0:
                print(f"Error during generation (return code {return_code})", flush=True)
                sys.exit(1)

            print(f"Generation complete. Structures saved to {args.gen_output_dir}", flush=True)
            # Update input_dir to generated structures
            args.input_dir = args.gen_output_dir
        except subprocess.CalledProcessError as e:
            print(f"Error during generation: {e}", flush=True)
            sys.exit(1)
        except Exception as e:
            print(f"Unexpected error during generation: {e}", flush=True)
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Find structure files (PDB/CIF) - use the same function as energy.py
    # This function handles both PDB and CIF formats, converting CIF to PDB if needed
    pdb_files = _collect_pdb_like_files(args.input_dir, args.output_dir)
    if not pdb_files:
        print(f"Error: No structure files (PDB/CIF) found in {args.input_dir}")
        sys.exit(1)

    print(f"Found {len(pdb_files)} structure files (PDB/CIF)", flush=True)

    # Split tasks for multi-node execution (before any processing)
    # Each node processes its assigned subset of files
    if slurm_info["is_multi_node"]:
        pdb_files = split_tasks_for_node(pdb_files, slurm_info)
        print(f"After multi-node split: processing {len(pdb_files)} files on this node", flush=True)

    # Step 1.5: Parse LINK records for structures assigned to this node (for statistics, no filtering)
    # Covalent bond metrics will be added to evaluation results and can be used in THRESHOLDS
    print("\n" + "=" * 80)
    print("Step 1.5: Parsing LINK records for covalent bond statistics...")
    print("=" * 80)
    print("Note: All structures will be evaluated. Covalent bond metrics (Disulfide_Bonds, Amide_Bonds, Lactone_Bonds, Covalent_Bonds)")
    print("      will be added to results and can be used in --thresholds for final filtering.", flush=True)

    link_stats = []
    for pdb_file in pdb_files:
        pdb_name = os.path.basename(pdb_file)
        link_info = parse_link_records(pdb_file, chain_id=args.chain)
        link_stats.append({
            'pdb': pdb_name,
            'disulfide': link_info['disulfide'],
            'amide': link_info['amide'],
            'lactone': link_info['lactone'],
            'covalent': link_info['covalent']
        })

    if link_stats:
        link_stats_df = pd.DataFrame(link_stats)
        if slurm_info["is_multi_node"]:
            print(f"\nLINK record statistics for {len(link_stats)} structures on this node:", flush=True)
        else:
            print(f"\nLINK record statistics for {len(link_stats)} structures:", flush=True)
        print(f"  Disulfide bonds: mean={link_stats_df['disulfide'].mean():.2f}, min={link_stats_df['disulfide'].min()}, max={link_stats_df['disulfide'].max()}", flush=True)
        print(f"  Amide bonds: mean={link_stats_df['amide'].mean():.2f}, min={link_stats_df['amide'].min()}, max={link_stats_df['amide'].max()}", flush=True)
        print(f"  Lactone bonds: mean={link_stats_df['lactone'].mean():.2f}, min={link_stats_df['lactone'].min()}, max={link_stats_df['lactone'].max()}", flush=True)
        print(f"  Total covalent bonds: mean={link_stats_df['covalent'].mean():.2f}, min={link_stats_df['covalent'].min()}, max={link_stats_df['covalent'].max()}", flush=True)

    # Step 2: Energy calculation and SAP (using energy.py)
    print("\n" + "=" * 80)
    print("Step 2: Calculating energy and SAP...")
    print("=" * 80)

    # Auto-detect head-to-tail cyclization and check for LINK records
    print(f"\nDetecting head-to-tail cyclization and LINK records for chain {args.chain}...", flush=True)
    has_cyclic_without_link = False
    has_any_link_records = False  # Track if any LINK records exist (including sidechain bonds)
    link_types_found = {'disulfide': 0, 'amide': 0, 'lactone': 0, 'head_tail': 0}  # Track link types

    for pdb_file in pdb_files:
        # Check if structure is cyclic using get_structure_info
        try:
            # Extract target chain for detection (same as in evaluate_single_structure)
            chain_dir = os.path.join(args.output_dir, f"chain{args.chain}_extracted")
            os.makedirs(chain_dir, exist_ok=True)
            pdb_name = os.path.basename(pdb_file).replace(".pdb", "")
            chain_pdb = os.path.join(chain_dir, f"{pdb_name}_chain{args.chain}_temp.pdb")

            # Extract target chain
            if extract_chain_a_pdb(pdb_file, chain_pdb, args.chain):
                # Check if cyclic
                info = get_structure_info(chain_pdb)
                if info is not None:
                    seq_info, ss_pairs, is_cyclic, ref_ca_atoms = info
                    if is_cyclic:
                        # Check if PDB file has LINK record for head-to-tail
                        has_head_tail_link = False
                        try:
                            with open(pdb_file, 'r') as f:
                                for line in f:
                                    if line.startswith("LINK"):
                                        # Check if it's a C-N or N-C link
                                        a1 = line[12:16].strip().upper()
                                        a2 = line[42:46].strip().upper()
                                        # Also check chain ID in LINK record
                                        c1 = line[21].strip() if line[21].strip() else line[20].strip()
                                        c2 = line[51].strip() if line[51].strip() else line[50].strip()
                                        if (a1, a2) in [("C", "N"), ("N", "C")] and (c1 == args.chain or c2 == args.chain):
                                            has_head_tail_link = True
                                            link_types_found['head_tail'] += 1
                                            break
                        except Exception:
                            pass

                        if not has_head_tail_link:
                            print(f"  Detected cyclic structure without LINK record: {pdb_name} (chain {args.chain})", flush=True)
                            has_cyclic_without_link = True
                            break  # Found at least one, enable the options

                # Check for all LINK records (including sidechain amide/lactone bonds)
                # This will detect sidechain bonds even if not head-to-tail cyclic
                try:
                    link_info = parse_link_records(pdb_file, chain_id=args.chain)
                    if link_info['total'] > 0:
                        has_any_link_records = True
                        link_types_found['disulfide'] += link_info['disulfide']
                        link_types_found['amide'] += link_info['amide']
                        link_types_found['lactone'] += link_info['lactone']
                        # Count head-to-tail C-N bonds from LINK records (if not already counted above)
                        # Note: head_tail count is incremented above when checking cyclic structures
                        # Here we just ensure we detect all LINK records
                except Exception:
                    pass

                # Clean up temporary file
                try:
                    if os.path.exists(chain_pdb):
                        os.remove(chain_pdb)
                except Exception:
                    pass
        except Exception as e:
            # Skip if detection fails
            continue

    # Set parameters based on detection
    # Enable link_constraints if:
    # 1. Head-to-tail cyclic without LINK (needs auto bond creation)
    # 2. Any LINK records exist (including sidechain amide/lactone bonds)
    # Note: link_constraints is for Rosetta energy calculation, NOT affected by --no-cyclic-constraints
    # --no-cyclic-constraints only affects HighFold prediction
    auto_head_tail_bond = has_cyclic_without_link
    link_constraints = has_cyclic_without_link or has_any_link_records

    # Override with user-specified options
    # Note: --no-cyclic-constraints only affects HighFold prediction, NOT Rosetta link_constraints
    if args.no_cyclic_constraints:
        auto_head_tail_bond = False
        # Do NOT disable link_constraints here - it's for Rosetta, not HighFold
        print("  User override: --no-cyclic-constraints enabled (affects HighFold prediction only)", flush=True)
        print("  Note: Rosetta energy calculation will still use link_constraints for covalent bonds", flush=True)

    if link_constraints:
        # Print detailed information about detected links
        print("  Enabling link_constraints=True based on detected covalent bonds:", flush=True)
        if has_cyclic_without_link:
            print(f"    - Head-to-tail cyclization detected (without LINK record)", flush=True)
            print(f"    - auto_head_tail_bond=True will be enabled", flush=True)
        if has_any_link_records:
            link_summary = []
            if link_types_found['disulfide'] > 0:
                link_summary.append(f"disulfide bonds: {link_types_found['disulfide']}")
            if link_types_found['amide'] > 0:
                link_summary.append(f"amide bonds: {link_types_found['amide']} (including sidechain)")
            if link_types_found['lactone'] > 0:
                link_summary.append(f"lactone bonds: {link_types_found['lactone']} (including sidechain)")
            if link_types_found['head_tail'] > 0:
                link_summary.append(f"head-to-tail bonds: {link_types_found['head_tail']}")
            if link_summary:
                print(f"    - LINK records found: {', '.join(link_summary)}", flush=True)
        print("  All detected covalent bonds will have constraints applied during relax", flush=True)
    else:
        print("  No covalent bonds (LINK records) detected, link_constraints=False", flush=True)
        print("  If your structures have sidechain amide/lactone bonds, ensure they are in LINK records", flush=True)

    # Check if energy calculation can be skipped
    # In multi-node mode, each node has its own energy CSV
    if slurm_info["is_multi_node"]:
        energy_csv = os.path.join(energy_dir, f"Energy_results_node_{slurm_info['procid']}.csv")
    else:
        energy_csv = os.path.join(energy_dir, "Energy_results.csv")

    skip_energy = False

    if os.path.exists(energy_csv):
        try:
            existing_energy_df = pd.read_csv(energy_csv)
            skip_energy = energy_cache_complete(existing_energy_df.to_dict('records'), pdb_files, relaxed_dir)
            if skip_energy:
                print(f"Reusing complete energy checkpoint, including recorded failures: {energy_csv}", flush=True)
        except Exception as error:
            print(f"Warning: Could not verify existing energy results: {error}", flush=True)

    if not skip_energy:
        # Run batch energy calculation in analysis conda environment
        # Note: This needs to be run in conda analysis environment
        print("\nNote: Energy calculation requires conda 'analysis' environment", flush=True)
        print("Running energy calculation...", flush=True)

        # In multi-node mode, we need to ensure batch_energy only processes files assigned to this node
        # Option 1: Create temporary directory with symlinks (current approach - works but creates temp dirs)
        # Option 2: Modify batch_energy to accept file list (better, but requires changing energy.py)
        # For now, we use Option 1 to avoid modifying energy.py
        temp_input_dir = None
        try:
            if slurm_info["is_multi_node"]:
                # Create temporary directory for this node's files
                # Use symlinks to avoid copying files (saves disk space and time)
                temp_input_dir = os.path.join(args.output_dir, f"_temp_input_node_{slurm_info['procid']}")
                print(f"[Node {slurm_info['procid']}] Creating temporary input directory with symlinks: {temp_input_dir}", flush=True)
                os.makedirs(temp_input_dir, exist_ok=True)

                # Create symlinks to the assigned files (preserves original paths for bond files)
                print(f"[Node {slurm_info['procid']}] Creating symlinks for {len(pdb_files)} files...", flush=True)
                for pdb_file in pdb_files:
                    # Get original file path (may be in _cif_to_pdb subdirectory)
                    original_file = pdb_file
                    # Create symlink in temp directory
                    link_name = os.path.join(temp_input_dir, os.path.basename(pdb_file))
                    if not os.path.exists(link_name):
                        try:
                            # Use absolute path for symlink to ensure it works
                            os.symlink(os.path.abspath(original_file), link_name)
                        except OSError:
                            # If symlink fails (e.g., on Windows or cross-filesystem), copy file
                            # This should be rare on Linux clusters
                            print(f"  Warning: Symlink failed for {pdb_file}, copying instead", flush=True)
                            shutil.copy2(original_file, link_name)

                # Use temporary directory for batch_energy
                input_dir_for_energy = temp_input_dir
                print(f"[Node {slurm_info['procid']}] Using temporary input directory: {temp_input_dir}", flush=True)
            else:
                input_dir_for_energy = args.input_dir

            # Import and run in current environment (should be analysis)
            energy_df = batch_energy(
                pdb_folder=input_dir_for_energy,
                output_dir=args.output_dir,
                num_workers=args.n_cores,
                relax=args.relax,
                save_results=True,
                compute_pnear=False,  # Don't compute PNear as requested
                save_relaxed_pdb=True,
                relaxed_pdb_dir=relaxed_dir,
                resume_from_relaxed=args.resume_from_relaxed,
                checkpoint_path=energy_csv,
                link_constraints=link_constraints,
                auto_head_tail_bond=auto_head_tail_bond,
                link_csv_path=args.link_config,
                constraint_weight=args.constraint_weight,
                constraint_dihedral_sigma_deg=args.constraint_dihedral_sigma,
                constrain_in_relax=args.constrain_in_relax,
                extract_dslf_fa13=args.extract_dslf_fa13,
                extract_interchain_dslf_energy=args.extract_interchain_dslf_energy,
                interchain_dslf_missing_penalty=args.interchain_dslf_missing_penalty,
                extract_fa_dun=args.extract_fa_dun,
                extract_packstat=args.extract_packstat,
                target_chain_id=args.chain,  # Calculate target chain energy for stability assessment
                exclude_interchain_covalent_from_binding=args.exclude_interchain_covalent_from_binding,
            )
            print(f"Energy calculation complete. Results saved to {energy_dir}", flush=True)

            # batch_energy writes directly to the node-specific checkpoint in multi-node mode.
            default_energy_csv = os.path.join(energy_dir, "Energy_results.csv")
            if slurm_info["is_multi_node"] and not os.path.exists(energy_csv) and os.path.exists(default_energy_csv):
                # Move to node-specific name
                if os.path.exists(energy_csv):
                    # Merge with existing if any
                    existing_df = pd.read_csv(energy_csv)
                    new_df = pd.read_csv(default_energy_csv)
                    merged_df = pd.concat([existing_df, new_df], ignore_index=True)
                    merged_df = merged_df.drop_duplicates(subset=["PDB"], keep="last")
                    merged_df.to_csv(energy_csv, index=False)
                    os.remove(default_energy_csv)
                else:
                    os.rename(default_energy_csv, energy_csv)
                print(f"Renamed energy results to node-specific file: {energy_csv}", flush=True)

            # Load energy results from CSV if available
            if os.path.exists(energy_csv):
                energy_df = pd.read_csv(energy_csv)
                print(f"Loaded energy results from {energy_csv}", flush=True)
        except Exception as e:
            print(f"Error during energy calculation: {e}", flush=True)
            import traceback
            traceback.print_exc()
            # Try to load existing results if available
            if os.path.exists(energy_csv):
                print(f"Loading existing energy results from {energy_csv}", flush=True)
                energy_df = pd.read_csv(energy_csv)
            else:
                print("No existing energy results found. Continuing without energy data.", flush=True)
                energy_df = pd.DataFrame()
        finally:
            # Clean up temporary directory
            if temp_input_dir and os.path.exists(temp_input_dir):
                try:
                    shutil.rmtree(temp_input_dir)
                    print(f"Cleaned up temporary input directory: {temp_input_dir}", flush=True)
                except Exception as e:
                    print(f"Warning: Could not remove temporary directory {temp_input_dir}: {e}", flush=True)
    else:
        # Load existing energy results
        energy_df = pd.read_csv(energy_csv)
        print(f"Loaded existing energy results from {energy_csv}", flush=True)

    # In multi-node mode, merge energy results from all nodes (only on main node)
    if slurm_info["is_multi_node"] and slurm_info["procid"] == 0:
        print(f"\n{'='*80}", flush=True)
        print("Merging energy results from all nodes...", flush=True)
        print(f"{'='*80}", flush=True)

        # Wait for all nodes to finish and write their energy CSVs with polling and file integrity checks
        import time
        all_energy_results = []
        max_wait_time = 600  # Maximum wait time in seconds (10 minutes)
        wait_interval = 5    # Check every 5 seconds
        waited_time = 0

        while waited_time < max_wait_time:
            all_found = True
            all_energy_results = []

            for procid in range(slurm_info["ntasks"]):
                node_energy_csv = os.path.join(energy_dir, f"Energy_results_node_{procid}.csv")
                if os.path.exists(node_energy_csv):
                    try:
                        # Check file size stability (not being written)
                        size1 = os.path.getsize(node_energy_csv)
                        time.sleep(0.5)
                        size2 = os.path.getsize(node_energy_csv)

                        if size1 == size2 and size1 > 0:
                            # File size is stable, try to read it
                            node_df = pd.read_csv(node_energy_csv)
                            if not node_df.empty:
                                all_energy_results.append(node_df)
                                if waited_time == 0 or len(all_energy_results) == slurm_info["ntasks"]:
                                    print(f"  ✓ Found energy results from node {procid}: {len(node_df)} structures", flush=True)
                            else:
                                # Empty file, might still be writing
                                all_found = False
                                if waited_time == 0:
                                    print(f"  ⏳ Node {procid} energy CSV exists but is empty, waiting...", flush=True)
                        else:
                            # File size changed, still being written
                            all_found = False
                            if waited_time == 0:
                                print(f"  ⏳ Node {procid} energy CSV is being written, waiting...", flush=True)
                    except (pd.errors.EmptyDataError, pd.errors.ParserError, IOError) as e:
                        # File might be incomplete or locked, wait more
                        all_found = False
                        if waited_time == 0:
                            print(f"  ⏳ Node {procid} energy CSV exists but may be incomplete ({str(e)[:50]}), waiting...", flush=True)
                else:
                    all_found = False
                    if waited_time == 0:
                        print(f"  ⏳ Waiting for node {procid} energy results...", flush=True)

            if all_found and len(all_energy_results) == slurm_info["ntasks"]:
                break

            time.sleep(wait_interval)
            waited_time += wait_interval

            if waited_time > 0 and waited_time % 30 == 0:
                print(f"  ⏳ Still waiting for energy results... ({waited_time}s elapsed, {len(all_energy_results)}/{slurm_info['ntasks']} nodes ready)", flush=True)

        # Collect any remaining results (fallback if not all found)
        if not all_energy_results or len(all_energy_results) < slurm_info["ntasks"]:
            if waited_time >= max_wait_time:
                print(f"  ⚠ Warning: Not all energy results completed within {max_wait_time}s, collecting available results...", flush=True)
            for procid in range(slurm_info["ntasks"]):
                node_energy_csv = os.path.join(energy_dir, f"Energy_results_node_{procid}.csv")
                if os.path.exists(node_energy_csv):
                    # Check if already loaded
                    already_loaded = False
                    # Simple check: if we have results, assume we might have loaded this node
                    # (This is a best-effort approach)
                    try:
                        size1 = os.path.getsize(node_energy_csv)
                        time.sleep(0.5)
                        size2 = os.path.getsize(node_energy_csv)
                        if size1 == size2 and size1 > 0:
                            node_df = pd.read_csv(node_energy_csv)
                            if not node_df.empty:
                                # Check if this node's data is already in all_energy_results
                                # by checking if we have the right number of results
                                # (This is approximate, but should work in most cases)
                                all_energy_results.append(node_df)
                                print(f"  ✓ Loaded energy results from node {procid}: {len(node_df)} structures", flush=True)
                    except Exception as e:
                        print(f"  ⚠ Warning: Could not load energy results from node {procid}: {e}", flush=True)

        if all_energy_results:
            # Merge all energy results
            merged_energy_df = pd.concat(all_energy_results, ignore_index=True)
            # Deduplicate by PDB name (keep last occurrence)
            merged_energy_df = merged_energy_df.drop_duplicates(subset=["PDB"], keep="last")

            # Save merged results
            final_energy_csv = os.path.join(energy_dir, "Energy_results.csv")
            merged_energy_df.to_csv(final_energy_csv, index=False)
            if len(all_energy_results) == slurm_info["ntasks"]:
                print(f"\n✓ Merged energy results from all {len(all_energy_results)} nodes", flush=True)
            else:
                print(f"\n✓ Merged energy results from {len(all_energy_results)}/{slurm_info['ntasks']} nodes", flush=True)
            print(f"  Total structures: {len(merged_energy_df)}", flush=True)
            print(f"  Saved to: {final_energy_csv}", flush=True)
        else:
            print(f"\n⚠ Warning: No energy results found from any node", flush=True)

    # Load the final energy CSV (merged in multi-node mode, or single node CSV)
    # IMPORTANT: In multi-node mode, each node should only use its own energy results for Step 3 and Step 4
    # The merged energy CSV is only used for final merging by main node (procid=0) at the very end
    # This ensures that each node's all_metrics_node_X.csv only contains structures it actually processed
    if slurm_info["is_multi_node"]:
        # In multi-node mode, each node uses its own node-specific CSV for Step 3 and Step 4
        # The merged Energy_results.csv is only used for final merging by main node
        # So we keep using the node-specific CSV that was already loaded
        pass  # energy_df is already loaded from node-specific CSV above
    elif not slurm_info["is_multi_node"]:
        # Single node mode: use the CSV we already loaded
        pass
    else:
        # This branch should not be reached, but keep for safety
        pass

    # Step 3: HighFold evaluation for each structure
    print("\n" + "=" * 80, flush=True)
    print("Step 3: Running HighFold predictions and calculating scRMSD and sidechain RMSD...", flush=True)
    print("=" * 80, flush=True)

    # Note: MSA database preloading was done at the beginning, so it should be ready now
    if args.msa_mode != "single_sequence" and args.msa_db_path:
        print(f"Using preloaded MSA database from {args.msa_db_path} (loaded in background)", flush=True)
        print("", flush=True)  # Empty line for readability

    # Find relaxed PDB files
    # Note: In multi-node mode, we need to get ALL relaxed files first, then split
    # because relaxed files might be created by other nodes
    all_relaxed_pdb_files = sorted(glob.glob(os.path.join(relaxed_dir, "*_relaxed.pdb")))
    if not all_relaxed_pdb_files:
        # Fallback to original PDB files if no relaxed ones
        print("Warning: No relaxed PDB files found, using original files", flush=True)
        all_relaxed_pdb_files = pdb_files

    # In multi-node mode, split relaxed files for this node
    # Match relaxed files to the PDB files assigned to this node
    if slurm_info["is_multi_node"]:
        # Get base names of PDB files assigned to this node
        node_pdb_basenames = {os.path.splitext(os.path.basename(f))[0].replace("_relaxed", "") for f in pdb_files}
        relaxed_pdb_files = [
            f for f in all_relaxed_pdb_files
            if os.path.splitext(os.path.basename(f))[0].replace("_relaxed", "") in node_pdb_basenames
        ]
        print(f"[Multi-node] Node {slurm_info.get('nodeid', slurm_info['procid'])}: "
              f"processing {len(relaxed_pdb_files)}/{len(all_relaxed_pdb_files)} relaxed structures", flush=True)
        if len(relaxed_pdb_files) < len(node_pdb_basenames):
            missing = len(node_pdb_basenames) - len(relaxed_pdb_files)
            print(f"  Warning: {missing} relaxed PDB files are missing for this node's assigned files", flush=True)
            print(f"  This may happen if energy calculation was skipped but some relaxed files are missing", flush=True)
    else:
        relaxed_pdb_files = all_relaxed_pdb_files

    failed_energy_names = {
        canonical_name(str(row['PDB'])) for row in energy_df.to_dict('records')
        if record_errors(row)
    }
    relaxed_pdb_files = [
        path for path in relaxed_pdb_files
        if canonical_name(path) not in failed_energy_names and os.path.getsize(path) > 0
    ]

    print(f"Evaluating {len(relaxed_pdb_files)} structures...", flush=True)

    # Check if SAP calculation can be skipped (check if SAP results exist in energy CSV or all_metrics CSV)
    skip_sap = False
    all_metrics_csv = os.path.join(args.output_dir, "all_metrics.csv")

    if os.path.exists(all_metrics_csv):
        try:
            existing_metrics_df = pd.read_csv(all_metrics_csv)
            if "SAP_total" in existing_metrics_df.columns and "SAP_mean" in existing_metrics_df.columns:
                # Check if we have SAP results for all relaxed structures
                relaxed_basenames = {os.path.basename(f).replace("_relaxed.pdb", "").replace(".pdb", "") for f in relaxed_pdb_files}
                metrics_pdb_names = set(existing_metrics_df["PDB"].astype(str).str.replace("_relaxed", "").str.replace(".pdb", ""))

                # Check if all relaxed files have SAP results
                if relaxed_basenames.issubset(metrics_pdb_names):
                    # Check if SAP values are not all NaN
                    sap_valid = existing_metrics_df["SAP_total"].notna().sum()
                    if sap_valid > 0:
                        skip_sap = True
                        print(f"\n✓ SAP results already exist in {all_metrics_csv}", flush=True)
                        print(f"  Found SAP results for {sap_valid} structures", flush=True)
                        print(f"  Skipping SAP calculation step...", flush=True)
        except Exception as e:
            print(f"Warning: Could not verify existing SAP results: {e}", flush=True)
            skip_sap = False

    # Also check energy CSV for SAP results
    if not skip_sap and os.path.exists(energy_csv):
        try:
            existing_energy_df = pd.read_csv(energy_csv)
            if "SAP_total" in existing_energy_df.columns and "SAP_mean" in existing_energy_df.columns:
                relaxed_basenames = {os.path.basename(f).replace("_relaxed.pdb", "").replace(".pdb", "") for f in relaxed_pdb_files}
                energy_pdb_names = set(existing_energy_df["PDB"].astype(str).str.replace("_relaxed", "").str.replace(".pdb", ""))

                if relaxed_basenames.issubset(energy_pdb_names):
                    sap_valid = existing_energy_df["SAP_total"].notna().sum()
                    if sap_valid > 0:
                        skip_sap = True
                        print(f"\n✓ SAP results already exist in {energy_csv}", flush=True)
                        print(f"  Found SAP results for {sap_valid} structures", flush=True)
                        print(f"  Skipping SAP calculation step...", flush=True)
        except Exception as e:
            pass

    if not skip_sap:
        # Also calculate SAP for all relaxed structures (target chain only)
        print(f"\nCalculating SAP for all structures (chain {args.chain})...", flush=True)
        sap_results = []
        chain_dir = os.path.join(args.output_dir, f"chain{args.chain}_extracted")
        for i, relaxed_pdb in enumerate(relaxed_pdb_files):
            pdb_name = os.path.basename(relaxed_pdb).replace("_relaxed.pdb", "").replace(".pdb", "")
            print(f"  [{i+1}/{len(relaxed_pdb_files)}] Calculating SAP for {pdb_name}...", flush=True)
            try:
                import pyrosetta
                from pyrosetta import rosetta

                if not rosetta.basic.was_init_called():
                    worker_init()

                # Extract target chain for SAP calculation
                chain_pdb = os.path.join(chain_dir, f"{pdb_name}_chain{args.chain}.pdb")
                if not os.path.exists(chain_pdb):
                    # Extract if not exists
                    extract_chain_a_pdb(relaxed_pdb, chain_pdb, args.chain)

                if os.path.exists(chain_pdb):
                    pose = pyrosetta.pose_from_pdb(chain_pdb)
                    detect_disulfides_safe(pose)
                    sap_total, sap_mean, nres = calculate_sap_metrics(pose)
                    sap_results.append({
                        "PDB": pdb_name,
                        "SAP_total": float(sap_total),
                        "SAP_mean": float(sap_mean),
                    })
                else:
                    sap_results.append({
                        "PDB": pdb_name,
                        "SAP_total": None,
                        "SAP_mean": None,
                        "SAP_Error": f"Failed to extract chain {args.chain}",
                    })
            except Exception as e:
                print(f"    Error: {e}", flush=True)
                sap_results.append({
                    "PDB": pdb_name,
                    "SAP_total": None,
                    "SAP_mean": None,
                    "SAP_Error": str(e),
                })

        sap_df = pd.DataFrame(sap_results)
        print(f"SAP calculation complete for {len(sap_df)} structures", flush=True)
    else:
        # Extract SAP results from existing CSV
        if os.path.exists(all_metrics_csv):
            existing_metrics_df = pd.read_csv(all_metrics_csv)
            if "PDB" in existing_metrics_df.columns and "SAP_total" in existing_metrics_df.columns:
                sap_df = existing_metrics_df[["PDB", "SAP_total", "SAP_mean"]].copy()
                sap_df["PDB"] = sap_df["PDB"].astype(str).str.replace("_relaxed", "").str.replace(".pdb", "")
                # Deduplicate: keep first non-null SAP value per PDB
                sap_df = sap_df.dropna(subset=["SAP_total"]).drop_duplicates(subset=["PDB"], keep="first")
            else:
                sap_df = pd.DataFrame(columns=["PDB", "SAP_total", "SAP_mean"])
        elif os.path.exists(energy_csv):
            existing_energy_df = pd.read_csv(energy_csv)
            if "PDB" in existing_energy_df.columns and "SAP_total" in existing_energy_df.columns:
                sap_df = existing_energy_df[["PDB", "SAP_total", "SAP_mean"]].copy()
                sap_df["PDB"] = sap_df["PDB"].astype(str).str.replace("_relaxed", "").str.replace(".pdb", "")
                # Deduplicate: keep first non-null SAP value per PDB
                sap_df = sap_df.dropna(subset=["SAP_total"]).drop_duplicates(subset=["PDB"], keep="first")
            else:
                sap_df = pd.DataFrame(columns=["PDB", "SAP_total", "SAP_mean"])
        else:
            sap_df = pd.DataFrame(columns=["PDB", "SAP_total", "SAP_mean"])

    # Check which HighFold results already exist
    highfold_dir = os.path.join(args.output_dir, "highfold")
    existing_highfold_results = {}

    # Check existing all_metrics.csv for HighFold results
    if os.path.exists(all_metrics_csv):
        try:
            existing_metrics_df = pd.read_csv(all_metrics_csv)
            # Check for existing results (with backward compatibility)
            has_sc_rmsd = "scRMSD" in existing_metrics_df.columns
            has_backbone_rmsd = "backboneRMSD" in existing_metrics_df.columns
            has_sidechain_rmsd = "sidechainRMSD" in existing_metrics_df.columns

            if "PLDDT" in existing_metrics_df.columns and (has_sc_rmsd or has_backbone_rmsd):
                for _, row in existing_metrics_df.iterrows():
                    pdb_name = str(row.get("PDB", "")).replace("_relaxed", "").replace(".pdb", "")
                    plddt = row.get("PLDDT")

                    # Backward compatibility: if backboneRMSD exists, use it as scRMSD
                    # Otherwise use scRMSD (which should be backbone RMSD in new format)
                    if has_backbone_rmsd:
                        sc_rmsd = row.get("backboneRMSD")  # Old format: backboneRMSD -> scRMSD
                    else:
                        sc_rmsd = row.get("scRMSD")

                    sidechain_rmsd = row.get("sidechainRMSD")
                    # 若 CSV 已有 sidechainRMSD 列，则三者齐全才视为可跳过（避免仅有 PLDDT+sc 而侧链 RMSD 永远空）
                    sc_ok = pd.notna(plddt) and pd.notna(sc_rmsd)
                    if has_sidechain_rmsd:
                        sc_ok = sc_ok and pd.notna(sidechain_rmsd)
                    if sc_ok:
                        existing_highfold_results[pdb_name] = {
                            "PLDDT": float(plddt),
                            "scRMSD": float(sc_rmsd) if pd.notna(sc_rmsd) else None,
                            "sidechainRMSD": float(sidechain_rmsd) if pd.notna(sidechain_rmsd) else None,
                        }
        except Exception as e:
            print(f"Warning: Could not read existing HighFold results: {e}", flush=True)

    # 注意：不要在仅有磁盘 highfold/ 预测结果时，把结构从 evaluate 队列里整段跳过。
    # evaluate_single_structure 内部会在 highfold 目录已有预测时跳过 ColabFold，但仍会补算 scRMSD / sidechainRMSD。
    # 若这里用 PLDDT-only 缓存跳过 evaluate，会导致 CSV 里 PLDDT 有值而 RMSD 永远为空。

    # Filter out structures that already have HighFold results
    relaxed_pdb_files_to_process = []
    highfold_results_from_cache = []

    for relaxed_pdb in relaxed_pdb_files:
        pdb_name = os.path.basename(relaxed_pdb).replace("_relaxed.pdb", "").replace(".pdb", "")
        if pdb_name in existing_highfold_results:
            # Use existing result
            cached_result = existing_highfold_results[pdb_name].copy()
            cached_result["PDB"] = pdb_name
            highfold_results_from_cache.append(cached_result)
            sidechain_rmsd = cached_result.get('sidechainRMSD', 'N/A')
            print(f"  ✓ Skipping {pdb_name}: PLDDT={cached_result['PLDDT']}, scRMSD={cached_result['scRMSD']}, sidechainRMSD={sidechain_rmsd} (already computed)", flush=True)
        else:
            # Need to process
            relaxed_pdb_files_to_process.append(relaxed_pdb)

    if highfold_results_from_cache:
        print(f"\n✓ Found {len(highfold_results_from_cache)} existing HighFold results, skipping...", flush=True)

    # HighFold evaluation (with multi-GPU support)
    if relaxed_pdb_files_to_process:
        print(f"\nRunning HighFold predictions for {len(relaxed_pdb_files_to_process)} structures...", flush=True)

        # Determine GPU configuration
        # Check if CPU mode is forced via JAX_PLATFORMS
        use_cpu_mode = os.environ.get("JAX_PLATFORMS", "").lower() == "cpu"

        if args.gpus:
            gpu_ids = [gid.strip() for gid in args.gpus.split(',')]
            use_multi_gpu = len(gpu_ids) > 1 or args.jobs_per_gpu > 1
        else:
            # If CPU mode is forced, use special "cpu" identifier
            if use_cpu_mode:
                gpu_ids = ["cpu"]
                print("CPU mode detected (JAX_PLATFORMS=cpu), using CPU for HighFold", flush=True)
                # In CPU mode, enable parallel processing if jobs_per_gpu > 1
                use_multi_gpu = args.jobs_per_gpu > 1
            else:
                gpu_ids = [str(args.gpu_id)]
                use_multi_gpu = False

        # Auto-calculate XLA memory fraction based on jobs_per_gpu to avoid OOM
        # Formula: base_fraction / jobs_per_gpu, with bounds [0.05, base_fraction]
        # base_fraction can be set via XLA_MEM_BASE_FRACTION env var (default: 0.75)
        # Higher values (e.g., 0.9) use more GPU memory but leave less safety margin
        # This ensures total memory usage across all processes doesn't exceed GPU capacity

        # IMPORTANT: Remove deprecated XLA_PYTHON_CLIENT_MEM_FRACTION if present
        # JAX now only uses XLA_CLIENT_MEM_FRACTION, and having both causes an error
        if "XLA_PYTHON_CLIENT_MEM_FRACTION" in os.environ:
            del os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]
            print("Removed deprecated XLA_PYTHON_CLIENT_MEM_FRACTION environment variable", flush=True)

        if "XLA_CLIENT_MEM_FRACTION" not in os.environ:
            # Get base fraction from environment or use default 0.75
            base_fraction = float(os.environ.get("XLA_MEM_BASE_FRACTION", "0.75"))

            if use_multi_gpu and args.jobs_per_gpu > 1:
                # For multi-process: divide memory equally among processes
                auto_mem_fraction = min(base_fraction, max(0.05, base_fraction / args.jobs_per_gpu))
                os.environ["XLA_CLIENT_MEM_FRACTION"] = str(auto_mem_fraction)
                print(f"Auto-setting XLA_CLIENT_MEM_FRACTION={auto_mem_fraction:.3f} based on --jobs_per_gpu={args.jobs_per_gpu} (base_fraction={base_fraction})", flush=True)
            else:
                # Single process: use base_fraction
                os.environ["XLA_CLIENT_MEM_FRACTION"] = str(base_fraction)
                print(f"Using XLA_CLIENT_MEM_FRACTION={base_fraction:.3f} for single process", flush=True)
        else:
            print(f"Using XLA_CLIENT_MEM_FRACTION={os.environ['XLA_CLIENT_MEM_FRACTION']} from environment", flush=True)

        if use_multi_gpu:
            # Multi-GPU parallel processing (or CPU mode with multiple workers)
            if use_cpu_mode:
                print(f"Using CPU mode parallel processing: {args.jobs_per_gpu} concurrent tasks", flush=True)
            else:
                print(f"Using multi-GPU parallel processing: GPUs={args.gpus}, jobs_per_gpu={args.jobs_per_gpu}", flush=True)
            new_highfold_results = run_highfold_parallel(
                relaxed_pdb_files=relaxed_pdb_files_to_process,
                output_dir=args.output_dir,
                gpu_ids=gpu_ids,
                jobs_per_gpu=args.jobs_per_gpu,
                chain_id=args.chain,
                msa_mode=args.msa_mode,
                msa_threads=args.msa_threads,
                max_msa=args.max_msa,
                msa_db_path=args.msa_db_path,
                num_recycle=args.num_recycle,
                num_samples=args.num_samples,
                no_disulfide_constraints=args.no_disulfide_constraints,
                no_cyclic_constraints=args.no_cyclic_constraints,
            )
        else:
            # Single GPU sequential processing (or CPU mode)
            if gpu_ids[0] == "cpu":
                print("Using CPU mode for HighFold", flush=True)
                gpu_id_for_call = "cpu"
            else:
                print(f"Using single GPU: {gpu_ids[0]}", flush=True)
                gpu_id_for_call = int(gpu_ids[0])

            new_highfold_results = []
            for i, relaxed_pdb in enumerate(relaxed_pdb_files_to_process):
                print(f"\n[{i+1}/{len(relaxed_pdb_files_to_process)}] Processing {os.path.basename(relaxed_pdb)}", flush=True)
                result = evaluate_single_structure(
                    pdb_path=relaxed_pdb,
                    relaxed_pdb_path=relaxed_pdb,
                    output_dir=args.output_dir,
                    gpu_id=gpu_id_for_call,
                    chain_id=args.chain,
                    msa_mode=args.msa_mode,
                    msa_threads=args.msa_threads,
                    max_msa=args.max_msa,
                    msa_db_path=args.msa_db_path,
                    num_recycle=args.num_recycle,
                    num_samples=args.num_samples,
                    no_disulfide_constraints=args.no_disulfide_constraints,
                    no_cyclic_constraints=args.no_cyclic_constraints,
                )
                new_highfold_results.append(result)
                pdb_name = os.path.basename(relaxed_pdb).replace("_relaxed.pdb", "").replace(".pdb", "")
                plddt = result.get('PLDDT', 'N/A')
                sc_rmsd = result.get('scRMSD', 'N/A')
                sidechain_rmsd = result.get('sidechainRMSD', 'N/A')
                print(f"  ✓ {pdb_name}: PLDDT={plddt}, scRMSD={sc_rmsd}, sidechainRMSD={sidechain_rmsd}", flush=True)

        # Combine cached and new results
        highfold_results = highfold_results_from_cache + new_highfold_results
    else:
        print(f"\n✓ All HighFold results already exist, skipping HighFold prediction step...", flush=True)
        highfold_results = highfold_results_from_cache

    highfold_df = pd.DataFrame(highfold_results)
    complex_df = pd.DataFrame()

    if args.run_complex_highfold:
        print("\n" + "=" * 80, flush=True)
        print("Step 3.5: Running optional HighFold2 complex prediction for iPTM/IPAE...", flush=True)
        print("=" * 80, flush=True)
        print(f"Complex binder chain: {args.complex_binder_chain}", flush=True)
        print(f"Complex receptor chain(s): {args.complex_receptor_chains}", flush=True)
        print(f"Complex only missing: {args.complex_only_missing}", flush=True)
        print(f"Recompute complex HighFold: {args.recompute_complex_highfold}", flush=True)

        existing_complex_results = {}
        if args.complex_only_missing and not args.recompute_complex_highfold and os.path.exists(all_metrics_csv):
            try:
                existing_metrics_df = pd.read_csv(all_metrics_csv)
                if all(col in existing_metrics_df.columns for col in COMPLEX_CORE_METRIC_COLUMNS):
                    cache_cols = COMPLEX_METRIC_COLUMNS + [
                        "Complex_HighFold_Error",
                        "Complex_Binder_Chain",
                        "Complex_Receptor_Chains",
                        "Complex_Binder_Length",
                        "Complex_Receptor_Length",
                    ]
                    for _, row in existing_metrics_df.iterrows():
                        pdb_name = str(row.get("PDB", "")).replace("_relaxed", "").replace(".pdb", "")
                        if not pdb_name:
                            continue
                        if all(pd.notna(row.get(col)) for col in COMPLEX_CORE_METRIC_COLUMNS):
                            cached_result = {"PDB": pdb_name}
                            for col in cache_cols:
                                if col in existing_metrics_df.columns:
                                    cached_result[col] = row.get(col)
                            existing_complex_results[pdb_name] = cached_result
            except Exception as e:
                print(f"Warning: Could not read existing complex metrics from all_metrics.csv: {e}", flush=True)

        complex_pdb_files_to_process = []
        complex_results_from_cache = []
        for relaxed_pdb in relaxed_pdb_files:
            pdb_name = os.path.basename(relaxed_pdb).replace("_relaxed.pdb", "").replace(".pdb", "")
            if pdb_name in existing_complex_results:
                cached_result = existing_complex_results[pdb_name].copy()
                complex_results_from_cache.append(cached_result)
                print(
                    f"  ✓ Skipping complex {pdb_name}: Complex_iPTM={cached_result.get('Complex_iPTM')}, "
                    f"Complex_IPAE_mean={cached_result.get('Complex_IPAE_mean')} (already computed)",
                    flush=True,
                )
            else:
                complex_pdb_files_to_process.append(relaxed_pdb)

        if complex_results_from_cache:
            print(f"\n✓ Found {len(complex_results_from_cache)} existing complete complex metric rows", flush=True)

        if complex_pdb_files_to_process:
            print(f"\nRunning HighFold2 complex evaluation for {len(complex_pdb_files_to_process)} structures...", flush=True)

            use_cpu_mode = os.environ.get("JAX_PLATFORMS", "").lower() == "cpu"
            if args.gpus:
                gpu_ids = [gid.strip() for gid in args.gpus.split(",") if gid.strip()]
                use_multi_gpu = len(gpu_ids) > 1 or args.jobs_per_gpu > 1
            else:
                if use_cpu_mode:
                    gpu_ids = ["cpu"]
                    print("CPU mode detected (JAX_PLATFORMS=cpu), using CPU for complex HighFold", flush=True)
                    use_multi_gpu = args.jobs_per_gpu > 1
                else:
                    gpu_ids = [str(args.gpu_id)]
                    use_multi_gpu = False

            if "XLA_PYTHON_CLIENT_MEM_FRACTION" in os.environ:
                del os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]
                print("Removed deprecated XLA_PYTHON_CLIENT_MEM_FRACTION environment variable", flush=True)

            if "XLA_CLIENT_MEM_FRACTION" not in os.environ:
                base_fraction = float(os.environ.get("XLA_MEM_BASE_FRACTION", "0.75"))
                if use_multi_gpu and args.jobs_per_gpu > 1:
                    auto_mem_fraction = min(base_fraction, max(0.05, base_fraction / args.jobs_per_gpu))
                    os.environ["XLA_CLIENT_MEM_FRACTION"] = str(auto_mem_fraction)
                    print(
                        f"Auto-setting XLA_CLIENT_MEM_FRACTION={auto_mem_fraction:.3f} "
                        f"for complex HighFold based on --jobs_per_gpu={args.jobs_per_gpu}",
                        flush=True,
                    )
                else:
                    os.environ["XLA_CLIENT_MEM_FRACTION"] = str(base_fraction)
                    print(f"Using XLA_CLIENT_MEM_FRACTION={base_fraction:.3f} for complex HighFold", flush=True)
            else:
                print(f"Using XLA_CLIENT_MEM_FRACTION={os.environ['XLA_CLIENT_MEM_FRACTION']} from environment", flush=True)

            if use_multi_gpu:
                if use_cpu_mode:
                    print(f"Using CPU mode parallel complex processing: {args.jobs_per_gpu} concurrent tasks", flush=True)
                else:
                    print(f"Using multi-GPU complex processing: GPUs={args.gpus}, jobs_per_gpu={args.jobs_per_gpu}", flush=True)
                new_complex_results = run_complex_highfold_parallel(
                    relaxed_pdb_files=complex_pdb_files_to_process,
                    output_dir=args.output_dir,
                    gpu_ids=gpu_ids,
                    jobs_per_gpu=args.jobs_per_gpu,
                    binder_chain_id=args.complex_binder_chain,
                    receptor_chain_ids=args.complex_receptor_chains,
                    msa_mode=args.msa_mode,
                    msa_threads=args.msa_threads,
                    max_msa=args.max_msa,
                    msa_db_path=args.msa_db_path,
                    num_recycle=args.num_recycle,
                    num_samples=args.num_samples,
                    recompute_complex_highfold=args.recompute_complex_highfold,
                )
            else:
                if gpu_ids[0] == "cpu":
                    print("Using CPU mode for complex HighFold", flush=True)
                    gpu_id_for_call = "cpu"
                else:
                    print(f"Using single GPU for complex HighFold: {gpu_ids[0]}", flush=True)
                    gpu_id_for_call = int(gpu_ids[0])

                new_complex_results = []
                for i, relaxed_pdb in enumerate(complex_pdb_files_to_process):
                    pdb_name = os.path.basename(relaxed_pdb).replace("_relaxed.pdb", "").replace(".pdb", "")
                    print(f"\n[{i+1}/{len(complex_pdb_files_to_process)}] Processing complex metrics for {pdb_name}", flush=True)
                    result = evaluate_complex_structure(
                        relaxed_pdb_path=relaxed_pdb,
                        output_dir=args.output_dir,
                        gpu_id=gpu_id_for_call,
                        binder_chain_id=args.complex_binder_chain,
                        receptor_chain_ids=args.complex_receptor_chains,
                        msa_mode=args.msa_mode,
                        msa_threads=args.msa_threads,
                        max_msa=args.max_msa,
                        msa_db_path=args.msa_db_path,
                        num_recycle=args.num_recycle,
                        num_samples=args.num_samples,
                        recompute_complex_highfold=args.recompute_complex_highfold,
                    )
                    new_complex_results.append(result)
                    print(
                        f"  ✓ {pdb_name}: Complex_iPTM={result.get('Complex_iPTM', 'N/A')}, "
                        f"Complex_IPAE_mean={result.get('Complex_IPAE_mean', 'N/A')}",
                        flush=True,
                    )

            complex_results = complex_results_from_cache + new_complex_results
        else:
            print("\n✓ All requested complex metrics already exist, skipping complex HighFold step...", flush=True)
            complex_results = complex_results_from_cache

        complex_df = pd.DataFrame(complex_results)

    # Step 4: Merge all results
    print("\n" + "=" * 80, flush=True)
    print("Step 4: Aggregating all metrics...", flush=True)
    print("=" * 80, flush=True)

    # Prepare base names for merging
    def get_base_name(pdb_name):
        return str(pdb_name).replace("_relaxed", "").replace(".pdb", "").strip()

    # Helper function to deduplicate dataframe by PDB_base
    # Priority: 1) Has_Ligand=True (more meaningful Binding_Energy), 2) Relaxed=True (optimized structure),
    # 3) Rows with more non-null data (especially HighFold metrics like PLDDT, scRMSD), 4) first occurrence
    def deduplicate_by_base(df, pdb_col="PDB", base_col="PDB_base"):
        if df.empty or base_col not in df.columns:
            return df

        # Important columns that should be prioritized when choosing which row to keep
        # These are typically computed later in the pipeline and may be missing in some rows
        important_cols = ["PLDDT", "scRMSD", "sidechainRMSD", "SAP_total", "SAP_mean", "Sequence"] + COMPLEX_CORE_METRIC_COLUMNS

        def count_non_null_important(row):
            """Count non-null values in important columns for a row."""
            if important_cols:
                return sum(1 for col in important_cols if col in row.index and pd.notna(row[col]))
            return 0

        # Group by PDB_base and keep one row per group
        deduplicated_rows = []
        for base_name, group in df.groupby(base_col):
            if len(group) == 1:
                # Only one row, keep it
                deduplicated_rows.append(group.iloc[0])
            else:
                # Multiple rows, apply priority rules
                # Priority 1: Has_Ligand=True (if Has_Ligand column exists)
                if "Has_Ligand" in group.columns:
                    has_ligand_rows = group[group["Has_Ligand"] == True]
                    if not has_ligand_rows.empty:
                        # Among rows with ligand, prefer Relaxed=True if Relaxed column exists
                        if "Relaxed" in has_ligand_rows.columns:
                            relaxed_with_ligand = has_ligand_rows[has_ligand_rows["Relaxed"] == True]
                            if not relaxed_with_ligand.empty:
                                # Among relaxed rows with ligand, prefer row with most important data
                                relaxed_with_ligand = relaxed_with_ligand.copy()
                                relaxed_with_ligand['_non_null_count'] = relaxed_with_ligand.apply(count_non_null_important, axis=1)
                                best_idx = relaxed_with_ligand.nlargest(1, '_non_null_count').index[0]
                                deduplicated_rows.append(group.loc[best_idx])
                            else:
                                # Among has_ligand rows, prefer row with most important data
                                has_ligand_rows = has_ligand_rows.copy()
                                has_ligand_rows['_non_null_count'] = has_ligand_rows.apply(count_non_null_important, axis=1)
                                best_idx = has_ligand_rows.nlargest(1, '_non_null_count').index[0]
                                deduplicated_rows.append(group.loc[best_idx])
                        else:
                            # Among has_ligand rows, prefer row with most important data
                            has_ligand_rows = has_ligand_rows.copy()
                            has_ligand_rows['_non_null_count'] = has_ligand_rows.apply(count_non_null_important, axis=1)
                            best_row = has_ligand_rows.nlargest(1, '_non_null_count').iloc[0]
                            deduplicated_rows.append(best_row.drop('_non_null_count'))
                        continue

                # Priority 2: Relaxed=True (if Relaxed column exists and no Has_Ligand=True found)
                if "Relaxed" in group.columns:
                    relaxed_rows = group[group["Relaxed"] == True]
                    if not relaxed_rows.empty:
                        # Among relaxed rows, prefer row with most important data
                        relaxed_rows = relaxed_rows.copy()
                        relaxed_rows['_non_null_count'] = relaxed_rows.apply(count_non_null_important, axis=1)
                        best_idx = relaxed_rows.nlargest(1, '_non_null_count').index[0]
                        deduplicated_rows.append(group.loc[best_idx])
                        continue

                # Priority 3: Contains "_relaxed" in PDB name
                relaxed_name_rows = group[group[pdb_col].astype(str).str.contains("_relaxed", na=False)]
                if not relaxed_name_rows.empty:
                    # Among relaxed name rows, prefer row with most important data
                    relaxed_name_rows = relaxed_name_rows.copy()
                    relaxed_name_rows['_non_null_count'] = relaxed_name_rows.apply(count_non_null_important, axis=1)
                    best_idx = relaxed_name_rows.nlargest(1, '_non_null_count').index[0]
                    deduplicated_rows.append(group.loc[best_idx])
                else:
                    # Fallback: prefer row with most important data
                    group_copy = group.copy()
                    group_copy['_non_null_count'] = group_copy.apply(count_non_null_important, axis=1)
                    best_idx = group_copy.nlargest(1, '_non_null_count').index[0]
                    deduplicated_rows.append(group.loc[best_idx])

        if deduplicated_rows:
            deduplicated = pd.DataFrame(deduplicated_rows).reset_index(drop=True)
            return deduplicated
        else:
            return df

    def preserve_existing_metrics(new_df, existing_csv):
        """Preserve old all_metrics columns/values while preferring newly computed non-null values."""
        if new_df.empty or not os.path.exists(existing_csv):
            return new_df
        try:
            existing_df = pd.read_csv(existing_csv)
        except Exception as e:
            print(f"Warning: Could not preserve existing metrics from {existing_csv}: {e}", flush=True)
            return new_df
        if existing_df.empty or "PDB" not in existing_df.columns or "PDB" not in new_df.columns:
            return new_df

        old_df = existing_df.copy()
        new_copy = new_df.copy()
        old_df["PDB_base"] = old_df["PDB"].apply(get_base_name)
        new_copy["PDB_base"] = new_copy["PDB"].apply(get_base_name)
        old_df = deduplicate_by_base(old_df, pdb_col="PDB", base_col="PDB_base")
        new_copy = deduplicate_by_base(new_copy, pdb_col="PDB", base_col="PDB_base")

        combined = pd.merge(old_df, new_copy, on="PDB_base", how="outer", suffixes=("_existing", ""))
        ordered_cols = []
        for col in list(new_df.columns) + list(existing_df.columns):
            if col not in ["PDB_base"] and col not in ordered_cols:
                ordered_cols.append(col)

        output = pd.DataFrame()
        output["PDB_base"] = combined["PDB_base"]
        for col in ordered_cols:
            if col == "PDB":
                new_col = "PDB" if "PDB" in combined.columns else None
                old_col = "PDB_existing" if "PDB_existing" in combined.columns else None
            else:
                new_col = col if col in new_copy.columns and col in combined.columns else None
                if col in old_df.columns and col in new_copy.columns:
                    old_col = f"{col}_existing" if f"{col}_existing" in combined.columns else None
                elif col in old_df.columns:
                    old_col = col if col in combined.columns else None
                else:
                    old_col = None

            if new_col and old_col:
                output[col] = combined[new_col].combine_first(combined[old_col])
            elif new_col:
                output[col] = combined[new_col]
            elif old_col:
                output[col] = combined[old_col]

        if "Complex_HighFold_Error" in output.columns and all(col in output.columns for col in COMPLEX_CORE_METRIC_COLUMNS):
            complete_complex_rows = output[COMPLEX_CORE_METRIC_COLUMNS].notna().all(axis=1)
            output.loc[complete_complex_rows, "Complex_HighFold_Error"] = None

        if "PDB" not in output.columns:
            output["PDB"] = output["PDB_base"]
        else:
            output["PDB"] = output["PDB"].fillna(output["PDB_base"])

        cols = [c for c in output.columns if c not in ["PDB", "PDB_base"]]
        cols.insert(0, "PDB")
        preserved = output[cols]
        added_cols = [c for c in existing_df.columns if c not in new_df.columns]
        if added_cols:
            print(f"Preserved existing metric columns: {', '.join(added_cols)}", flush=True)
        return preserved

    # Merge all dataframes
    merged_df = None

    # Start with energy results
    if not energy_df.empty and "PDB" in energy_df.columns:
        energy_df["PDB_base"] = energy_df["PDB"].apply(get_base_name)
        # Deduplicate energy_df before merging
        energy_df = deduplicate_by_base(energy_df, pdb_col="PDB", base_col="PDB_base")
        print(f"Energy results: {len(energy_df)} unique structures after deduplication", flush=True)
        # Check for fa_dun columns
        fa_dun_cols = [col for col in energy_df.columns if col.startswith("fa_dun")]
        if fa_dun_cols:
            print(f"  Found fa_dun columns: {', '.join(fa_dun_cols)}", flush=True)
        # Rename PDB column to avoid merge conflicts
        if "PDB" in energy_df.columns:
            energy_df = energy_df.rename(columns={"PDB": "PDB_energy"})
        merged_df = energy_df.copy()

    # Merge SAP results
    if not sap_df.empty:
        sap_df["PDB_base"] = sap_df["PDB"].apply(get_base_name)
        # Deduplicate sap_df before merging (keep first occurrence)
        sap_df = deduplicate_by_base(sap_df, pdb_col="PDB", base_col="PDB_base")
        print(f"SAP results: {len(sap_df)} unique structures after deduplication", flush=True)
        if merged_df is not None:
            merged_df = pd.merge(
                merged_df, sap_df[[c for c in ("PDB_base", "SAP_total", "SAP_mean", "SAP_Error") if c in sap_df.columns]],
                on="PDB_base", how="outer"
            )
        else:
            merged_df = sap_df.copy()

    # Merge HighFold results
    if not highfold_df.empty:
        highfold_df["PDB_base"] = highfold_df["PDB"].apply(get_base_name)
        # Deduplicate highfold_df before merging
        highfold_df = deduplicate_by_base(highfold_df, pdb_col="PDB", base_col="PDB_base")
        print(f"HighFold results: {len(highfold_df)} unique structures after deduplication", flush=True)
        # Rename PDB column to avoid merge conflicts
        if "PDB" in highfold_df.columns:
            highfold_df = highfold_df.rename(columns={"PDB": "PDB_highfold"})
        if merged_df is not None:
            merged_df = pd.merge(
                merged_df, highfold_df,
                on="PDB_base", how="outer"
            )
        else:
            merged_df = highfold_df.copy()

    # Merge optional HighFold2 complex confidence results
    if not complex_df.empty:
        complex_df["PDB_base"] = complex_df["PDB"].apply(get_base_name)
        complex_df = deduplicate_by_base(complex_df, pdb_col="PDB", base_col="PDB_base")
        print(f"Complex HighFold results: {len(complex_df)} unique structures after deduplication", flush=True)
        if "PDB" in complex_df.columns:
            complex_df = complex_df.rename(columns={"PDB": "PDB_complex"})
        if merged_df is not None:
            merged_df = pd.merge(
                merged_df, complex_df,
                on="PDB_base", how="outer"
            )
        else:
            merged_df = complex_df.copy()

    if merged_df is None:
        print("Warning: No results to merge")
        merged_df = pd.DataFrame()

    # After merging, create a unified PDB column from PDB_base (the canonical name)
    # This is the structure file prefix, which should be the single source of truth
    if not merged_df.empty and "PDB_base" in merged_df.columns:
        merged_df["PDB"] = merged_df["PDB_base"]
        # Drop the intermediate PDB_x and PDB_y columns if they exist (from pandas merge)
        # These are artifacts from merge operations when both dataframes had "PDB" columns
        merged_df = merged_df.drop(columns=["PDB_x", "PDB_y"], errors="ignore")
        # Optionally drop PDB_energy and PDB_highfold if they exist (we renamed them to avoid conflicts)
        merged_df = merged_df.drop(columns=["PDB_energy", "PDB_highfold", "PDB_complex"], errors="ignore")

        # Reorder columns: put PDB at the beginning (left side)
        # Drop PDB_base since it's redundant (same as PDB)
        cols = list(merged_df.columns)
        # Remove PDB and PDB_base from current position
        cols = [c for c in cols if c not in ["PDB", "PDB_base"]]
        # Insert PDB at the beginning (first column)
        cols.insert(0, "PDB")
        merged_df = merged_df[cols]

    # Save aggregated results
    # In multi-node mode, each node saves to a temporary file, then procid=0 merges all
    if slurm_info["is_multi_node"]:
        # Save to node-specific temporary file
        node_results_csv = os.path.join(args.output_dir, f"all_metrics_node_{slurm_info['procid']}.csv")
        if not merged_df.empty:
            backup_existing_file(node_results_csv, reason="node result")
            merged_df.to_csv(node_results_csv, index=False)
            print(f"Node {slurm_info['procid']} results saved to {node_results_csv}", flush=True)
            print(f"Node {slurm_info['procid']} structures evaluated: {len(merged_df)}", flush=True)

        # Main node (procid=0) merges all node results
        if slurm_info["procid"] == 0:
            print(f"\n{'='*80}", flush=True)
            print("Merging results from all nodes...", flush=True)
            print(f"{'='*80}", flush=True)

            # Wait for all nodes to finish writing with polling and file integrity checks
            import time
            max_wait_time = 600  # Maximum wait time in seconds (10 minutes)
            wait_interval = 5    # Check every 5 seconds
            waited_time = 0

            all_node_results = []
            while waited_time < max_wait_time:
                all_found = True
                all_node_results = []

                for procid in range(slurm_info["ntasks"]):
                    node_csv = os.path.join(args.output_dir, f"all_metrics_node_{procid}.csv")
                    if os.path.exists(node_csv):
                        try:
                            # Check file size stability (not being written)
                            size1 = os.path.getsize(node_csv)
                            time.sleep(0.5)
                            size2 = os.path.getsize(node_csv)

                            if size1 == size2 and size1 > 0:
                                # File size is stable, try to read it
                                node_df = pd.read_csv(node_csv)
                                if not node_df.empty:
                                    all_node_results.append((procid, node_df))
                                    if waited_time == 0 or len(all_node_results) == slurm_info["ntasks"]:
                                        print(f"  ✓ Found results from node {procid}: {len(node_df)} structures", flush=True)
                                else:
                                    # Empty file, might still be writing
                                    all_found = False
                                    if waited_time == 0:
                                        print(f"  ⏳ Node {procid} CSV exists but is empty, waiting...", flush=True)
                            else:
                                # File size changed, still being written
                                all_found = False
                                if waited_time == 0:
                                    print(f"  ⏳ Node {procid} CSV is being written, waiting...", flush=True)
                        except (pd.errors.EmptyDataError, pd.errors.ParserError, IOError) as e:
                            # File might be incomplete or locked, wait more
                            all_found = False
                            if waited_time == 0:
                                print(f"  ⏳ Node {procid} CSV exists but may be incomplete ({str(e)[:50]}), waiting...", flush=True)
                    else:
                        all_found = False
                        if waited_time == 0:
                            print(f"  ⏳ Waiting for node {procid} results...", flush=True)

                if all_found and len(all_node_results) == slurm_info["ntasks"]:
                    # Sort by procid to ensure consistent order
                    all_node_results.sort(key=lambda x: x[0])
                    all_node_results = [df for _, df in all_node_results]
                    break

                time.sleep(wait_interval)
                waited_time += wait_interval

                if waited_time > 0 and waited_time % 30 == 0:
                    print(f"  ⏳ Still waiting... ({waited_time}s elapsed, {len(all_node_results)}/{slurm_info['ntasks']} nodes ready)", flush=True)

            # Collect results (use what we have even if not all nodes are ready)
            if not all_node_results or len(all_node_results) < slurm_info["ntasks"]:
                # Fallback: try to read whatever is available
                if waited_time >= max_wait_time:
                    print(f"  ⚠ Warning: Not all nodes completed within {max_wait_time}s, collecting available results...", flush=True)
                # Convert tuple list to DataFrame list if needed
                if all_node_results and isinstance(all_node_results[0], tuple):
                    all_node_results = [df for _, df in all_node_results]

                # Try to load any missing node results
                loaded_procids = set()
                if all_node_results:
                    # If we have some results, try to identify which nodes are missing
                    # (This is a best-effort approach)
                    pass

                for procid in range(slurm_info["ntasks"]):
                    if procid in loaded_procids:
                        continue
                    node_csv = os.path.join(args.output_dir, f"all_metrics_node_{procid}.csv")
                    if os.path.exists(node_csv):
                        try:
                            # Final check: file size stability
                            size1 = os.path.getsize(node_csv)
                            time.sleep(0.5)
                            size2 = os.path.getsize(node_csv)
                            if size1 == size2 and size1 > 0:
                                node_df = pd.read_csv(node_csv)
                                if not node_df.empty:
                                    all_node_results.append(node_df)
                                    loaded_procids.add(procid)
                                    print(f"  ✓ Loaded results from node {procid}: {len(node_df)} structures", flush=True)
                        except Exception as e:
                            print(f"  ⚠ Warning: Could not load results from node {procid}: {e}", flush=True)

            # Ensure all_node_results is a list of DataFrames (not tuples)
            if all_node_results and isinstance(all_node_results[0], tuple):
                all_node_results.sort(key=lambda x: x[0])
                all_node_results = [df for _, df in all_node_results]

            # Merge all node results
            if all_node_results:
                final_merged_df = pd.concat(all_node_results, ignore_index=True)
                # Deduplicate by PDB_base
                final_merged_df["PDB_base"] = final_merged_df["PDB"].apply(get_base_name)
                final_merged_df = deduplicate_by_base(final_merged_df, pdb_col="PDB", base_col="PDB_base")

                # Reorder columns
                if "PDB_base" in final_merged_df.columns:
                    cols = list(final_merged_df.columns)
                    cols = [c for c in cols if c not in ["PDB", "PDB_base"]]
                    cols.insert(0, "PDB")
                    final_merged_df = final_merged_df[cols]
                    final_merged_df = final_merged_df.drop(columns=["PDB_base"], errors="ignore")

                # Save final merged results
                results_csv = os.path.join(args.output_dir, "all_metrics.csv")
                final_merged_df = preserve_existing_metrics(final_merged_df, results_csv)
                backup_existing_file(results_csv, reason="all metrics")
                final_merged_df.to_csv(results_csv, index=False)
                print(f"\nFinal merged results saved to {results_csv}", flush=True)
                print(f"Total structures evaluated across all nodes: {len(final_merged_df)}", flush=True)

                # Print summary statistics
                print("\nSummary Statistics (all nodes):", flush=True)
                numeric_cols = final_merged_df.select_dtypes(include=[np.number]).columns
                chain_energy_col = "target_chain_Energy"
                chain_energy_per_res_col = "target_chain_Energy_per_Res"
                for col in ["Total_Energy", "Binding_Energy", chain_energy_col, chain_energy_per_res_col, "SAP_total", "SAP_mean", "PLDDT", "scRMSD", "sidechainRMSD", "dslf_fa13", "Interchain_Disulfide_Energy", "Packstat", "Disulfide_Bonds", "Amide_Bonds", "Lactone_Bonds", "Covalent_Bonds", "Hydrogen_Bonds_Inter_Chain", "Hydrogen_Bonds_Intra_Target_Chain", "Hydrogen_Bonds_Total", "Rg_Calpha", "Complex_iPTM", "Complex_pTM", "Complex_PLDDT", "Complex_IPAE_mean", "Complex_IPAE_min", "Complex_IPAE_median"]:
                    if col in final_merged_df.columns:
                        valid = final_merged_df[col].dropna()
                        if len(valid) > 0:
                            print(f"  {col}: mean={valid.mean():.2f}, min={valid.min():.2f}, max={valid.max():.2f}", flush=True)
            else:
                print("Warning: No node results found to merge", flush=True)
                results_csv = os.path.join(args.output_dir, "all_metrics.csv")
    else:
        # Single node: save directly
        results_csv = os.path.join(args.output_dir, "all_metrics.csv")
        if not merged_df.empty:
            merged_df = preserve_existing_metrics(merged_df, results_csv)
            backup_existing_file(results_csv, reason="all metrics")
            merged_df.to_csv(results_csv, index=False)
            print(f"All metrics saved to {results_csv}", flush=True)
            print(f"Total structures evaluated: {len(merged_df)}", flush=True)

            # Print summary statistics
            print("\nSummary Statistics:", flush=True)
            numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
            chain_energy_col = "target_chain_Energy"
            chain_energy_per_res_col = "target_chain_Energy_per_Res"
            for col in ["Total_Energy", "Binding_Energy", chain_energy_col, chain_energy_per_res_col, "SAP_total", "SAP_mean", "PLDDT", "scRMSD", "sidechainRMSD", "dslf_fa13", "Interchain_Disulfide_Energy", "Packstat", "Disulfide_Bonds", "Amide_Bonds", "Lactone_Bonds", "Covalent_Bonds", "Complex_iPTM", "Complex_pTM", "Complex_PLDDT", "Complex_IPAE_mean", "Complex_IPAE_min", "Complex_IPAE_median"]:
                if col in merged_df.columns:
                    valid = merged_df[col].dropna()
                    if len(valid) > 0:
                        print(f"  {col}: mean={valid.mean():.2f}, min={valid.min():.2f}, max={valid.max():.2f}", flush=True)
        else:
            print("Warning: No results to save", flush=True)

    # Step 5: Filter and copy passed structures
    # In multi-node mode, this should only run on main node (procid=0) after merging
    # because it needs the complete merged results
    should_filter = args.thresholds and (not slurm_info["is_multi_node"] or slurm_info["procid"] == 0)

    if should_filter:
        print("\n" + "=" * 80, flush=True)
        if slurm_info["is_multi_node"]:
            print("Step 5: Filtering by thresholds and copying passed structures (main node only)...", flush=True)
        else:
            print("Step 5: Filtering by thresholds and copying passed structures...", flush=True)
        print("=" * 80, flush=True)

        # In multi-node mode, load the merged results
        if slurm_info["is_multi_node"]:
            results_csv = os.path.join(args.output_dir, "all_metrics.csv")
            if os.path.exists(results_csv):
                merged_df = pd.read_csv(results_csv)
                print(f"Loaded merged results from {results_csv} for filtering", flush=True)
            else:
                print("Warning: Merged results not found, skipping filtering", flush=True)
                should_filter = False

        if should_filter:
            try:
                thresholds = json.loads(args.thresholds)
            except json.JSONDecodeError:
                print("Error: Invalid JSON in --thresholds")
                sys.exit(1)

        # Warn if dslf_fa13 is in thresholds but not extracted
        if "dslf_fa13" in thresholds and not args.extract_dslf_fa13:
            print("Warning: dslf_fa13 is in thresholds but --extract_dslf_fa13 is not enabled.", flush=True)
            print("  Structures without dslf_fa13 values will be excluded from filtering.", flush=True)
        if "Interchain_Disulfide_Energy" in thresholds and not args.extract_interchain_dslf_energy:
            print("Warning: Interchain_Disulfide_Energy is in thresholds but --extract_interchain_dslf_energy is not enabled.", flush=True)
            print("  Structures without Interchain_Disulfide_Energy values will be excluded from filtering.", flush=True)
        # Warn if Packstat is in thresholds but not extracted
        if "Packstat" in thresholds and not args.extract_packstat:
            print("Warning: Packstat is in thresholds but --extract_packstat is not enabled.", flush=True)
            print("  Structures without Packstat values will be excluded from filtering.", flush=True)
        if any(key.startswith("Complex_") for key in thresholds) and not args.run_complex_highfold:
            print("Warning: Complex_* thresholds were provided but --run-complex-highfold is not enabled.", flush=True)
            print("  Existing Complex_* values will be used if present; missing values will be excluded.", flush=True)

        # Warn if chain energy is in thresholds
        chain_energy_col = "target_chain_Energy"
        chain_energy_per_res_col = "target_chain_Energy_per_Res"
        if chain_energy_col in thresholds and chain_energy_col not in merged_df.columns:
            print(f"Warning: {chain_energy_col} is in thresholds but not found in results.", flush=True)
            print("  This metric is calculated automatically when --chain is specified.", flush=True)
        if chain_energy_per_res_col in thresholds and chain_energy_per_res_col not in merged_df.columns:
            print(f"Warning: {chain_energy_per_res_col} is in thresholds but not found in results.", flush=True)
            print("  This metric is calculated automatically when --chain is specified.", flush=True)

        # Create filter conditions
        filter_conditions = []
        for key, value in thresholds.items():
            if key not in merged_df.columns:
                filter_conditions.append(pd.Series(False, index=merged_df.index))
            if key in merged_df.columns:
                # Handle NaN values: exclude them from filtering (they don't pass)
                col_data = merged_df[key]
                if key in ["scRMSD", "sidechainRMSD", "SAP_total", "SAP_mean", "dslf_fa13", "Interchain_Disulfide_Energy", "Complex_IPAE_mean", "Complex_IPAE_min", "Complex_IPAE_median"]:
                    # Lower is better - exclude NaN values
                    condition = (col_data.notna()) & (col_data <= value)
                    filter_conditions.append(condition)
                elif key in ["Binding_Energy"]:
                    # Binding energy: lower is better (usually negative, so <= threshold means more negative)
                    # If threshold is -10, we want Binding_Energy <= -10 (i.e., more negative/better)
                    condition = (col_data.notna()) & (col_data <= value)
                    filter_conditions.append(condition)
                elif key == chain_energy_col:
                    # Chain energy: lower is better (more stable)
                    # If threshold is 100, we want target_chain_Energy <= 100 (i.e., lower/better)
                    condition = (col_data.notna()) & (col_data <= value)
                    filter_conditions.append(condition)
                elif key == chain_energy_per_res_col:
                    # Chain energy per residue: lower is better (more stable per residue, more comparable across different lengths)
                    # If threshold is 2.0, we want target_chain_Energy_per_Res <= 2.0 (i.e., lower/better)
                    condition = (col_data.notna()) & (col_data <= value)
                    filter_conditions.append(condition)
                elif key in ["Disulfide_Bonds", "Amide_Bonds", "Lactone_Bonds", "Covalent_Bonds"]:
                    # Covalent bond metrics: higher is better (more bonds = better)
                    # If threshold is 2, we want Disulfide_Bonds >= 2 (i.e., at least 2 bonds)
                    condition = (col_data.notna()) & (col_data >= value)
                    filter_conditions.append(condition)
                elif key in ["Hydrogen_Bonds_Inter_Chain", "Hydrogen_Bonds_Intra_Target_Chain", "Hydrogen_Bonds_Total"]:
                    # Hydrogen bond metrics: higher is better (more bonds = better structure stability)
                    # If threshold is 10, we want Hydrogen_Bonds_Total >= 10 (i.e., at least 10 bonds)
                    condition = (col_data.notna()) & (col_data >= value)
                    filter_conditions.append(condition)
                elif key == "Rg_Calpha":
                    # Radius of gyration: lower is better (more compact structure)
                    # If threshold is 20, we want Rg_Calpha <= 20 (i.e., more compact)
                    condition = (col_data.notna()) & (col_data <= value)
                    filter_conditions.append(condition)
                else:
                    # Higher is better (PLDDT, etc.) - exclude NaN values
                    condition = (col_data.notna()) & (col_data >= value)
                    filter_conditions.append(condition)

        if filter_conditions:
            passed_mask = pd.concat(filter_conditions, axis=1).all(axis=1)
            error_free = merged_df.apply(lambda row: not record_errors(row), axis=1)
            passed_df = merged_df[passed_mask & error_free]

            print(f"Found {len(passed_df)} structures passing all thresholds", flush=True)
            print(f"Thresholds: {thresholds}", flush=True)

            if args.passed_dir or args.passed_relax_dir:
                os.makedirs(args.passed_dir, exist_ok=True) if args.passed_dir else None
                os.makedirs(args.passed_relax_dir, exist_ok=True) if args.passed_relax_dir else None

                for _, row in passed_df.iterrows():
                    pdb_base = row.get("PDB_base", row.get("PDB", ""))
                    if not pdb_base:
                        continue

                    # Find original PDB - use exact matching (base name without extension)
                    original_pdb = None
                    for pdb_file in pdb_files:
                        file_basename = os.path.splitext(os.path.basename(pdb_file))[0]
                        if file_basename == pdb_base:
                            original_pdb = pdb_file
                            break

                    # Find relaxed PDB - use exact matching (base name without extension)
                    relaxed_pdb = None
                    for rpdb in relaxed_pdb_files:
                        file_basename = os.path.splitext(os.path.basename(rpdb))[0]
                        # Remove "_relaxed" suffix if present for comparison
                        file_basename_clean = file_basename.replace("_relaxed", "")
                        if file_basename_clean == pdb_base:
                            relaxed_pdb = rpdb
                            break

                    # Copy files
                    if args.passed_dir:
                        if original_pdb:
                            dest = os.path.join(args.passed_dir, os.path.basename(original_pdb))
                            shutil.copy2(original_pdb, dest)
                            print(f"  Copied original: {os.path.basename(original_pdb)}", flush=True)
                        else:
                            print(f"  Warning: Original PDB not found for {pdb_base}", flush=True)

                    if args.passed_relax_dir:
                        if relaxed_pdb:
                            dest = os.path.join(args.passed_relax_dir, os.path.basename(relaxed_pdb))
                            shutil.copy2(relaxed_pdb, dest)
                            print(f"  Copied relaxed: {os.path.basename(relaxed_pdb)}", flush=True)
                        else:
                            print(f"  Warning: Relaxed PDB not found for {pdb_base}", flush=True)

            # Save passed results
            passed_csv = os.path.join(args.output_dir, "passed_structures.csv")
            backup_existing_file(passed_csv, reason="passed structures")
            passed_df.to_csv(passed_csv, index=False)
            print(f"Passed structures saved to {passed_csv}", flush=True)
        else:
            print("Warning: No valid threshold columns found in results", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("Pipeline complete!", flush=True)
    print("=" * 80, flush=True)
    print(f"Results directory: {args.output_dir}", flush=True)
    print(f"All metrics CSV: {results_csv}", flush=True)


if __name__ == "__main__":
    main()
