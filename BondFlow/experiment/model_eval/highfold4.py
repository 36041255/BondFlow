"""HighFold4 monomer and complex refolding with explicit topology and CA metrics.

The assembled predictor must carry setup_highfold4.py's provenance marker. An
unmodified AlphaFold3 installation is never substituted for HighFold4.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import string
import uuid

import numpy as np


class UnsupportedTopology(ValueError):
    """The record cannot be represented by verified predictor bond mappings."""


_DEFAULT_BUCKETS = (256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072,
                    3584, 4096, 4608, 5120)


def _bucket_argument(config: dict) -> str:
    """Use AF3's padded buckets so long targets avoid exact-size recompiles."""
    if config.get('buckets') is not None:
        configured = config['buckets']
        values = configured.split(',') if isinstance(configured, str) else configured
    elif config.get('bucket_size') is not None:
        minimum = config['bucket_size']
        if isinstance(minimum, bool):
            raise ValueError('bucket_size must be a positive integer')
        minimum = int(minimum)
        if minimum < 1:
            raise ValueError('bucket_size must be a positive integer')
        values = [bucket for bucket in _DEFAULT_BUCKETS if bucket >= minimum] or [minimum]
    else:
        values = _DEFAULT_BUCKETS
    try:
        buckets = [int(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError('buckets must be an increasing list of positive integers') from exc
    if not buckets or any(bucket <= 0 for bucket in buckets):
        raise ValueError('buckets must be an increasing list of positive integers')
    if not all(left < right for left, right in zip(buckets, buckets[1:])):
        raise ValueError('buckets must be strictly increasing')
    return '--buckets=' + ','.join(str(bucket) for bucket in buckets)


def _bonded_atom_pairs(record: dict, chain_id: str) -> list:
    if record.get('topology_status') != 'known':
        raise UnsupportedTopology('peptide topology is unknown')
    sequence = record.get('sequence', '')
    if not sequence or not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+', sequence):
        raise UnsupportedTopology('sequence must contain canonical amino acids')
    bonds = record.get('bonds')
    if not isinstance(bonds, list):
        raise UnsupportedTopology('explicit bonds list is required; [] means linear')
    pairs = []
    for bond in bonds:
        try:
            r1, r2 = bond['res1'], bond['res2']
            a1, a2 = bond['atom1'].upper(), bond['atom2'].upper()
        except (KeyError, AttributeError, TypeError) as exc:
            raise UnsupportedTopology('invalid covalent bond record') from exc
        if any(isinstance(r, bool) or not isinstance(r, int) or not 1 <= r <= len(sequence)
               for r in (r1, r2)):
            raise UnsupportedTopology('bond residue position out of range')
        if r1 == r2:
            raise UnsupportedTopology('unsupported intra-residue bond')
        endpoints = {(r1, a1), (r2, a2)}
        if endpoints == {(1, 'N'), (len(sequence), 'C')}:
            pass
        elif a1 == a2 == 'SG':
            if sequence[r1 - 1] != 'C' or sequence[r2 - 1] != 'C':
                raise UnsupportedTopology('disulfide requires Cys SG atoms')
        else:
            raise UnsupportedTopology(f'unsupported bond atom mapping: {bond}')
        pair = [[chain_id, r1, a1], [chain_id, r2, a2]]
        if pair in pairs or pair[::-1] in pairs:
            raise UnsupportedTopology('duplicate covalent bond')
        pairs.append(pair)
    return pairs


def _protein_input(chain_id: str, sequence: str) -> dict:
    return {'protein': dict(id=chain_id, sequence=sequence, unpairedMsa='',
                            pairedMsa='', templates=[])}


def make_input(record: dict) -> dict:
    """Build AF3 JSON using peptide sequence/topology only (one chain, no MSA)."""
    pairs = _bonded_atom_pairs(record, 'A')
    sequence = record['sequence']
    name = re.sub('[^a-zA-Z0-9_-]', '_', str(record.get('design_id', 'peptide')))
    return dict(name=name or 'peptide', modelSeeds=[0], dialect='alphafold3', version=3,
                sequences=[_protein_input('A', sequence)],
                bondedAtomPairs=pairs)


def _read_complex_ca(path: Path, peptide_chain: str, peptide_sequence: str):
    from Bio import PDB
    from Bio.SeqUtils import seq1

    parser = PDB.MMCIFParser(QUIET=True) if path.suffix.lower() in ('.cif', '.mmcif') else PDB.PDBParser(QUIET=True, PERMISSIVE=False)
    structure = parser.get_structure('complex', str(path))
    models = list(structure.get_models())
    if not models or peptide_chain not in models[0]:
        raise ValueError(f'expected one structure model containing peptide chain {peptide_chain}')
    receptors, ligand = [], None
    for chain in models[0]:
        residues = [r for r in chain.get_residues() if PDB.is_aa(r, standard=False)]
        if not residues:
            continue
        sequence = ''.join(seq1(r.resname, undef_code='X') for r in residues)
        if not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+', sequence):
            raise ValueError(f'chain {chain.id} contains unsupported protein residues')
        coords = []
        for residue in residues:
            if 'CA' not in residue or residue['CA'].is_disordered():
                raise ValueError(f'incomplete or ambiguous CA coordinates in chain {chain.id}')
            coords.append(residue['CA'].coord)
        coords = np.asarray(coords, dtype=float)
        if not np.isfinite(coords).all():
            raise ValueError(f'non-finite CA coordinates in chain {chain.id}')
        if chain.id == peptide_chain:
            if sequence != peptide_sequence:
                raise ValueError(f'peptide sequence mismatch: expected {peptide_sequence}, got {sequence}')
            ligand = (coords, np.asarray([r['CA'].bfactor for r in residues], dtype=float))
        else:
            receptors.append(dict(source_chain=chain.id, sequence=sequence, coordinates=coords))
    if ligand is None:
        raise ValueError('peptide chain is not a protein chain')
    if not receptors:
        raise ValueError('complex prediction requires at least one receptor protein chain')
    return receptors, ligand


def _reference_disulfide_bonds(path: Path, sequence: str) -> list[tuple[int, int]]:
    """Return sequence-indexed receptor disulfides from an exact reference chain."""
    if not path.is_file():
        raise FileNotFoundError(f'reference structure is unavailable for receptor topology: {path}')
    from Bio import PDB
    from Bio.SeqUtils import seq1

    parser = PDB.MMCIFParser(QUIET=True) if path.suffix.lower() in ('.cif', '.mmcif') else PDB.PDBParser(QUIET=True, PERMISSIVE=False)
    structure = parser.get_structure('reference', str(path))
    models = list(structure.get_models())
    if not models:
        raise ValueError(f'reference structure has no models: {path}')
    matches = []
    for chain in models[0]:
        residues = [residue for residue in chain if PDB.is_aa(residue, standard=False)]
        observed = ''.join(seq1(residue.resname, undef_code='X') for residue in residues)
        if observed != sequence:
            continue
        cysteines = [(index, residue) for index, residue in enumerate(residues, 1)
                     if residue.resname == 'CYS' and 'SG' in residue]
        bonds = []
        used = set()
        for i, (position_a, residue_a) in enumerate(cysteines):
            for position_b, residue_b in cysteines[i + 1:]:
                if residue_a['SG'] - residue_b['SG'] <= 2.5:
                    if position_a in used or position_b in used:
                        raise ValueError(f'ambiguous disulfide geometry in reference chain {chain.id}')
                    used.update((position_a, position_b))
                    bonds.append((position_a, position_b))
        matches.append(tuple(sorted(bonds)))
    if not matches:
        raise ValueError(f'reference has no exact sequence match for receptor chain: {sequence}')
    topologies = set(matches)
    if len(topologies) != 1:
        raise ValueError(f'ambiguous reference disulfide topology for receptor sequence {sequence}')
    return list(next(iter(topologies)))


def _build_complex_input(record: dict, receptor_chains: list[dict]) -> tuple[dict, list[str], str]:
    sequence = record.get('sequence', '')
    peptide_pairs = _bonded_atom_pairs(record, string.ascii_uppercase[0])
    if not receptor_chains:
        raise UnsupportedTopology('complex prediction requires at least one receptor chain')
    chain_ids = string.ascii_uppercase + string.ascii_lowercase + string.digits
    if len(receptor_chains) + 1 > len(chain_ids):
        raise UnsupportedTopology('too many chains for AF3 complex input')
    assigned_receptor_ids = list(chain_ids[:len(receptor_chains)])
    peptide_id = chain_ids[len(receptor_chains)]
    sequences = []
    pairs = []
    reference_path = Path(record['benchmark_path']) if record.get('benchmark_path') else None
    for assigned_id, receptor in zip(assigned_receptor_ids, receptor_chains, strict=True):
        receptor_sequence = receptor.get('sequence', '')
        if not receptor_sequence or not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+', receptor_sequence):
            raise UnsupportedTopology(f'invalid receptor sequence for chain {receptor.get("source_chain", "?")}')
        if reference_path is None and receptor_sequence.count('C') > 1:
            raise UnsupportedTopology('reference structure is required to determine receptor disulfide topology')
        sequences.append(_protein_input(assigned_id, receptor_sequence))
        disulfides = _reference_disulfide_bonds(reference_path, receptor_sequence) if reference_path else []
        occupied = set()
        for position_a, position_b in disulfides:
            if (isinstance(position_a, bool) or isinstance(position_b, bool)
                    or not isinstance(position_a, int) or not isinstance(position_b, int)
                    or not 1 <= position_a <= len(receptor_sequence)
                    or not 1 <= position_b <= len(receptor_sequence)
                    or position_a == position_b
                    or receptor_sequence[position_a - 1] != 'C'
                    or receptor_sequence[position_b - 1] != 'C'
                    or position_a in occupied or position_b in occupied):
                raise UnsupportedTopology(f'invalid receptor disulfide mapping for chain {assigned_id}')
            occupied.update((position_a, position_b))
            pairs.append([[assigned_id, position_a, 'SG'], [assigned_id, position_b, 'SG']])
    sequences.append(_protein_input(peptide_id, sequence))
    pairs.extend([[[peptide_id, endpoint[1], endpoint[2]] for endpoint in pair]
                  for pair in peptide_pairs])
    name = re.sub('[^a-zA-Z0-9_-]', '_', str(record.get('design_id', 'complex')))
    predictor_input = dict(name=name or 'complex', modelSeeds=[0], dialect='alphafold3', version=3,
                           sequences=sequences, bondedAtomPairs=pairs)
    return predictor_input, assigned_receptor_ids, peptide_id


def make_complex_input(record: dict, receptor_chains: list[dict] | None = None) -> dict:
    """Build a sequence/topology-only AF3 multimer input from a generated complex."""
    try:
        if receptor_chains is None:
            receptor_chains, _ = _read_complex_ca(Path(record['structure_path']), record['peptide_chain'],
                                                  record.get('sequence', ''))
        predictor_input, _, _ = _build_complex_input(record, receptor_chains)
        return predictor_input
    except UnsupportedTopology:
        raise
    except (OSError, KeyError, ValueError) as exc:
        raise UnsupportedTopology(str(exc)) from exc


def ca_rmsd(generated, predicted) -> float:
    """Least-squares RMSD in Angstroms, allowing rotation and translation only."""
    x, y = np.asarray(generated, dtype=float), np.asarray(predicted, dtype=float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) == 0:
        raise ValueError('CA coordinate arrays must have matching nonempty (N,3) shapes')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('CA coordinates must be finite')
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = -1 if np.linalg.det(u @ vt) < 0 else 1
    return float(np.sqrt(np.mean(np.sum((x @ (u @ correction @ vt) - y) ** 2, axis=1))))


def complex_pose_rmsd(generated_receptor, predicted_receptor, generated_peptide, predicted_peptide) -> float:
    """Align a predicted complex on receptor CAs, then score peptide pose without refitting it."""
    target, mobile = np.asarray(generated_receptor, dtype=float), np.asarray(predicted_receptor, dtype=float)
    ligand, predicted_ligand = np.asarray(generated_peptide, dtype=float), np.asarray(predicted_peptide, dtype=float)
    if (target.shape != mobile.shape or target.ndim != 2 or target.shape[1] != 3 or len(target) < 3
            or ligand.shape != predicted_ligand.shape or ligand.ndim != 2 or ligand.shape[1] != 3
            or not len(ligand)):
        raise ValueError('receptor and peptide CA coordinates must have matching nonempty (N,3) shapes')
    if not all(np.isfinite(coords).all() for coords in (target, mobile, ligand, predicted_ligand)):
        raise ValueError('complex CA coordinates must be finite')
    target_center, mobile_center = target.mean(axis=0), mobile.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - mobile_center).T @ (target - target_center))
    correction = np.eye(3)
    correction[-1, -1] = -1 if np.linalg.det(u @ vt) < 0 else 1
    rotation = u @ correction @ vt
    aligned_ligand = (predicted_ligand - mobile_center) @ rotation + target_center
    return float(np.sqrt(np.mean(np.sum((aligned_ligand - ligand) ** 2, axis=1))))


def _read_ca(path: Path, chain_id: str, sequence: str):
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.SeqUtils import seq1

    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in ('.cif', '.mmcif') else PDBParser(QUIET=True, PERMISSIVE=False)
    structure = parser.get_structure('peptide', str(path))
    models = list(structure.get_models())
    # Some legacy generators write the same complex as multiple MODEL records.
    # The first model is the exported design; requiring exactly one model made
    # valid AFCycDesign outputs impossible to refold.
    if not models or chain_id not in models[0]:
        raise ValueError(f'expected one structure model containing peptide chain {chain_id}')
    chain = models[0][chain_id]
    residues = [r for r in chain.get_residues() if r.id[0] == ' ']
    observed = ''.join(seq1(r.resname, undef_code='X') for r in residues)
    if observed != sequence:
        raise ValueError(f'peptide sequence mismatch: expected {sequence}, got {observed}')
    coords, confidence = [], []
    for residue in residues:
        if 'CA' not in residue or residue['CA'].is_disordered():
            raise ValueError('incomplete or ambiguous peptide CA coordinates')
        coords.append(residue['CA'].coord)
        confidence.append(residue['CA'].bfactor)
    coords, confidence = np.asarray(coords), np.asarray(confidence, dtype=float)
    if not np.isfinite(coords).all() or not np.isfinite(confidence).all():
        raise ValueError('non-finite peptide coordinates/confidence')
    return coords, confidence


def _top_prediction(prediction_dir: Path) -> Path:
    """Select the predictor's maximum ranking_score, independent of the design."""
    rankings = list(prediction_dir.rglob('*ranking_scores.csv'))
    if len(rankings) != 1:
        raise ValueError('expected exactly one predictor ranking_scores.csv')
    with rankings[0].open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not math.isfinite(float(r['ranking_score'])) for r in rows):
        raise ValueError('missing or invalid predictor ranking scores')
    winner = max(rows, key=lambda row: float(row['ranking_score']))
    seed, sample = int(winner['seed']), int(winner['sample'])
    directory = rankings[0].parent / f'seed-{seed}_sample-{sample}'
    candidates = list(directory.glob('*.cif')) + list(directory.glob('*.pdb'))
    if len(candidates) != 1:
        raise ValueError(f'missing or ambiguous top-ranked structure: {directory}')
    return candidates[0]


def refold_design(record: dict, config: dict, output_dir: Path, gpu='0') -> dict:
    """Launch isolated HighFold4 and score only the top-ranked complete monomer."""
    result = dict(scRMSD=None, PLDDT=None, refold_status='error', refold_error='', refolded_path=None)
    try:
        predictor_input = make_input(record)
    except ValueError as exc:
        return dict(result, refold_status='unsupported', refold_error=str(exc))
    try:
        generated, _ = _read_ca(Path(record['structure_path']), record['peptide_chain'], record['sequence'])
    except Exception as exc:
        return dict(result, refold_status='parse_error', refold_error=str(exc))
    try:
        root, model_dir = Path(config['root']).resolve(), Path(config['model_dir']).resolve()
        marker = root / 'highfold4_provenance.json'
        if not marker.is_file() or not (root / 'run_alphafold.py').is_file():
            raise ValueError('HighFold4 source/provenance missing; run setup_highfold4.py')
        provenance = json.loads(marker.read_text())
        if provenance.get('compatibility_patch') not in {'bondflow-polymer-v1', 'bondflow-polymer-v2'}:
            raise ValueError('HighFold4 polymer-bond compatibility patch is unverified')
        required = {'linear'}
        for pair in predictor_input['bondedAtomPairs']:
            required.add('disulfide' if pair[0][2] == 'SG' else 'head_to_tail')
        if not required.issubset(provenance.get('supported_topologies', [])):
            raise ValueError(f'HighFold4 deployment has not verified topologies: {sorted(required)}')
        if not (model_dir / 'af3.bin').is_file():
            raise ValueError(f'AlphaFold3 parameters missing: {model_dir / "af3.bin"}')
        python = config.get('python')
        prefix = [str(python)] if python else ['conda', 'run', '--no-capture-output', '-n', config.get('env', 'HighFold4'), 'python']
    except Exception as exc:
        return dict(result, refold_status='unavailable', refold_error=str(exc))
    predictor_input['modelSeeds'] = [int(config.get('seed', 0))]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path, prediction_dir = output_dir / 'input.json', output_dir / 'prediction'
    # Do not parse stale model output if the next launch fails or produces nothing.
    if prediction_dir.exists():
        prediction_dir.rename(output_dir / f'prediction.previous-{uuid.uuid4().hex}')
    input_path.write_text(json.dumps(predictor_input, indent=2) + '\n')
    cmd = prefix + [str(root / 'run_alphafold.py'), f'--json_path={input_path}',
                    f'--output_dir={prediction_dir}', f'--model_dir={model_dir}',
                    '--run_data_pipeline=false', '--run_inference=true', '--use_bonds=true',
                    '--use_offsets=false', f'--num_recycles={int(config.get("num_recycles", 10))}',
                    f'--num_diffusion_samples={int(config.get("num_diffusion_samples", 5))}',
                    _bucket_argument(config),
                    '--flash_attention_implementation=xla']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONNOUSERSITE='1')
    env['XLA_FLAGS'] = env.get('XLA_FLAGS', '') + ' --xla_gpu_enable_triton_gemm=false'
    env['PYTHONPATH'] = str(root / 'src') + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    try:
        with (output_dir / 'predictor.log').open('w') as log:
            subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=config.get('timeout_seconds', 3600))
    except Exception as exc:
        return dict(result, refold_status='inference_error', refold_error=str(exc))
    try:
        prediction = _top_prediction(prediction_dir)
        predicted, confidence = _read_ca(prediction, 'A', record['sequence'])
        if ((confidence < 0) | (confidence > 100)).any():
            raise ValueError('predicted CA confidence is outside the 0-100 PLDDT scale')
        return dict(result, scRMSD=ca_rmsd(generated, predicted), PLDDT=float(confidence.mean()),
                    refold_status='ok', refolded_path=str(prediction))
    except Exception as exc:
        return dict(result, refold_status='parse_error', refold_error=str(exc))


def complex_refold_design(record: dict, config: dict, output_dir: Path, gpu='0') -> dict:
    """Predict peptide plus receptor from sequences, then score the bound peptide pose."""
    result = dict(complex_scRMSD=None, complex_PLDDT=None, complex_refold_status='error',
                  complex_refold_error='', complex_refolded_path=None)
    try:
        receptors, (generated_peptide, _) = _read_complex_ca(
            Path(record['structure_path']), record['peptide_chain'], record['sequence'])
        predictor_input, receptor_ids, peptide_id = _build_complex_input(record, receptors)
    except UnsupportedTopology as exc:
        return dict(result, complex_refold_status='unsupported', complex_refold_error=str(exc))
    except Exception as exc:
        return dict(result, complex_refold_status='parse_error', complex_refold_error=str(exc))
    try:
        root, model_dir = Path(config['root']).resolve(), Path(config['model_dir']).resolve()
        marker = root / 'highfold4_provenance.json'
        if not marker.is_file() or not (root / 'run_alphafold.py').is_file():
            raise ValueError('HighFold4 source/provenance missing; run setup_highfold4.py')
        provenance = json.loads(marker.read_text())
        if provenance.get('compatibility_patch') != 'bondflow-polymer-v2' or provenance.get('complex_supported') is not True:
            raise ValueError('HighFold4 multimer polymer-bond support has not passed its real inference smoke test')
        required = {'linear'}
        for pair in predictor_input['bondedAtomPairs']:
            required.add('disulfide' if pair[0][2] == 'SG' else 'head_to_tail')
        if not required.issubset(provenance.get('supported_topologies', [])):
            raise ValueError(f'HighFold4 deployment has not verified topologies: {sorted(required)}')
        if not (model_dir / 'af3.bin').is_file():
            raise ValueError(f'AlphaFold3 parameters missing: {model_dir / "af3.bin"}')
        python = config.get('python')
        prefix = [str(python)] if python else ['conda', 'run', '--no-capture-output', '-n', config.get('env', 'HighFold4'), 'python']
    except Exception as exc:
        return dict(result, complex_refold_status='unavailable', complex_refold_error=str(exc))
    predictor_input['modelSeeds'] = [int(config.get('seed', 0))]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path, prediction_dir = output_dir / 'input.json', output_dir / 'prediction'
    if prediction_dir.exists():
        prediction_dir.rename(output_dir / f'prediction.previous-{uuid.uuid4().hex}')
    input_path.write_text(json.dumps(predictor_input, indent=2) + '\n')
    cmd = prefix + [str(root / 'run_alphafold.py'), f'--json_path={input_path}',
                    f'--output_dir={prediction_dir}', f'--model_dir={model_dir}',
                    '--run_data_pipeline=false', '--run_inference=true', '--use_bonds=true',
                    '--use_offsets=false', f'--num_recycles={int(config.get("num_recycles", 10))}',
                    f'--num_diffusion_samples={int(config.get("num_diffusion_samples", 5))}',
                    _bucket_argument(config),
                    '--flash_attention_implementation=xla']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONNOUSERSITE='1')
    env['XLA_FLAGS'] = env.get('XLA_FLAGS', '') + ' --xla_gpu_enable_triton_gemm=false'
    env['PYTHONPATH'] = str(root / 'src') + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    try:
        with (output_dir / 'predictor.log').open('w') as log:
            subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=config.get('timeout_seconds', 3600))
    except Exception as exc:
        return dict(result, complex_refold_status='inference_error', complex_refold_error=str(exc))
    try:
        prediction = _top_prediction(prediction_dir)
        generated_receptor, predicted_receptor = [], []
        for chain_id, receptor in zip(receptor_ids, receptors, strict=True):
            generated_receptor.append(receptor['coordinates'])
            predicted, _ = _read_ca(prediction, chain_id, receptor['sequence'])
            predicted_receptor.append(predicted)
        generated_receptor = np.concatenate(generated_receptor)
        predicted_receptor = np.concatenate(predicted_receptor)
        predicted_peptide, confidence = _read_ca(prediction, peptide_id, record['sequence'])
        if ((confidence < 0) | (confidence > 100)).any():
            raise ValueError('predicted peptide CA confidence is outside the 0-100 PLDDT scale')
        score = complex_pose_rmsd(generated_receptor, predicted_receptor,
                                  generated_peptide, predicted_peptide)
        return dict(result, complex_scRMSD=score, complex_PLDDT=float(confidence.mean()),
                    complex_refold_status='ok', complex_refolded_path=str(prediction))
    except Exception as exc:
        return dict(result, complex_refold_status='parse_error', complex_refold_error=str(exc))
