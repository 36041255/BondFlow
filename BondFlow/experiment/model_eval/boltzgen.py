"""BoltzGen peptide-anything adapter for the unified benchmark."""
from __future__ import annotations

from pathlib import Path
from copy import deepcopy
import csv
import json
import math
import os
import re
import shutil
import subprocess
import uuid

from Bio import PDB
from Bio.Data.PDBData import protein_letters_3to1_extended
from Bio.PDB import NeighborSearch
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
import yaml

from .benchmark_structures import STRUCT_EXTS, load_structure, read_peptide, validate_bonds
from .benchmark_structures import read_jsonl
from .benchmark_topologies import resolve_topology_plan, sample_topology_spec, topology_seed
from .benchmark_gpu_pool import run_gpu_pool


def prepare_target_file(reference_path, destination):
    """Remove stale PDB entity annotations from cleaned datasets, preserving atoms/bonds."""
    source = Path(reference_path)
    if source.suffix.lower() != '.pdb':
        return source.resolve()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # SEQRES/COMPND may mention chains removed when the benchmark was cleaned.
    # Gemmi otherwise creates an empty polymer entity which BoltzGen cannot parse.
    obsolete = {'COMPND', 'SOURCE', 'SEQRES', 'DBREF', 'DBREF1', 'DBREF2', 'SEQADV'}
    destination.write_text(''.join(line for line in source.read_text().splitlines(keepends=True)
                                   if line[:6].strip() not in obsolete))
    return destination.resolve()


def _design_sequence(length, cysteine_positions=(), fixed_residues=None):
    fixed = {position: 'C' for position in cysteine_positions}
    fixed.update(fixed_residues or {})
    pieces = []
    cursor = 1
    for position, amino_acid in sorted(fixed.items()):
        if type(position) is not int or not 1 <= position <= length:
            raise ValueError(f'Fixed residue position {position} is outside peptide length {length}')
        if amino_acid not in 'ACDEFGHIKLMNPQRSTVWY' or len(amino_acid) != 1:
            raise ValueError('Fixed residues require one canonical amino acid per position')
        count = position - cursor
        if count:
            pieces.append(str(count))
        pieces.append(amino_acid)
        cursor = position + 1
    if cursor <= length:
        pieces.append(str(length - cursor + 1))
    return ''.join(pieces) or str(length)


def _cif_column(data, key):
    value = data[key]
    return value if isinstance(value, list) else [value]


def _target_chain_ids(reference_path, structure):
    """Map author identifiers used by Bio.PDB to BoltzGen's mmCIF label IDs."""
    if Path(reference_path).suffix.lower() == '.pdb':
        return {chain.id: {'id': chain.id,
                           'residues': {residue.id: index for index, residue in enumerate(
                               [r for r in chain if PDB.is_aa(r, standard=False)], 1)}}
                for chain in structure[0]}

    data = MMCIF2Dict(str(reference_path))
    columns = ('_atom_site.auth_asym_id', '_atom_site.auth_seq_id', '_atom_site.label_asym_id',
               '_atom_site.label_seq_id')
    if any(key not in data for key in columns):
        raise ValueError('BoltzGen mmCIF targets require auth and label chain/residue identifiers')
    auth_chains, auth_seqs, label_chains, label_seqs = (_cif_column(data, key) for key in columns)
    insertions = (_cif_column(data, '_atom_site.pdbx_PDB_ins_code')
                  if '_atom_site.pdbx_PDB_ins_code' in data else ['?'] * len(auth_chains))
    atom_labels = {}
    for auth_chain, auth_seq, label_chain, label_seq, insertion in zip(
            auth_chains, auth_seqs, label_chains, label_seqs, insertions):
        if label_seq in {'.', '?'}:
            continue
        ins_code = '' if insertion in {'.', '?'} else insertion.strip()
        atom_labels[(auth_chain, str(auth_seq), ins_code)] = (label_chain, int(label_seq))

    chain_map = {}
    for chain in structure[0]:
        residues = [r for r in chain if PDB.is_aa(r, standard=False)]
        mapped = {}
        for residue in residues:
            insertion = residue.id[2].strip()
            keys = ((chain.id, str(residue.id[1]), insertion),
                    (chain.id, str(residue.id[1]), ''))
            label = next((atom_labels[key] for key in keys if key in atom_labels), None)
            if label is None:
                raise ValueError(f'No mmCIF label_seq_id for target residue {chain.id}:{residue.id}')
            mapped[residue.id] = label
        label_ids = {value[0] for value in mapped.values()}
        if len(label_ids) > 1:
            raise ValueError(f'Author chain {chain.id} maps to multiple mmCIF label_asym_id values')
        if mapped:
            chain_map[chain.id] = {'id': next(iter(label_ids)),
                                   'residues': {residue_id: value[1] for residue_id, value in mapped.items()}}
    return chain_map


def _contact_positions(structure, peptide_chain, receptor_chains, distance, chain_map):
    model = structure[0]
    peptide_atoms = [atom for residue in model[peptide_chain]
                     if PDB.is_aa(residue, standard=False)
                     for atom in residue if (atom.element or '').upper() not in {'H', 'D'}]
    if not peptide_atoms:
        return {}
    search = NeighborSearch(peptide_atoms)
    contacts = {}
    for chain_id in receptor_chains:
        residues = [residue for residue in model[chain_id] if PDB.is_aa(residue, standard=False)]
        positions = []
        for residue in residues:
            atoms = [atom for atom in residue if (atom.element or '').upper() not in {'H', 'D'}]
            if any(search.search(atom.coord, distance, level='A') for atom in atoms):
                positions.append(chain_map[chain_id]['residues'][residue.id])
        if positions:
            contacts[chain_map[chain_id]['id']] = positions
    return contacts


def prepare_case(reference_path, target_id, case, config):
    """Create a BoltzGen design specification from one reference complex."""
    reference_path = Path(reference_path).resolve()
    structure = load_structure(reference_path)
    chain_map = _target_chain_ids(reference_path, structure)
    chains = {chain.id for chain in structure[0]
              if any(PDB.is_aa(residue, standard=False) for residue in chain)}
    peptide_chain = case.get('peptide_chain') or config.get('peptide_chain')
    peptide = read_peptide(reference_path, peptide_chain)
    peptide_chain = peptide['peptide_chain']
    receptor_chains = case.get('receptor_chains') or config.get('receptor_chains')
    receptor_chains = list(receptor_chains or sorted(chains - {peptide_chain}))
    if not receptor_chains or peptide_chain in receptor_chains or not set(receptor_chains).issubset(chains):
        raise ValueError(f'Invalid receptor chains for {target_id}: {receptor_chains}')

    topology = case.get('topology', config.get('topology', 'head_tail'))
    if topology not in {'head_tail', 'disulfide', 'isopeptide', 'linear'}:
        raise ValueError(f'BoltzGen peptide adapter does not support topology {topology!r}')
    length = len(peptide['sequence'])
    bonds = case.get('bonds', config.get('bonds', []))
    sampled = None
    if topology == 'head_tail':
        bonds = [{'res1': 1, 'atom1': 'N', 'res2': length, 'atom2': 'C', 'type': 'head_tail'}]
        residue_constraints = []
    elif topology in {'disulfide', 'isopeptide'}:
        if not bonds:
            sampled = sample_topology_spec(topology, length, case.get('seed', config.get('seed', 0)))
            bonds = sampled['bonds']
        validate_bonds(bonds, 'A' * length)
        if topology == 'disulfide':
            for bond in bonds:
                if (bond.get('type') != 'disulfide' or bond.get('atom1') != 'SG' or bond.get('atom2') != 'SG'
                        or any(not 1 <= bond[f'res{i}'] <= length for i in (1, 2))):
                    raise ValueError('BoltzGen disulfide constraints must be in-range SG-SG bonds')
            residue_constraints = case.get('residue_constraints') or (
                sampled['residue_constraints'] if sampled else [
                    {'position': position, 'allowed': 'C'}
                    for position in sorted({bond[f'res{i}'] for bond in bonds for i in (1, 2)})])
        else:
            for bond in bonds:
                if (bond.get('type') != 'isopeptide' or (bond.get('atom1'), bond.get('atom2')) != ('NZ', 'CG')
                        or bond['res1'] == bond['res2']
                        or any(not 1 <= bond[f'res{i}'] <= length for i in (1, 2))):
                    raise ValueError('BoltzGen isopeptide constraints must be in-range Lys NZ to Asp/Asn CG bonds')
            residue_constraints = case.get('residue_constraints') or (
                sampled['residue_constraints'] if sampled else [
                    constraint for bond in bonds for constraint in (
                        {'position': bond['res1'], 'allowed': 'K'},
                        {'position': bond['res2'], 'allowed': 'DN'})])
    else:
        bonds = []
        residue_constraints = []

    occupied = chains | {str(value) for value in case.get('binder_chain', '')}
    binder_chain = case.get('binder_chain') or next(
        (value for value in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
         if value not in occupied), None)
    if not binder_chain:
        raise ValueError('No free single-character BoltzGen chain ID is available')

    cysteine_positions = [bond[f'res{i}'] for bond in bonds for i in (1, 2)
                          if bond['type'] == 'disulfide']
    fixed_residues = {}
    if topology == 'isopeptide':
        requested = {item['position']: item['allowed'] for item in residue_constraints}
        for bond in bonds:
            if bond['res1'] in requested and 'K' not in requested[bond['res1']]:
                raise ValueError('Isopeptide donor residue constraint is incompatible with Lys NZ')
            fixed_residues[bond['res1']] = 'K'
            acceptor = requested.get(bond['res2'], 'D')
            allowed_acceptors = set(acceptor) & {'D', 'N'}
            if not allowed_acceptors or bond['res2'] in fixed_residues:
                raise ValueError('Isopeptide acceptor residue constraint is incompatible with Asp/Asn CG')
            fixed_residues[bond['res2']] = 'D' if 'D' in allowed_acceptors else 'N'
    protein = {'id': binder_chain, 'sequence': _design_sequence(length, cysteine_positions, fixed_residues)}
    if residue_constraints:
        protein['residue_constraints'] = residue_constraints
    if topology == 'head_tail':
        protein['cyclic'] = True
    entities = [{'protein': protein}, {'file': {
        'path': str(reference_path),
        'include': [{'chain': {'id': chain_id}} for chain_id in receptor_chains],
        'structure_groups': 'all',
    }}]
    contacts = _contact_positions(structure, peptide_chain, receptor_chains,
                                   float(config.get('binding_distance', 10.0)), chain_map)
    binding_types = [{'chain': {'id': chain_id, 'binding': ','.join(map(str, positions))}}
                     for chain_id, positions in contacts.items()]
    target_chain_ids = [chain_map[chain_id]['id'] for chain_id in receptor_chains]
    entities[1]['file']['include'] = [{'chain': {'id': chain_id}} for chain_id in target_chain_ids]
    if binding_types:
        entities[1]['file']['binding_types'] = binding_types
    constraints = [{'bond': {'atom1': [binder_chain, bond['res1'], bond['atom1']],
                             'atom2': [binder_chain, bond['res2'], bond['atom2']]}}
                   for bond in bonds if bond['type'] in {'disulfide', 'isopeptide'}]
    spec = {'entities': entities}
    if constraints:
        spec['constraints'] = constraints
    return {'target_id': target_id, 'reference_path': str(reference_path),
            'peptide_chain': peptide_chain, 'receptor_chains': receptor_chains,
            'binder_chain': binder_chain, 'length': length, 'topology': topology,
            'bonds': bonds, 'residue_constraints': residue_constraints, 'design_spec': spec}


def build_command(config, spec_path, output_dir, gpu='0', topology='head_tail'):
    if str(gpu).lower() == 'cpu':
        raise ValueError('BoltzGen peptide-anything requires a CUDA-capable GPU')
    env_name = config.get('env', 'BoltzGen')
    binary = config.get('binary', 'boltzgen')
    conda = config.get('conda_binary', 'conda')
    prefix = ([conda, 'run', '--no-capture-output', '-n', env_name, binary]
              if env_name else [binary])
    cache = Path(config['cache_dir']).expanduser().resolve() if config.get('cache_dir') else None
    env = os.environ.copy()
    env['PYTHONNOUSERSITE'] = '1'
    if config.get('conda_envs_root'):
        env['CONDA_ENVS_PATH'] = str(Path(config['conda_envs_root']).expanduser())
    if config.get('disable_hf_xet', True):
        env['HF_HUB_DISABLE_XET'] = '1'
    if config.get('hf_xet_high_performance', False):
        env['HF_XET_HIGH_PERFORMANCE'] = '1'
    hub_timeout = str(config.get('hub_timeout_seconds', 600))
    env['HF_HUB_ETAG_TIMEOUT'] = hub_timeout
    env['HF_HUB_DOWNLOAD_TIMEOUT'] = hub_timeout
    env['CUDA_VISIBLE_DEVICES'] = str(gpu).removeprefix('cuda:')
    if config.get('hf_endpoint'):
        env['HF_ENDPOINT'] = config['hf_endpoint']
    if cache:
        env['HF_HOME'] = str(cache / 'hf')
        env['UV_CACHE_DIR'] = str(cache / 'uv')
    if config.get('seed') is not None:
        seed = int(config['seed'])
        bootstrap_dir = Path(output_dir).resolve() / 'seed_bootstrap'
        bootstrap_dir.mkdir(parents=True, exist_ok=True)
        (bootstrap_dir / 'sitecustomize.py').write_text(
            'import random\n'
            'import numpy as np\n'
            'import torch\n'
            'seed = int(__import__("os").environ["BONDFLOW_DESIGN_SEED"])\n'
            'random.seed(seed)\n'
            'np.random.seed(seed)\n'
            'torch.manual_seed(seed)\n'
            'if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)\n',
            encoding='utf-8')
        env['BONDFLOW_DESIGN_SEED'] = str(seed)
        existing_pythonpath = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = str(bootstrap_dir) + (os.pathsep + existing_pythonpath if existing_pythonpath else '')
    command = [*prefix, 'run', str(Path(spec_path).resolve()), '--output', str(Path(output_dir).resolve()),
               '--protocol', config.get('protocol', 'peptide-anything'),
               '--num_designs', str(config.get('num_designs', 8)),
               '--budget', str(config.get('budget', config.get('num_designs', 8))), '--devices', '1']
    if topology in {'disulfide', 'isopeptide'}:
        command += ['--inverse_fold_avoid', '']
    if cache:
        command += ['--cache', str(cache)]
    extra = config.get('args', [])
    if not isinstance(extra, list) or not all(isinstance(item, str) for item in extra):
        raise ValueError('models.boltzgen.args must be a list of command arguments')
    return command + extra, env


def _candidate_paths(run_dir, budget):
    final_dir = Path(run_dir) / 'final_ranked_designs' / f'final_{budget}_designs'
    if not final_dir.is_dir():
        return []
    # Nested before_refolding files are precursors and may lack side-chain coordinates.
    return sorted(path for path in final_dir.iterdir()
                  if path.is_file() and path.suffix.lower() in STRUCT_EXTS)


def _failed_records(target_id, expected, message, planned_topology='', design_prefix=''):
    prefix = f'{design_prefix}_' if design_prefix else ''
    return [{'target_id': target_id, 'design_id': f'{prefix}failed_{index:03d}', 'structure_path': '',
             'status': 'failed', 'error': str(message), 'peptide_chain': '', 'sequence': '',
             'bonds': [], 'planned_topology': planned_topology, 'topology_type': 'unknown', 'closure_status': 'not_run',
             'topology_status': 'unknown'} for index in range(expected)]


def closure_geometry(path, peptide_chain, bonds):
    """Check distances, keeping a geometry pass distinct from chemical validation."""
    if not bonds:
        return {'closure_status': 'not_applicable', 'closure_error': '', 'closure_distances': []}
    residues = [residue for residue in load_structure(path)[0][peptide_chain]
                if PDB.is_aa(residue, standard=False)]
    distances, errors = [], []
    for bond in bonds:
        try:
            distance = float(residues[bond['res1'] - 1][bond['atom1']] - residues[bond['res2'] - 1][bond['atom2']])
            if not math.isfinite(distance):
                raise ValueError('Nonfinite closure distance')
            distances.append(distance)
            lower, upper = (1.7, 2.5) if bond['type'] == 'disulfide' else (1.1, 1.8)
            if not lower <= distance <= upper:
                errors.append(f'{bond["res1"]}:{bond["atom1"]}-{bond["res2"]}:{bond["atom2"]} distance {distance:.3f} A outside [{lower},{upper}]')
        except (IndexError, KeyError, ValueError) as exc:
            errors.append(f'Closure endpoint missing or invalid: {exc}')
    return {'closure_status': 'failed' if errors else 'geometry_passed',
            'closure_error': '; '.join(errors), 'closure_distances': distances}


def _ranked_sequences(run_dir, budget):
    path = run_dir / 'final_ranked_designs' / f'final_designs_metrics_{budget}.csv'
    if not path.is_file():
        return {}
    with path.open(newline='') as handle:
        sequences = {}
        for row in csv.DictReader(handle):
            name, rank = row.get('file_name'), row.get('final_rank')
            sequence = row.get('designed_chain_sequence') or row.get('designed_sequence')
            if name and rank and sequence:
                sequences[f'rank{rank}_{Path(name).stem}'] = sequence
        return sequences


def _output_binder_chain(source, input_chain, expected_length, ranked_sequence):
    if not ranked_sequence and expected_length is None:
        return input_chain
    matches = []
    for chain in load_structure(source)[0]:
        sequence = ''.join(protein_letters_3to1_extended.get(r.resname, 'X')
                           for r in chain if PDB.is_aa(r, standard=False))
        if not sequence or (expected_length is not None and len(sequence) != expected_length):
            continue
        if not ranked_sequence or ranked_sequence == sequence:
            matches.append(chain.id)
    if len(matches) != 1:
        raise ValueError(f'Ranked output does not identify a unique binder chain in {source}: {matches}')
    return matches[0]


def normalize_outputs(run_dir, output_root, target_id, binder_chain, expected,
                      topology='head_tail', bonds=(), budget=None, design_prefix='',
                      *, expected_length=None):
    """Normalize BoltzGen's final ranked complexes into benchmark records."""
    run_dir, output_root = Path(run_dir), Path(output_root)
    budget = expected if budget is None else int(budget)
    sources = _candidate_paths(run_dir, budget)[:expected]
    ranked_sequences = _ranked_sequences(run_dir, budget)
    target_dir = output_root / target_id
    target_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, source in enumerate(sources):
        prefix = f'{design_prefix}_' if design_prefix else ''
        design_id = f'{prefix}design_{index:03d}_{source.stem}'
        destination = target_dir / f'{design_id}{source.suffix.lower()}'
        try:
            ranked_sequence = ranked_sequences.get(source.stem)
            output_chain = _output_binder_chain(source, binder_chain, expected_length, ranked_sequence)
            peptide = read_peptide(source, output_chain)
            sequence = peptide['sequence']
            if topology == 'head_tail':
                design_bonds = [{'res1': 1, 'atom1': 'N', 'res2': len(sequence),
                                 'atom2': 'C', 'type': 'head_tail'}]
                topology_status, error = 'known', ''
            elif topology == 'disulfide':
                design_bonds = [dict(bond) for bond in bonds]
                valid_cys = all(1 <= bond[f'res{i}'] <= len(sequence) and sequence[bond[f'res{i}'] - 1] == 'C'
                                for bond in design_bonds for i in (1, 2))
                topology_status = 'known' if valid_cys else 'invalid'
                error = '' if valid_cys else 'BoltzGen inverse-folding output changed a constrained Cys position'
                if not valid_cys:
                    design_bonds = []
            elif topology == 'isopeptide':
                design_bonds = [dict(bond) for bond in bonds]
                valid_sites = all(
                    bond.get('type') == 'isopeptide'
                    and all(1 <= bond[f'res{i}'] <= len(sequence) for i in (1, 2))
                    and sequence[bond['res1'] - 1] == 'K'
                    and sequence[bond['res2'] - 1] in {'D', 'N'}
                    for bond in design_bonds)
                topology_status = 'known' if valid_sites else 'invalid'
                error = '' if valid_sites else 'BoltzGen inverse-folding output changed an isopeptide endpoint residue'
                if not valid_sites:
                    design_bonds = []
            else:
                design_bonds, topology_status, error = [], 'known', ''
            validate_bonds(design_bonds, sequence)
            shutil.copy2(source, destination)
            intended_bonds = design_bonds if topology_status == 'known' else list(bonds)
            geometry = closure_geometry(source, output_chain, intended_bonds)
            sidecar = destination.with_suffix('.topology.json')
            if topology_status == 'known':
                sidecar.write_text(
                    json.dumps({'bonds': design_bonds, 'topology_source': 'boltzgen_spec'}, indent=2) + '\n',
                    encoding='utf-8')
            else:
                sidecar.unlink(missing_ok=True)
            records.append({'target_id': target_id, 'design_id': design_id,
                            'structure_path': str(destination.resolve()), 'status': 'ok', 'error': error,
                            'peptide_chain': output_chain, 'sequence': sequence, 'bonds': design_bonds,
                            'ranked_chain_source': ('designed_chain_sequence' if ranked_sequence else
                                                    'unique_length' if expected_length is not None else 'input_chain'),
                            'planned_bonds': intended_bonds, **geometry,
                            'planned_topology': topology, 'topology_type': topology if topology_status == 'known' else 'unknown',
                            'topology_status': topology_status, 'topology_source': 'boltzgen_spec'})
        except Exception as exc:
            records.append({'target_id': target_id, 'design_id': design_id, 'structure_path': '',
                            'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                            'peptide_chain': binder_chain, 'sequence': '', 'bonds': [],
                            'planned_topology': topology, 'topology_type': 'unknown',
                            'topology_status': 'unknown', 'closure_status': 'not_run'})
    records.extend(_failed_records(target_id, expected - len(records),
                                   f'BoltzGen produced {len(sources)} ranked structures; expected {expected}',
                                   planned_topology=topology, design_prefix=design_prefix))
    return records


def _run_command(command, env, logfile, timeout):
    with Path(logfile).open('w') as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)


def recover_ranked_outputs(source_root, output_dir, targets=None):
    """Reimport saved model outputs using the original specification and timing."""
    source_root, output_dir = Path(source_root), Path(output_dir)
    previous = source_root / 'manifest.jsonl'
    old_rows = {(r['target_id'], r['design_id']): r for r in read_jsonl(previous)} if previous.is_file() else {}
    records = []
    recovered_groups = set()
    spec_root = source_root / 'specs'
    for command_file in sorted(spec_root.glob('*.command.json')):
        metadata = json.loads(command_file.read_text())
        command = metadata['command']
        output_arg = Path(command[command.index('--output') + 1])
        target, prefix = output_arg.parent.name, output_arg.name
        if targets and target not in targets:
            continue
        group = source_root / 'boltzgen_runs' / target / prefix
        label = command_file.name.removesuffix('.command.json')
        spec = yaml.safe_load((spec_root / f'{label}_spec.yaml').read_text())
        protein = spec['entities'][0]['protein']
        sequence_spec = str(protein['sequence'])
        length = sum(int(token) if token.isdigit() else len(token)
                     for token in re.findall(r'\d+|[A-Z]+', sequence_spec))
        budget = int(command[command.index('--budget') + 1])
        rows = normalize_outputs(group, output_dir / 'designs', target, protein['id'], budget,
                                 metadata['planned_topology'], metadata['planned_bonds'],
                                 budget=budget, design_prefix=prefix, expected_length=length)
        for row in rows:
            old = old_rows.get((target, row['design_id']), {})
            if 'generation_task_seconds' in old:
                row['generation_task_seconds'] = old['generation_task_seconds']
            row['bond_site_seed'] = metadata['bond_site_seed']
        records.extend(rows)
        recovered_groups.add((target, prefix))
    if not records:
        raise ValueError(f'No BoltzGen task outputs found in {source_root}')
    for (target, _), old in old_rows.items():
        if old.get('status') == 'failed' and (not targets or target in targets):
            if not any(target == t and old['design_id'].startswith(prefix + '_') for t, prefix in recovered_groups):
                records.append(old)
    return records


def run(config, dataset, output_dir, gpu='0', gpus=None):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if config.get('ranked_run_root'):
        source = Path(config['ranked_run_root']).resolve()
        if source == output_dir:
            raise ValueError('Set a separate output root when importing BoltzGen ranked results')
        return recover_ranked_outputs(source, output_dir, dataset.get('targets'))
    targets = [path for path in Path(dataset['benchmark_dir']).iterdir()
               if path.is_file() and path.suffix.lower() in STRUCT_EXTS]
    if dataset.get('targets'):
        targets = [path for path in targets if path.stem in dataset['targets']]
    num_designs = config.get('num_designs', 8)
    budget = config.get('budget', num_designs)
    if (type(num_designs) is not int or num_designs < 1 or type(budget) is not int
            or not 1 <= budget <= num_designs):
        raise ValueError('BoltzGen num_designs must be positive and budget must be between 1 and num_designs')
    has_plan = 'topology_plan' in config
    if has_plan and budget != num_designs:
        raise ValueError('BoltzGen topology_plan requires budget == num_designs to preserve attempt quotas')
    configured_gpus = gpus if gpus is not None else gpu
    if isinstance(configured_gpus, (str, int)):
        configured_gpus = [configured_gpus]
    gpu_ids = list(dict.fromkeys(str(device).removeprefix('cuda:') for device in configured_gpus))
    generation_jobs = []
    target_files = {}
    for target in sorted(targets):
        target_id = target.stem
        target_files[target_id] = prepare_target_file(target, output_dir / 'specs' / f'{target_id}_target.pdb')
        base_case = {key: dataset[key] for key in ('peptide_chain', 'receptor_chains') if key in dataset}
        base_case.update(dataset.get('cases', {}).get(target_id, {}))
        plan_config = dict(config, budget=budget)
        if not has_plan and 'topology' in base_case:
            plan_config['topology'] = base_case['topology']
        plan = resolve_topology_plan(plan_config, {'head_tail', 'disulfide', 'isopeptide', 'linear'},
                                     count_key='budget', default_topology='head_tail')
        # A different sidechain specification is required for each independent sample.
        group_specs = []
        for plan_index, allocation in enumerate(plan):
            topology = allocation['topology']
            for index in range(allocation['num_designs']):
                prefix = f'{topology}_{index:03d}'
                case = deepcopy(base_case)
                seed = topology_seed(config.get('seed', 0), target_id, topology,
                                     index if has_plan else plan_index * allocation['num_designs'] + index)
                group_dir = output_dir / 'boltzgen_runs' / target_id / prefix
                if has_plan:
                    # Dataset bonds describe a reference, not every planned chemistry.
                    case['bonds'] = deepcopy(allocation.get('bonds', []))
                    case.pop('residue_constraints', None)
                for key in ('bonds', 'residue_constraints'):
                    if key in allocation:
                        case[key] = deepcopy(allocation[key])
                if not has_plan:
                    case.setdefault('bonds', deepcopy(config.get('bonds', [])))
                generation_jobs.append(dict(target=target, target_id=target_id, case=case,
                                            allocation=allocation, topology=topology, index=index,
                                            count=1, prefix=prefix, seed=seed, group_dir=group_dir))

    def run_group(job, gpu_id):
        target, target_id, case = job['target'], job['target_id'], deepcopy(job['case'])
        allocation, topology = job['allocation'], job['topology']
        index, count, prefix, seed = job['index'], job['count'], job['prefix'], job['seed']
        group_dir = job['group_dir']
        attempt_rows = []
        planned_bonds = deepcopy(case.get('bonds', []))
        try:
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', target_id) or target_id in {'.', '..'}:
                raise ValueError(f'Unsafe target identifier: {target_id}')
            case.update(topology=topology, seed=seed)
            if topology in {'disulfide', 'isopeptide'} and not case.get('bonds'):
                sampled = sample_topology_spec(topology,
                                               len(read_peptide(target, case.get('peptide_chain'))['sequence']),
                                               seed)
                case.update(bonds=sampled['bonds'], residue_constraints=sampled['residue_constraints'])
            prepared = prepare_case(target, target_id, case, config)
            planned_bonds = prepared['bonds']
            group_config = dict(config)
            group_config.update(num_designs=1, budget=1)
            if group_dir.exists():
                history = output_dir / 'boltzgen_history' / f'{target_id}_{prefix}_{uuid.uuid4().hex}'
                history.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(group_dir), history)
            label = f'{target_id}_{prefix or topology}'
            spec_path = output_dir / 'specs' / f'{label}_spec.yaml'
            spec_path.parent.mkdir(parents=True, exist_ok=True)
            target_path = target_files[target_id]
            for entity in prepared['design_spec']['entities']:
                if 'file' in entity:
                    entity['file']['path'] = str(target_path)
            spec_path.write_text(yaml.safe_dump(prepared['design_spec'], sort_keys=False), encoding='utf-8')
            command, env = build_command(group_config, spec_path, group_dir, gpu_id, topology)
            command_path = output_dir / 'specs' / f'{label}.command.json'
            command_path.write_text(json.dumps({'command': command, 'gpu': str(gpu_id), 'bond_site_seed': seed,
                                                'planned_topology': topology, 'planned_bonds': prepared['bonds']}, indent=2) + '\n')
            command_error = ''
            try:
                _run_command(command, env, output_dir / 'specs' / f'{label}.log', config.get('timeout_seconds', 43200))
            except Exception as exc:
                command_error = f'{type(exc).__name__}: {exc}'
            attempt_rows = normalize_outputs(group_dir, output_dir / 'designs', target_id,
                                             prepared['binder_chain'], count, topology, prepared['bonds'], count, prefix,
                                             expected_length=prepared['length'])
            for row in attempt_rows:
                row.update(bond_site_seed=seed, planned_bonds=prepared['bonds'])
                if command_error:
                    row['generation_warning'] = command_error
        except Exception as exc:
            attempt_rows = _failed_records(target_id, count, f'{type(exc).__name__}: {exc}', topology, prefix)
            for row in attempt_rows:
                row.update(bond_site_seed=seed, planned_bonds=planned_bonds)
        return attempt_rows

    records = []
    for outcome in run_gpu_pool(generation_jobs, gpu_ids, run_group):
        if outcome.error:
            job = outcome.job
            attempt_rows = _failed_records(job['target_id'], 1,
                                           f'{type(outcome.error).__name__}: {outcome.error}',
                                           job['topology'], job['prefix'])
            for row in attempt_rows:
                row.update(bond_site_seed=job['seed'], planned_bonds=job['case'].get('bonds', []),
                           generation_task_seconds=outcome.elapsed_seconds)
            records.extend(attempt_rows)
        else:
            for row in outcome.result:
                row['generation_task_seconds'] = outcome.elapsed_seconds
                records.append(row)
    return records
