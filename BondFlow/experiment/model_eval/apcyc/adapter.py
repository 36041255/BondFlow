"""Modern APCyc bundle adapter; legacy api.run remains in the original runner.

Predicted topology is peptide-local and one-based in the canonical manifest.
Only structures accepted by APCyc's chemical closure validator are status=ok.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
from Bio import PDB
from Bio.Data.PDBData import protein_letters_3to1_extended

from ..benchmark_gpu_pool import run_gpu_pool

SOURCE_REVISION = '86073f105eb26fac02969947f1f6ba5db5526dda'
MODEL_REVISION = 'df2e74adadd171cb9a751d021e8b958ea6538c77'
MODEL_REPO = 'qiaoqian0214/APCyc'
REPO_ROOT = Path(__file__).resolve().parents[4]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def _jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))


def target_paths(dataset):
    root = Path(dataset['benchmark_dir']).resolve()
    paths = [root] if root.is_file() else sorted(root.glob('*.pdb'))
    selected = dataset.get('targets')
    if selected:
        paths = [p for p in paths if p.stem in selected]
        missing = set(selected) - {p.stem for p in paths}
        if missing:
            raise ValueError(f'Unknown APCyc targets: {sorted(missing)}')
    if not paths:
        raise ValueError(f'No benchmark PDBs in {root}')
    for p in paths:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', p.stem):
            raise ValueError(f'Unsafe target ID: {p.stem}')
    return paths


def _aa(chain):
    return [r for r in chain if PDB.is_aa(r, standard=False)]


def _case_selection(path, dataset):
    model = PDB.PDBParser(QUIET=True).get_structure(path.stem, str(path))[0]
    chains = {c.id: _aa(c) for c in model if _aa(c)}
    case = {k: dataset[k] for k in ('peptide_chain', 'receptor_chains', 'length') if k in dataset}
    case.update(dataset.get('cases', {}).get(path.stem, {}))
    peptide = case.get('peptide_chain') or min(chains, key=lambda c: len(chains[c]))
    receptor = case.get('receptor_chains') or [c for c in chains if c != peptide]
    if isinstance(receptor, str):
        receptor = [receptor]
    if peptide not in chains or not receptor or peptide in receptor or len(set(receptor)) != len(receptor):
        raise ValueError('Reference peptide and receptor chains must exist and be distinct')
    if any(c not in chains for c in receptor):
        raise ValueError(f'Reference receptor chains missing: {receptor}')
    length = case.get('length', case.get('peptide_length', len(chains[peptide])))
    if type(length) is not int or length < 4:
        raise ValueError('APCyc requires peptide length >= 4')
    return model, chains, peptide, receptor, length, case


def prepare_inputs(dataset, output_dir, pocket_distance=10.0):
    """Prepare real pocket manifests, with reversible author-chain/residue mapping.

    Multiple receptor chains are represented as one R chain for the APCyc model.
    Original receptor chains/numbering are restored before closure relaxation.
    """
    if not np.isfinite(pocket_distance) or pocket_distance <= 0:
        raise ValueError('pocket_distance must be finite and positive')
    output_dir = Path(output_dir).resolve()
    records = []
    for path in target_paths(dataset):
        model, chains, peptide, receptor, length, case = _case_selection(path, dataset)
        directory = output_dir / path.stem
        directory.mkdir(parents=True, exist_ok=True)
        ligand_atoms = [a for r in chains[peptide] for a in r if a.element not in {'H', 'D'}]
        search = PDB.NeighborSearch(ligand_atoms)
        structure = PDB.Structure.Structure('condition')
        condition = PDB.Model.Model(0)
        structure.add(condition)
        merged = PDB.Chain.Chain('R')
        condition.add(merged)
        pocket, mapping, omitted = [], [], []
        explicit_pocket = case.get('pocket_residues')
        allowed = {(str(c), int(pos[0]), str(pos[1] or ' ')) for c, pos in explicit_pocket} if explicit_pocket else None
        for chain_id in receptor:
            for residue in chains[chain_id]:
                source_position = (chain_id, int(residue.id[1]), residue.id[2] or ' ')
                selected = (source_position in allowed if allowed is not None else
                            any(search.search(a.coord, pocket_distance) for a in residue if a.element not in {'H', 'D'}))
                missing_atoms = [atom for atom in ('N', 'CA', 'C', 'O') if atom not in residue]
                if missing_atoms:
                    if selected:
                        raise ValueError(f'Incomplete receptor backbone in pocket: {chain_id}:{residue.id}')
                    omitted.append(dict(source_chain=chain_id, source_residue_number=source_position[1],
                                        source_insertion_code=source_position[2], missing_atoms=missing_atoms))
                    continue
                index = len(mapping) + 1
                copy = deepcopy(residue)
                copy.detach_parent()
                copy.id = (' ', index, ' ')
                if copy.resname == 'MSE':
                    copy.resname = 'MET'
                merged.add(copy)
                mapping.append(dict(model_residue_number=index, source_chain=chain_id,
                                    source_residue_number=int(residue.id[1]), source_insertion_code=residue.id[2]))
                if selected:
                    pocket.append(['R', [index, ' ']])
        if len(pocket) < 3:
            raise ValueError(f'{path.stem}: pocket requires at least three matching C-alpha atoms')
        pdb = directory / 'receptor.pdb'
        io = PDB.PDBIO()
        io.set_structure(structure)
        io.save(str(pdb))
        pocket_path, map_path = directory / 'pocket.json', directory / 'mapping.json'
        _json(pocket_path, pocket)
        _json(map_path, dict(reference_pdb=str(path), reference_sha256=sha256(path),
                             peptide_chain=peptide, receptor_chains=receptor,
                             chain_selection='explicit' if case.get('peptide_chain') else 'shortest_chain',
                             receptor_residues=mapping, omitted_receptor_residues=omitted,
                             pocket_distance_angstrom=pocket_distance,
                             pocket_source='explicit' if allowed is not None else 'reference_ligand_contacts'))
        records.append(dict(sample_id=path.stem, complex_pdb=str(pdb), pocket_json=str(pocket_path),
                            peptide_length=length, receptor_chain='R', peptide_chain='L', mapping_json=str(map_path)))
    _jsonl(output_dir / 'manifest.jsonl', records)
    return records


def canonical_bonds(row):
    """Convert official zero-based topology into validated one-based atom pairs."""
    if row.get('pair_index_base') != 0:
        raise ValueError('APCyc pair_index_base must explicitly be zero')
    pair, sequence = row.get('pair_hat'), row['sequence']
    if not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int for i in pair):
        raise ValueError('Invalid APCyc pair_hat')
    i, j = pair
    if not 0 <= i < j < len(sequence):
        raise ValueError('Pair endpoints must be ordered, distinct and in range')
    kind = row['type_hat']
    if kind == 'HT':
        if (i, j) != (0, len(sequence) - 1):
            raise ValueError('Head-tail closure requires terminal endpoints')
        i, a, j, b, typ = i, 'N', j, 'C', 'head_tail'
    elif kind == 'SS':
        if sequence[i] != 'C' or sequence[j] != 'C' or j - i < 3:
            raise ValueError('Disulfide requires Cys-Cys with sequence separation >= 3')
        a, b, typ = 'SG', 'SG', 'disulfide'
    elif kind == 'ISO':
        if sequence[i] == 'K' and sequence[j] in 'DN':
            pass
        elif sequence[j] == 'K' and sequence[i] in 'DN':
            i, j = j, i
        else:
            raise ValueError('Isopeptide requires Lys-Asp/Asn')
        a, b, typ = 'NZ', 'CG', 'isopeptide'
    else:
        raise ValueError(f'Unsupported APCyc cyclization type: {kind}')
    return [dict(res1=i + 1, atom1=a, res2=j + 1, atom2=b, type=typ)]


def build_sample_command(config, manifest, raw_dir, gpu='0'):
    root = Path(config.get('root', REPO_ROOT / 'external/APCyc')).resolve()
    prefix = [str(config['python'])] if config.get('python') else (
        ['conda', 'run', '--no-capture-output', '-n', config.get('env', 'APCyc'), 'python']
        if config.get('env', 'APCyc') not in {None, '', 'none', 'system'} else ['python'])
    device = 'cpu' if str(gpu) == 'cpu' else 'cuda:0'
    env = os.environ.copy()
    if config.get('conda_envs_root'):
        env['CONDA_ENVS_PATH'] = str(Path(config['conda_envs_root']).expanduser())
    if device != 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = str(gpu).removeprefix('cuda:')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONNOUSERSITE'] = '1'
    command = [*prefix, '-m', 'apcyc.sample', '--bundle', str(Path(config['bundle']).resolve()),
               '--input', str(Path(manifest).resolve()), '--out-dir', str(Path(raw_dir).resolve()),
               '--config', str(Path(config.get('config', root / 'configs/inference/default.yaml')).resolve()),
               '--device', device, '--seed', str(config.get('seed', 2021)),
               '--num-samples', str(config.get('num_designs', 8))]
    if config.get('no_sidechain_opt'):
        command.append('--no-sidechain-opt')
    return command, env


def _run_command(command, root, env, logfile, timeout):
    with Path(logfile).open('w') as handle:
        subprocess.run(command, cwd=str(root), env=env, stdout=handle, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)


def _normalize_raw(row, raw_dir, normalized_dir, mapping):
    """Restore original receptor chains before CPSea can infer polymer bonds."""
    source = (Path(raw_dir) / row['pdb']).resolve()
    if not source.is_relative_to(Path(raw_dir).resolve()):
        raise ValueError('APCyc output PDB escapes its run directory')
    generated = PDB.PDBParser(QUIET=True).get_structure('generated', str(source))[0]
    reference = PDB.PDBParser(QUIET=True).get_structure('reference', mapping['reference_pdb'])[0]
    output = PDB.Structure.Structure('design')
    model = PDB.Model.Model(0)
    output.add(model)
    for chain in mapping['receptor_chains']:
        cloned = deepcopy(reference[chain])
        cloned.detach_parent()
        for residue in list(cloned):
            if not PDB.is_aa(residue, standard=False):
                cloned.detach_child(residue.id)
        model.add(cloned)
    ligand = deepcopy(generated[row.get('peptide_chain', 'L')])
    ligand.detach_parent()
    ligand.id = mapping['peptide_chain']
    model.add(ligand)
    normalized_dir.mkdir(parents=True, exist_ok=True)
    filename = source.name
    io = PDB.PDBIO()
    io.set_structure(output)
    io.save(str(normalized_dir / filename))
    return {**row, 'pdb': filename, 'peptide_chain': ligand.id,
            'receptor_chain': mapping['receptor_chains'][0], 'receptor_chains': mapping['receptor_chains'],
            'pocket_json': mapping.get('original_pocket_json', ''), 'raw_prediction_path': str(source)}


def canonical_record(row, mapping, output_dir, design_index=None):
    topology_error = ''
    try:
        bonds = canonical_bonds(row)
        topology_status = 'known'
    except (KeyError, TypeError, ValueError) as exc:
        bonds = []
        topology_status = ('invalid' if row.get('type_hat') is not None or row.get('pair_hat') is not None
                           else 'unknown')
        topology_error = f'{type(exc).__name__}: {exc}'
    validated = row.get('chemical_closure_validated') is True and row.get('structure_status') == 'relaxed_and_validated'
    source = Path(row['pdb']).resolve()
    if not source.is_file():
        raise FileNotFoundError(f'APCyc structure is missing: {source}')
    closure_status = 'validated' if validated else row.get('closure_status', 'not_run')
    if closure_status not in {'validated', 'failed', 'not_run'}:
        closure_status = 'not_run'
    closure_error = '' if validated else str(row.get('closure_error') or '')
    if topology_status != 'known' and not validated:
        if not topology_error:
            topology_error = closure_error
        closure_status, closure_error = 'not_run', ''
    error = topology_error or closure_error
    if not validated and not error:
        error = 'Chemical closure validation was not run.' if closure_status == 'not_run' else 'Chemical closure validation failed.'
    index = int(row.get('sample_idx', 1)) - 1 if design_index is None else int(design_index)
    design_id = f'design_{index:03d}_seed{row.get("seed", 0)}'
    record = dict(target_id=row['sample_id'], design_id=design_id, structure_path=str(source),
                  peptide_chain=row.get('peptide_chain', mapping.get('peptide_chain', 'L')),
                  sequence=row['sequence'], residue_tokens=row.get('residue_tokens'), bonds=bonds, topology_status=topology_status,
                  topology_source='apcyc_predicted_pair', status='ok', closure_status=closure_status,
                  closure_error=closure_error, topology_error=topology_error,
                  error='' if validated else error,
                  seed=row.get('seed'), structure_status=row.get('structure_status', 'raw_prediction_not_relaxed'),
                  chemical_closure_validated=validated, benchmark_path=mapping['reference_pdb'])
    if validated:
        destination = Path(output_dir) / 'designs' / row['sample_id'] / (design_id + '.pdb')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        record['structure_path'] = str(destination.resolve())
        _json(destination.with_suffix('.topology.json'), dict(bonds=bonds, topology_status='known',
                    source='APCyc validated closure', chemical_closure_validated=True))
    return record


def _failure(path, index, config, error, availability='failed', seed=None):
    if seed is None:
        seed = _design_seed(config, path, index)
    return dict(target_id=path.stem, design_id=f'design_{index:03d}_seed{seed}', structure_path='',
                benchmark_path=str(path), peptide_chain='', sequence='', bonds=[], topology_status='unknown',
                status='failed', error=str(error), seed=seed, availability_status=availability,
                chemical_closure_validated=False)


def _design_seed(config, path, index):
    value = f'{config.get("seed", 2021)}:{Path(path).stem}:{index}'.encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], 'little')


@dataclass(frozen=True)
class APCycDesignJob:
    path: Path
    design_index: int
    seed: int
    prepared: dict


def run(config, dataset, output_dir, gpu='0', gpus=None):
    """Execute modern bundle sampling and closure, returning canonical manifest rows."""
    if config.get('mode', 'bundle') != 'bundle':
        raise ValueError('Use design_cyclic_peptides_apcyc.py directly for explicit legacy mode')
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    attempts = output_dir / 'attempts'
    attempts.mkdir(exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix='run_', dir=attempts))
    # Keep previous accepted artifacts out of the current canonical design tree.
    if (output_dir / 'designs').exists():
        (output_dir / 'designs').rename(work_dir / 'previous_designs')
    count = config.get('num_designs', 8)
    if type(count) is not int or count < 1:
        raise ValueError('num_designs must be a positive integer')
    paths, records = target_paths(dataset), []
    configured_gpus = gpus if gpus is not None else gpu
    if isinstance(configured_gpus, (str, int)):
        configured_gpus = [configured_gpus]
    gpu_ids = list(dict.fromkeys(str(device).removeprefix('cuda:') for device in configured_gpus))
    bundle = Path(config.get('bundle', REPO_ROOT / 'external/APCyc/weights/apcyc-base.pt')).resolve()
    config = {**config, 'bundle': str(bundle)}
    root = Path(config.get('root', REPO_ROOT / 'external/APCyc')).resolve()
    provenance = dict(source_revision=SOURCE_REVISION, model_repo=MODEL_REPO, model_revision=config.get('model_revision', MODEL_REVISION),
                      bundle_path=str(bundle), bundle_sha256=sha256(bundle) if bundle.is_file() else None,
                      reference_sha256={p.stem: sha256(p) for p in paths})
    if (root / 'source_provenance.json').is_file():
        provenance['source'] = json.loads((root / 'source_provenance.json').read_text())
        provenance['source_revision'] = provenance['source'].get('revision')
    else:
        provenance['source_revision'] = None
    code_files = sorted(p for directory in ['apcyc', 'models', 'data', 'utils', 'pipelines']
                        for p in (root / directory).rglob('*.py'))
    provenance['source_tree_sha256'] = hashlib.sha256(''.join(
        str(p.relative_to(root)) + ':' + sha256(p) + '\n' for p in code_files).encode()).hexdigest()
    provenance['adapter_sha256'] = sha256(__file__)
    inference_config = Path(config.get('config', root / 'configs/inference/default.yaml'))
    provenance['inference_config_sha256'] = sha256(inference_config) if inference_config.is_file() else None
    provenance['sampling'] = {k: config.get(k, default) for k, default in
                              [('seed', 2021), ('num_designs', 8), ('pocket_distance', 10.0), ('no_sidechain_opt', False)]}
    cpsea_value = config.get('cpsea_relax_dir') or config.get('cpsea_root')
    if cpsea_value:
        cpsea_path = Path(cpsea_value)
        if not (cpsea_path / 'base_model.py').is_file():
            cpsea_path = cpsea_path / 'Model_Generation_and_Evaluation/PostProcess/Relax'
        provenance['closure_source_sha256'] = {str(p.relative_to(cpsea_path)): sha256(p)
            for p in sorted(cpsea_path.rglob('*')) if p.is_file() and p.suffix in {'.py', '.xml'}}
    _json(output_dir / 'provenance.json', provenance)
    _json(work_dir / 'provenance.json', provenance)
    if not bundle.is_file():
        error = ('Gated APCyc generator missing. Obtain access at https://huggingface.co/qiaoqian0214/APCyc, '
                 'then set HF_TOKEN and run the APCyc setup --download-weights interface.')
        records = [_failure(p, k, config, error, 'gated_weights_missing', seed=_design_seed(config, p, k))
                   for p in paths for k in range(count)]
        _jsonl(output_dir / 'manifest.jsonl', records)
        _jsonl(work_dir / 'manifest.jsonl', records)
        return records
    jobs = []
    prepared_by_target = {}
    for path in paths:
        try:
            single = {**dataset, 'targets': [path.stem]}
            inp = prepare_inputs(single, work_dir / 'inputs' / path.stem,
                                 float(config.get('pocket_distance', 10.0)))[0]
            mapping = json.loads(Path(inp['mapping_json']).read_text())
            original_pocket = []
            selected = {int(v[1][0]) for v in json.loads(Path(inp['pocket_json']).read_text())}
            for entry in mapping['receptor_residues']:
                if entry['model_residue_number'] in selected:
                    original_pocket.append([entry['source_chain'], [entry['source_residue_number'], entry['source_insertion_code']]])
            pocket_path = Path(inp['mapping_json']).parent / 'original_pocket.json'
            _json(pocket_path, original_pocket)
            mapping['original_pocket_json'] = str(pocket_path)
            prepared_by_target[path.stem] = mapping
            for index in range(count):
                seed = _design_seed(config, path, index)
                jobs.append(APCycDesignJob(path, index, seed, inp))
        except Exception as exc:
            records.extend(_failure(path, index, config, f'{type(exc).__name__}: {exc}',
                                    seed=_design_seed(config, path, index))
                           for index in range(count))

    def run_design(job, gpu_id):
        path = job.path
        index, seed, inp = job.design_index, job.seed, job.prepared
        mapping = prepared_by_target[path.stem]
        prepared = work_dir / 'jobs' / path.stem / f'design_{index:03d}'
        raw, normalized, relaxed = [prepared / name for name in ('raw', 'normalized', 'relaxed')]
        try:
            job_config = {**config, 'num_designs': 1, 'seed': seed}
            # Each queue task owns an isolated one-record input manifest so
            # concurrent APCyc subprocesses never share raw output paths.
            _jsonl(prepared / 'manifest.jsonl', [inp])
            command, env = build_sample_command(job_config, prepared / 'manifest.jsonl', raw, gpu_id)
            raw.parent.mkdir(parents=True, exist_ok=True)
            _json(prepared / 'command.json', dict(command=command, cwd=str(root), gpu=str(gpu_id)))
            _run_command(command, root, env, prepared / 'sampling.log', config.get('timeout', 7200))
            prediction = raw / 'predictions.jsonl'
            rows = [json.loads(s) for s in prediction.read_text().splitlines() if s.strip()]
            if (len(rows) != 1 or any(r['sample_id'] != path.stem for r in rows)
                    or [r.get('sample_idx', 0) for r in rows] != [1]):
                raise ValueError(f'APCyc single-design task generated {len(rows)} rows for {path.stem}')
            normalized_rows = [_normalize_raw(r, raw, normalized, mapping) for r in rows]
            _jsonl(normalized / 'predictions.jsonl', normalized_rows)
            prefix = command[:command.index('-m')]
            relax_command = [*prefix, '-m', 'pipelines.postprocess', '--predictions', str(normalized / 'predictions.jsonl'),
                             '--out-dir', str(relaxed)]
            cpsea = config.get('cpsea_relax_dir') or config.get('cpsea_root')
            if cpsea and not (Path(cpsea) / 'base_model.py').is_file():
                cpsea = str(Path(cpsea) / 'Model_Generation_and_Evaluation/PostProcess/Relax')
            if config.get('relax_python') and cpsea:
                relax_command += ['--relax-python', str(config['relax_python']), '--cpsea-relax-dir', str(cpsea)]
            _run_command(relax_command, root, env, prepared / 'relaxation.log', config.get('timeout', 7200))
            accepted = [json.loads(s) for s in (relaxed / 'predictions.jsonl').read_text().splitlines() if s.strip()]
            good = {r['pdb']: r for r in accepted}
            reports = json.loads((relaxed / 'status.json').read_text())
            report_by_pdb = {r['pdb']: r for r in reports['records']}
            results = []
            for row in normalized_rows:
                accepted_row = good.get(row['pdb'])
                report = report_by_pdb.get(row['pdb'], {})
                closure_status = ('validated' if accepted_row else
                                  'not_run' if report.get('status') == 'topology_eligible_not_relaxed' else 'failed')
                closure_error = ('' if accepted_row or closure_status == 'not_run' else
                                 report.get('reason', report.get('status', 'not accepted')))
                final = {**(accepted_row or row), 'pdb': str((relaxed if accepted_row else normalized) / row['pdb']),
                         'closure_status': closure_status, 'closure_error': closure_error}
                try:
                    record = canonical_record(final, mapping, output_dir, design_index=index)
                except Exception as exc:
                    record = _failure(path, index, config, f'Invalid predicted topology: {exc}', seed=seed)
                    record.update(structure_path=final['pdb'], peptide_chain=final.get('peptide_chain', 'L'),
                                  sequence=final.get('sequence', ''), structure_status='rejected_topology')
                record['provenance_path'] = str(work_dir / 'provenance.json')
                record['raw_prediction_path'] = str(raw / row['pdb'])
                record['sampling_run_path'] = str(raw / 'run.json')
                results.append(record)
            if len(results) != 1:
                raise ValueError(f'APCyc returned {len(results)} canonical rows for one design task')
            return results[0]
        except Exception as exc:
            return _failure(path, index, config, f'{type(exc).__name__}: {exc}', seed=seed)

    for outcome in run_gpu_pool(jobs, gpu_ids, run_design):
        if outcome.error:
            job = outcome.job
            row = _failure(job.path, job.design_index, config,
                           f'{type(outcome.error).__name__}: {outcome.error}', seed=job.seed)
        else:
            row = outcome.result
        row['generation_task_seconds'] = getattr(outcome, 'elapsed_seconds', 0.0)
        records.append(row)
    _jsonl(output_dir / 'manifest.jsonl', records)
    _jsonl(work_dir / 'manifest.jsonl', records)
    return records


def main(argv=None):
    import argparse
    import yaml
    from .setup import environment_python
    parser = argparse.ArgumentParser(description=__doc__)
    shared_root = Path(os.environ.get('BONDFLOW_SHARED_ROOT', '/home/public/BondFlow'))
    conda_root = Path(os.environ.get('BONDFLOW_CONDA_ROOT', '/home/xjt/.conda/envs'))
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--root', default=str(shared_root / 'external/APCyc'))
    parser.add_argument('--bundle', default=str(shared_root / 'external/APCyc/weights/apcyc-base.pt'))
    parser.add_argument('--env', default='APCyc')
    parser.add_argument('--config', help='Official inference options YAML')
    parser.add_argument('--cases', help='YAML mapping target IDs to peptide/receptor chain settings')
    parser.add_argument('--peptide-chain')
    parser.add_argument('--receptor-chains', nargs='+')
    parser.add_argument('--num-designs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--cpsea-root', default=str(shared_root / 'external/CPSea'))
    parser.add_argument('--relax-python', default=str(conda_root / 'APCyc/bin/python'))
    args = parser.parse_args(argv)
    config = {k: v for k, v in vars(args).items() if v is not None}
    config['relax_python'] = args.relax_python or str(environment_python(config))
    dataset = dict(benchmark_dir=args.input_dir)
    if args.peptide_chain:
        dataset['peptide_chain'] = args.peptide_chain
    if args.receptor_chains:
        dataset['receptor_chains'] = args.receptor_chains
    if args.cases:
        dataset['cases'] = yaml.safe_load(Path(args.cases).read_text())
    rows = run(config, dataset, args.out_dir, args.gpu)
    failed = sum(row['status'] != 'ok' for row in rows)
    print(json.dumps(dict(samples=len(rows), accepted=len(rows) - failed, failed=failed,
                          manifest=str(Path(args.out_dir).resolve() / 'manifest.jsonl'))))
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
