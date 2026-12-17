"""Chain-specific structural novelty and bridges to the existing evaluator."""
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

from Bio import PDB

from .benchmark_state import atomic_json
from .benchmark_structures import load_structure, read_peptide
from .benchmark_models import selected_dataset


_PDB_ID = re.compile(r'(?<![A-Za-z0-9])([A-Za-z0-9]{4})(?![A-Za-z0-9])')


def _pdb_ids(value):
    return {match.lower() for match in _PDB_ID.findall(str(value or ''))}


def _leading_pdb_id(value):
    match = re.match(r'^([A-Za-z0-9]{4})(?:$|[_-])', str(value or ''))
    return match.group(1).lower() if match else None


def _reference_pdb_ids(record):
    identifiers = set()
    explicit_id = record.get('reference_pdb_id')
    if explicit_id:
        identifiers.update(_pdb_ids(explicit_id))
    benchmark_path = record.get('benchmark_path')
    if benchmark_path:
        identifier = _leading_pdb_id(Path(str(benchmark_path)).stem)
        if identifier:
            identifiers.add(identifier)
    target_id = record.get('target_id')
    if target_id:
        identifier = _leading_pdb_id(Path(str(target_id)).name)
        if identifier:
            identifiers.add(identifier)
    return identifiers


def parse_foldseek(path, peptide_query, peptide_length, known_queries=None,
                   excluded_target_ids=None):
    """Read query,target,qtmscore,qlen. Complex TM columns are never accepted."""
    result = {'status': 'no_hit', 'max_qtm': None, 'novelty': None, 'error': '',
              'n_hits': 0, 'excluded_hits': 0, 'unresolved_target_ids': []}
    try:
        peptide_queries = {peptide_query} if isinstance(peptide_query, str) else set(peptide_query)
        excluded_target_ids = {str(value).lower() for value in (excluded_target_ids or set())}
        if not peptide_queries:
            raise ValueError('At least one peptide query ID is required')
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
        if not lines:
            return result
        scores = []
        queries = set()
        unresolved_target_ids = set()
        for line in lines:
            fields = line.split('\t')
            if len(fields) != 4:
                raise ValueError('Expected exactly query,target,qtmscore,qlen')
            queries.add(fields[0])
            if fields[0] not in peptide_queries:
                continue
            score, length = float(fields[2]), int(fields[3])
            if not math.isfinite(score) or not 0 <= score <= 1 or length != peptide_length:
                raise ValueError('Invalid peptide qtmscore or query length')
            result['n_hits'] += 1
            target_ids = _pdb_ids(fields[1])
            if excluded_target_ids and not target_ids:
                unresolved_target_ids.add(fields[1])
            if excluded_target_ids & target_ids:
                result['excluded_hits'] += 1
                continue
            scores.append(score)
        result['unresolved_target_ids'] = sorted(unresolved_target_ids)
        if not scores:
            if queries.issubset(peptide_queries) or (known_queries and queries.issubset(set(known_queries))):
                return result
            raise ValueError(f'No matched peptide query {sorted(peptide_queries)!r}; chain mapping cannot be verified')
        result.update(status='ok', max_qtm=max(scores), novelty=1-max(scores))
    except (OSError, ValueError) as exc:
        result.update(status='error', error=str(exc))
    return result


def search_novelty(record, config, output_dir):
    """Search either the peptide alone or its full complex, scoring peptide qTM only."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mode = config.get('mode', 'complex_context')
    result = {'status': 'error', 'max_qtm': None, 'novelty': None, 'error': '',
              'mode': mode}
    try:
        binary = config.get('binary', 'foldseek')
        database = config.get('pdb_db')
        if not database or not Path(str(database) + '.dbtype').is_file():
            result.update(status='unavailable', error=f'Foldseek database prefix not found: {database}')
            atomic_json(out / 'result.json', result)
            return result
        structure = load_structure(record['structure_path'])
        peptide = record['peptide_chain']
        if peptide not in structure[0]:
            raise ValueError(f'Missing peptide chain {peptide}')
        if mode not in {'peptide_only', 'complex_context'}:
            raise ValueError(f'Unsupported Foldseek novelty mode: {mode}')
        mapped = {}
        if mode == 'peptide_only':
            for model in structure:
                for chain in list(model):
                    if chain.id != peptide:
                        model.detach_child(chain.id)
                model[peptide].id = 'L'
            mapped[peptide] = 'L'
        else:
            # PDB has one-character chain IDs; remap all chains to unambiguous labels.
            alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
            chains = list(structure[0])
            if len(chains) > len(alphabet):
                raise ValueError('Too many chains for Foldseek PDB query mapping')
            mapped = {chain.id: alphabet[i] for i, chain in enumerate(chains)}
            for model in structure:
                model_chains = [(chain, chain.id) for chain in model]
                for i, (chain, _) in enumerate(model_chains):
                    chain.id = f'_temporary_{i}'
                for chain, original_id in model_chains:
                    chain.id = mapped[original_id]
        query = out / 'query.pdb'
        writer = PDB.PDBIO()
        writer.set_structure(structure)
        writer.save(str(query))
        # Foldseek includes MODEL in query IDs when the input contains multiple
        # PDB models. Accept both forms so multi-model legacy outputs retain the
        # peptide chain mapping instead of becoming a false mapping error.
        expected = {'query_' + mapped[peptide]}
        if mode == 'peptide_only':
            expected.add('query')
        expected.update(f'query_MODEL_{i + 1}_{mapped[peptide]}'
                        for i, _ in enumerate(structure.get_models()))
        if mode == 'peptide_only':
            expected.update(f'query_MODEL_{i + 1}' for i, _ in enumerate(structure.get_models()))
        length = len(read_peptide(query, mapped[peptide])['sequence'])
        hits = out / 'hits.tsv'
        # Reusing a search temp folder across changed inputs is unsafe.
        tmp = out / 'tmp'
        if tmp.exists():
            shutil.rmtree(tmp)
        search_command = 'easy-search' if mode == 'peptide_only' else 'easy-multimersearch'
        args = [str(binary), search_command, str(query), str(database), str(hits), str(tmp),
                '--format-output', 'query,target,qtmscore,qlen', '--chain-name-mode', '1',
                '--threads', str(config.get('threads', 4)), '-s', str(config.get('sensitivity', 7.5)),
                '--max-seqs', str(config.get('max_seqs', 1000)), '-e', str(config.get('evalue', 10)),
                '--alignment-type', str(config.get('alignment_type', 2)),
                '--tmscore-threshold', str(config.get('tmscore_threshold', 0.0)),
                '--remove-tmp-files', '1']
        if config.get('exhaustive', False):
            args += ['--exhaustive-search', '1']
        reference_ids = set()
        if config.get('ignore_same_id', True):
            reference_ids = _reference_pdb_ids(record)
        atomic_json(out / 'search.json', {'command': args, 'chain_map': mapped,
                                         'peptide_query': sorted(expected), 'peptide_length': length,
                                         'mode': mode, 'ignore_same_id': config.get('ignore_same_id', True),
                                         'reference_pdb_ids': sorted(reference_ids),
                                         'database_version': config.get('database_version', '')})
        with (out / 'foldseek.log').open('w') as log:
            subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True,
                           timeout=config.get('timeout_seconds', 3600))
        known_queries = {'query_' + c for c in mapped.values()}
        known_queries.update(f'query_MODEL_{i + 1}_{c}'
                             for i, _ in enumerate(structure.get_models())
                             for c in mapped.values())
        if mode == 'peptide_only':
            known_queries.add('query')
            known_queries.update(f'query_MODEL_{i + 1}'
                                 for i, _ in enumerate(structure.get_models()))
        result = parse_foldseek(hits, expected, length, known_queries, reference_ids)
        result['mode'] = mode
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        result['error'] = str(exc)
    atomic_json(out / 'result.json', result)
    return result


def run_existing(manifest, dataset, model_id, config, output_dir):
    """Use the existing evaluator, with explicit target and design chain metadata."""
    script = Path(__file__).resolve().parents[1] / 'analysis' / 'evaluate_benchmark_designs.py'
    tasks = list(config['metrics'].get('existing', []))
    # Topology reference metrics consume per-edge closure decisions. Ensure the
    # unified bond evaluator runs even when a caller omitted legacy ``bond`` from
    # metrics.existing.
    if config['metrics'].get('peptide_reference', False) is not False and 'bond' not in tasks:
        tasks.append('bond')
    energy = config['metrics'].get('energy', False)
    if energy is not False:
        tasks.append('energy')
    if not tasks:
        return None
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    evaluation_dataset = selected_dataset(dataset, out)
    chains = {p.stem: evaluation_dataset.get('cases', {}).get(p.stem, {}).get('peptide_chain',
                                                                    evaluation_dataset.get('peptide_chain'))
              for p in Path(evaluation_dataset['benchmark_dir']).iterdir()
              if p.suffix.lower() in {'.pdb', '.cif', '.mmcif'}}
    atomic_json(out / 'reference_chains.json', {k: v for k, v in chains.items() if v})
    legacy = config.get('evaluation', {})
    prefix = [legacy['python']] if legacy.get('python') else (
        ['conda', 'run', '--no-capture-output', '-n', legacy['env'], 'python'] if legacy.get('env') else [sys.executable])
    command = prefix + [str(script), '--benchmark_dir', evaluation_dataset['benchmark_dir'], '--design_dir', str(Path(manifest).parent),
        '--design_manifest', str(manifest), '--reference_chains', str(out / 'reference_chains.json'),
        '--output_dir', str(out), '--eval_source', model_id, '--task_types', ','.join(tasks),
        '--num_workers', str(config['resources']['cpu_workers']), '--pair_workers', str(config['resources']['cpu_workers']),
        '--usalign_path', legacy.get('usalign_path', 'USalign'), '--prefer_dssp']
    if legacy.get('pairwise_tm') is False:
        command.append('--skip_pairwise_tm')
    if legacy.get('link_csv'):
        command += ['--link_csv', legacy['link_csv']]
    if config.get('_benchmark_novelty_jobs'):
        plan = out / 'novelty_jobs.json'
        atomic_json(plan, config['_benchmark_novelty_jobs'])
        command += ['--novelty_jobs', str(plan)]
    if energy is not False:
        command += ['--compute_energy']
        if isinstance(energy, dict) and not energy.get('relax', True):
            command += ['--no-energy_relax']
    with (out / 'evaluation.log').open('w') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    csv = out / 'design_level_metrics.csv'
    if not csv.is_file():
        raise RuntimeError(f'Existing evaluator produced no metrics; see {out / "evaluation.log"}')
    return csv
