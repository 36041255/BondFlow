"""Reference-set utilities for peptide-only structural Coverage.

The natural-peptide export contains one manifest row per chain while a source
mmCIF may contain many chains.  This module makes that chain boundary explicit
before any Foldseek search is run.
"""
from __future__ import annotations

import copy
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from Bio import PDB

from .benchmark_structures import STRUCT_EXTS, load_structure, read_jsonl, read_peptide

try:
    import gemmi
except ImportError:  # pragma: no cover - the project environment normally has gemmi
    gemmi = None


def _safe_id(value: str) -> str:
    result = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value))
    return result.strip('._') or 'peptide'


def load_reference_manifest(manifest_path: str, structures_root: str | None = None) -> list[dict]:
    """Load and resolve the per-chain PDB reference manifest."""
    path = Path(manifest_path).expanduser().resolve()
    rows = read_jsonl(path)
    root = Path(structures_root).expanduser().resolve() if structures_root else path.parent
    resolved = []
    for index, source in enumerate(rows):
        row = dict(source)
        raw = row.get('structure_path') or row.get('source_structure_path')
        if not raw:
            row.update(status='failed', error='reference row has no structure_path')
            resolved.append(row)
            continue
        candidate = Path(str(raw)).expanduser()
        if not candidate.is_absolute():
            candidate = path.parent / candidate
            if not candidate.is_file() and structures_root:
                candidate = root / Path(str(raw)).name
        row['structure_path'] = str(candidate.resolve())
        # The exported manifest records both namespaces.  Its structure files
        # are written with author chain IDs, so prefer that ID when the primary
        # chain field is explicitly label_asym_id.  Older/toy manifests only
        # have ``chain_id`` and continue to use it directly.
        namespace = str(row.get('chain_id_namespace', '')).lower()
        if namespace in {'label_asym_id', 'label', 'label_asym'} and row.get('auth_chain_id'):
            row['peptide_chain'] = row.get('auth_chain_id')
        else:
            row['peptide_chain'] = row.get('peptide_chain') or row.get('chain_id') or row.get('auth_chain_id')
        row['reference_id'] = str(row.get('id') or f'{row.get("pdb_id", "reference")}:{row.get("peptide_chain", "")}'
                                  or f'reference_{index}')
        row.setdefault('pdb_id', str(row['reference_id']).split(':', 1)[0])
        row.setdefault('status', 'ok' if candidate.is_file() and row.get('peptide_chain') else 'failed')
        if row['status'] != 'ok':
            row.setdefault('error', 'reference structure or peptide chain is missing')
        resolved.append(row)
    return resolved


def _extract_chain(record: dict, destination: Path) -> dict:
    row = dict(record)
    source = Path(row['structure_path'])
    chain_id = row.get('peptide_chain')
    try:
        if (destination.is_file() and destination.stat().st_size > 0
                and destination.stat().st_mtime_ns >= source.stat().st_mtime_ns):
            row.update(status='ok', peptide_path=str(destination.resolve()), peptide_chain='L',
                       extracted_sequence=row.get('sequence', ''), error='')
            return row
        if not source.is_file():
            raise FileNotFoundError(source)
        if not chain_id:
            raise ValueError('peptide chain is required for reference extraction')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if gemmi is not None and source.suffix.lower() in {'.cif', '.mmcif'}:
            # gemmi avoids constructing/deep-copying the complete Biopython
            # object graph for every manifest row.  This matters for manifests
            # with many chains pointing at the same large mmCIF files.
            source_structure = gemmi.read_structure(str(source))
            if len(source_structure) == 0:
                raise ValueError(f'structure has no models: {source}')
            source_chain = source_structure[0].find_chain(str(chain_id))
            if source_chain is None:
                raise ValueError(f'peptide chain {chain_id} is missing from {source}')
            selected = source_chain.clone()
            selected.name = 'L'
            peptide = gemmi.Structure()
            model = gemmi.Model('1')
            model.add_chain(selected)
            peptide.add_model(model)
            peptide.write_pdb(str(destination))
        else:
            structure = load_structure(source)
            if chain_id not in structure[0]:
                raise ValueError(f'peptide chain {chain_id} is missing from {source}')
            selected = copy.deepcopy(structure[0][chain_id])
            selected.detach_parent()
            selected.id = 'L'
            peptide = PDB.Structure.Structure('peptide')
            model = PDB.Model.Model(0)
            peptide.add(model)
            model.add(selected)
            writer = PDB.PDBIO()
            writer.set_structure(peptide)
            writer.save(str(destination))
        observed = read_peptide(destination, 'L')['sequence']
        expected = row.get('sequence')
        if expected and observed != expected:
            raise ValueError(f'peptide sequence mismatch: expected {expected}, got {observed}')
        row.update(status='ok', peptide_path=str(destination.resolve()), peptide_chain='L',
                   extracted_sequence=observed, error='')
    except (OSError, KeyError, ValueError, IndexError) as exc:
        row.update(status='failed', peptide_path='', error=str(exc))
    return row


def extract_peptide_records(records: list[dict], output_dir: str) -> list[dict]:
    """Extract each explicitly selected peptide chain into a one-chain PDB."""
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = []
    for index, record in enumerate(records):
        identifier = _safe_id(record.get('reference_id') or record.get('id') or record.get('design_id')
                              or f'peptide_{index}')
        result.append(_extract_chain(record, output / f'{identifier}.pdb'))
    return result


def _query_id(path_value: str) -> str:
    return Path(path_value).stem


def parse_coverage_hits(path: str, query_ids: list[str], thresholds: list[float]) -> dict:
    """Parse Foldseek ``query,target,qtmscore,qlen`` coverage output."""
    query_ids = list(dict.fromkeys(str(value) for value in query_ids))
    maxima = {}
    errors = []
    try:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            fields = line.split('\t')
            if len(fields) != 4:
                raise ValueError('Expected query,target,qtmscore,qlen')
            query, _target, score_text, length_text = fields
            if query not in query_ids:
                continue
            score, length = float(score_text), int(length_text)
            if not math.isfinite(score) or not 0 <= score <= 1 or length < 1:
                raise ValueError('Invalid qTM-score or query length')
            maxima[query] = max(maxima.get(query, 0.0), score)
    except (OSError, ValueError) as exc:
        return {'status': 'error', 'error': str(exc), 'max_qtm': {}, 'coverage': {}}
    thresholds = sorted({float(value) for value in thresholds})
    coverage = {}
    for threshold in thresholds:
        key = f'{threshold:g}'
        if not query_ids:
            coverage[key] = {'status': 'unavailable', 'value': None, 'n': 0}
        else:
            coverage[key] = {'status': 'ok',
                             'value': sum(maxima.get(query, -1) >= threshold for query in query_ids) / len(query_ids),
                             'n': len(query_ids)}
    return {'status': 'ok' if maxima else 'no_hit', 'error': '',
            'max_qtm': maxima, 'coverage': coverage}


def _deduplicate(records: list[dict], mode: str) -> list[dict]:
    if mode in (None, '', 'none'):
        return records
    if mode != 'sequence_topology':
        raise ValueError('deduplicate must be none or sequence_topology')
    seen = set()
    result = []
    for row in records:
        bonds = json.dumps(row.get('bonds', []), sort_keys=True, separators=(',', ':'))
        key = (row.get('sequence', ''), row.get('topology_type', ''), bonds)
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def _run_foldseek(options: dict, reference_dir: Path, generated_db: Path,
                  hits: Path, temporary: Path) -> None:
    binary = options.get('binary', options.get('foldseek_binary', 'foldseek'))
    command = [str(binary), 'easy-search', str(reference_dir), str(generated_db), str(hits), str(temporary),
               '--format-output', 'query,target,qtmscore,qlen',
               '--alignment-type', str(options.get('alignment_type', 2)),
               '--tmscore-threshold', str(options.get('tmscore_threshold', 0.0)),
               '--max-seqs', str(options.get('max_seqs', 1000)),
               '--threads', str(options.get('threads', 4)), '--remove-tmp-files', '1']
    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                   text=True, timeout=int(options.get('timeout_seconds', 3600)))


def structural_coverage(generated: list[dict], reference: list[dict], options: dict,
                        output_dir: str) -> dict:
    """Calculate reference-to-generated peptide qTM Coverage."""
    thresholds = sorted({float(value) for value in options.get('coverage_thresholds', [0.5, 0.6, 0.7])})
    reference = _deduplicate([row for row in reference if row.get('status', 'ok') == 'ok'],
                             options.get('deduplicate', 'none'))
    generated = _deduplicate([row for row in generated if row.get('status', 'ok') == 'ok'],
                             options.get('deduplicate', 'none'))
    output = Path(output_dir).expanduser().resolve()
    reference_dir = Path(options.get('reference_cache_dir', output / 'reference_peptides'))
    reference_rows = extract_peptide_records(reference, reference_dir)
    generated_rows = extract_peptide_records(generated, output / 'generated_peptides')
    valid_reference = [row for row in reference_rows if row.get('status') == 'ok']
    valid_generated = [row for row in generated_rows if row.get('status') == 'ok']
    result = {
        'status': 'unavailable', 'error': '', 'reference_n_total': len(reference),
        'reference_n_valid': len(valid_reference), 'generated_n_total': len(generated),
        'generated_n_valid': len(valid_generated), 'coverage': {}, 'matching_qtm': None,
        'coverage_thresholds': thresholds,
    }
    if not valid_reference or not valid_generated:
        result['error'] = 'reference or generated peptide extraction produced no valid records'
        return result
    binary = options.get('binary', options.get('foldseek_binary', 'foldseek'))
    if shutil.which(str(binary)) is None and not Path(str(binary)).is_file():
        result['error'] = f'Foldseek binary not found: {binary}'
        return result
    try:
        with tempfile.TemporaryDirectory(prefix='peptide-coverage-', dir=output) as temporary_dir:
            temporary = Path(temporary_dir)
            generated_db = temporary / 'generated_db'
            subprocess.run([str(binary), 'createdb', str(output / 'generated_peptides'), str(generated_db),
                            '--threads', str(options.get('threads', 4))], check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                           timeout=int(options.get('timeout_seconds', 3600)))
            hits = temporary / 'hits.tsv'
            _run_foldseek(options, reference_dir, generated_db, hits, temporary / 'search_tmp')
            parsed = parse_coverage_hits(hits, [_query_id(row['peptide_path']) for row in valid_reference], thresholds)
        result.update(status=parsed['status'], error=parsed.get('error', ''),
                      coverage=parsed.get('coverage', {}),
                      matching_qtm=(sum(parsed['max_qtm'].values()) / len(parsed['max_qtm'])
                                   if parsed.get('max_qtm') else None),
                      n_matched=len(parsed.get('max_qtm', {})))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        result.update(status='error', error=str(exc))
    return result

