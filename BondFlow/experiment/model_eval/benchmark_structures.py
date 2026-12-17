"""Normalize legacy design folders and explicit manifests without losing peptide identity."""
import csv
import json
import math
from pathlib import Path
import re
import os
from functools import lru_cache

from Bio import PDB
from Bio.Data.PDBData import protein_letters_3to1_extended

STRUCT_EXTS = {'.pdb', '.cif', '.mmcif'}
ID_KEYS = ['dataset_id', 'model_id', 'target_id', 'design_id']
CYCLIC_BOND_TYPES = {'disulfide', 'head_tail', 'isopeptide', 'lactone'}

_LINK_CSV = Path(__file__).resolve().parents[2] / 'config' / 'link.csv'
_DEFAULT_GEOMETRY_TOLERANCES = {
    'angle': 20.0,
    'dihedral': 30.0,
}


@lru_cache(maxsize=1)
def _geometry_rules():
    """Load distance/angle/dihedral rules used for geometry-only inference."""
    rules = []
    try:
        with _LINK_CSV.open(newline='') as handle:
            for row in csv.DictReader(handle):
                try:
                    distance = float(row['avg_distance'])
                except (KeyError, TypeError, ValueError):
                    continue

                def number(key, default=None):
                    try:
                        value = row.get(key)
                        return float(value) if value not in (None, '') else default
                    except (TypeError, ValueError):
                        return default

                def text(key):
                    value = (row.get(key) or '').strip().upper()
                    return value or None

                rules.append({
                    'res1': text('res1') or 'ALL',
                    'res2': text('res2') or 'ALL',
                    'atom1': text('atom1'),
                    'atom2': text('atom2'),
                    'distance': distance,
                    'angle_i': number('angle_i_ref_deg'),
                    'angle_i_anchor': text('angle_i_anchor'),
                    'angle_j': number('angle_j_ref_deg'),
                    'angle_j_anchor': text('angle_j_anchor'),
                    'dihedral_1': number('dihedral_1_ref_deg'),
                    'dihedral_1_anchor_i': text('dihedral_1_anchor_i'),
                    'dihedral_1_anchor_j': text('dihedral_1_anchor_j'),
                    'dihedral_1_planar': (row.get('dihedral_1_planar') or '').strip().upper() == 'TRUE',
                    'dihedral_2': number('dihedral_2_ref_deg'),
                    'dihedral_2_anchor_i': text('dihedral_2_anchor_i'),
                    'dihedral_2_anchor_j': text('dihedral_2_anchor_j'),
                    'dihedral_2_planar': (row.get('dihedral_2_planar') or '').strip().upper() == 'TRUE',
                    'angle_tol': number('angle_tol_deg', _DEFAULT_GEOMETRY_TOLERANCES['angle']),
                    'dihedral_tol': number('dihedral_tol_deg', _DEFAULT_GEOMETRY_TOLERANCES['dihedral']),
                })
    except OSError:
        return []
    return rules


def _geometry_rule(res1, atom1, res2, atom2):
    """Return the most specific link rule in the requested endpoint order."""
    candidates = []
    for rule in _geometry_rules():
        direct = (rule['atom1'] == atom1 and rule['atom2'] == atom2
                  and rule['res1'] in {'ALL', res1}
                  and rule['res2'] in {'ALL', res2})
        reverse = (rule['atom1'] == atom2 and rule['atom2'] == atom1
                   and rule['res1'] in {'ALL', res2}
                   and rule['res2'] in {'ALL', res1})
        if not direct and not reverse:
            continue
        oriented = dict(rule)
        if reverse:
            oriented['angle_i'], oriented['angle_j'] = rule['angle_j'], rule['angle_i']
            oriented['angle_i_anchor'], oriented['angle_j_anchor'] = (
                rule['angle_j_anchor'], rule['angle_i_anchor'])
            oriented['dihedral_1_anchor_i'], oriented['dihedral_1_anchor_j'] = (
                rule['dihedral_1_anchor_j'], rule['dihedral_1_anchor_i'])
            oriented['dihedral_2_anchor_i'], oriented['dihedral_2_anchor_j'] = (
                rule['dihedral_2_anchor_j'], rule['dihedral_2_anchor_i'])
        specificity = sum(value != 'ALL' for value in (rule['res1'], rule['res2']))
        candidates.append((specificity, oriented))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _coord(residue, atom_name):
    try:
        atom = residue[atom_name]
    except KeyError:
        return None
    return tuple(float(value) for value in atom.coord[:3])


def _distance(first, second):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(first, second)))


def _angle(first, vertex, third):
    left = tuple(a - b for a, b in zip(first, vertex))
    right = tuple(a - b for a, b in zip(third, vertex))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm < 1e-8 or right_norm < 1e-8:
        return None
    cosine = sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _dihedral(first, second, third, fourth):
    def subtract(left, right):
        return tuple(a - b for a, b in zip(left, right))

    def cross(left, right):
        return (left[1] * right[2] - left[2] * right[1],
                left[2] * right[0] - left[0] * right[2],
                left[0] * right[1] - left[1] * right[0])

    def dot(left, right):
        return sum(a * b for a, b in zip(left, right))

    def norm(vector):
        return math.sqrt(dot(vector, vector))

    b1 = tuple(-value for value in subtract(second, first))
    b2 = subtract(third, second)
    b3 = subtract(fourth, third)
    b2_norm = norm(b2)
    if b2_norm < 1e-8:
        return None
    n1 = cross(b1, b2)
    n2 = cross(b2, b3)
    m1 = cross(n1, tuple(value / b2_norm for value in b2))
    return math.degrees(math.atan2(dot(m1, n2), dot(n1, n2)))


def _periodic_difference(value, reference, planar):
    period = 180.0 if planar else 360.0
    difference = abs(value - reference) % period
    return min(difference, period - difference)


def _passes_geometry(res1, atom1, res2, atom2):
    """Require distance, endpoint angles and both configured dihedrals."""
    rule = _geometry_rule(res1.resname.upper(), atom1, res2.resname.upper(), atom2)
    if rule is None:
        return False
    first = _coord(res1, atom1)
    second = _coord(res2, atom2)
    if first is None or second is None:
        return False
    # Keep the historical distance bands while adding the chemical geometry.
    observed_distance = _distance(first, second)
    if {atom1, atom2} == {'N', 'C'}:
        distance_ok = 1.1 <= observed_distance <= 1.8
    elif atom1 == atom2 == 'SG':
        distance_ok = 1.7 <= observed_distance <= 2.5
    else:
        distance_ok = abs(observed_distance - rule['distance']) <= 0.35
    if not distance_ok:
        return False
    for endpoint, anchor_name, reference, angle in (
        (res1, rule['angle_i_anchor'], rule['angle_i'], lambda anchor: _angle(anchor, first, second)),
        (res2, rule['angle_j_anchor'], rule['angle_j'], lambda anchor: _angle(first, second, anchor)),
    ):
        if reference is None or not anchor_name:
            return False
        anchor = _coord(endpoint, anchor_name)
        if anchor is None:
            return False
        value = angle(anchor)
        if value is None or abs(value - reference) > rule['angle_tol']:
            return False
    for reference, anchor_i, anchor_j, planar in (
        (rule['dihedral_1'], rule['dihedral_1_anchor_i'], rule['dihedral_1_anchor_j'], rule['dihedral_1_planar']),
        (rule['dihedral_2'], rule['dihedral_2_anchor_i'], rule['dihedral_2_anchor_j'], rule['dihedral_2_planar']),
    ):
        if reference is None or not anchor_i or not anchor_j:
            return False
        first_anchor = _coord(res1, anchor_i)
        second_anchor = _coord(res2, anchor_j)
        if first_anchor is None or second_anchor is None:
            return False
        value = _dihedral(first_anchor, first, second, second_anchor)
        if value is None or _periodic_difference(value, reference, planar) > rule['dihedral_tol']:
            return False
    return True


def load_structure(path):
    path = Path(path)
    parser = PDB.MMCIFParser(QUIET=True) if path.suffix.lower() != '.pdb' else PDB.PDBParser(QUIET=True)
    return parser.get_structure(path.stem, str(path))


def classify_bond(i, a, j, b, n):
    if a == b == 'SG':
        return 'disulfide'
    if {(i, a), (j, b)} == {(1, 'N'), (n, 'C')}:
        return 'head_tail'
    if 'NZ' in (a, b) and ('CG' in (a, b) or 'CD' in (a, b)):
        return 'isopeptide'
    if {a, b} in ({'C', 'OG'}, {'C', 'OG1'},
                  {'CG', 'OG'}, {'CG', 'OG1'},
                  {'CD', 'OG'}, {'CD', 'OG1'}):
        return 'lactone'
    return 'other'


def topology_type(record):
    """Classify the realized output chemistry when closure results are present."""
    if record.get('status', 'ok') != 'ok':
        return 'unknown'
    if 'realized_bonds' in record:
        if record.get('realized_topology_status') not in {'known', 'known_empty'}:
            return 'unknown'
        bonds = record.get('realized_bonds')
    else:
        if record.get('topology_status') != 'known':
            return 'unknown'
        bonds = record.get('bonds')
    if not isinstance(bonds, list):
        return 'unknown'
    if not bonds:
        return 'linear'
    types = sorted({classify_bond(b['res1'], b['atom1'], b['res2'], b['atom2'],
                                  len(record.get('sequence', ''))) for b in bonds})
    return '+'.join(types)


def _recognized_cyclic_bonds(bonds, sequence):
    return [bond for bond in bonds
            if classify_bond(bond['res1'], bond['atom1'], bond['res2'], bond['atom2'],
                             len(sequence)) in CYCLIC_BOND_TYPES]


def bonds_sidecar(path):
    p = Path(path)
    stem = p.stem
    candidates = [p.with_suffix('.topology.json'), p.with_suffix('.txt'),
                  p.with_name(stem + '_bonds.txt'), p.with_name('bonds_' + stem + '.txt')]
    if stem.startswith('partial_'):
        candidates.append(p.with_name('bonds_' + stem.removeprefix('partial_') + '.txt'))
    for pattern in ('final_refined_structure_', 'final_structure_', 'refined_structure_', 'structure_'):
        if stem.startswith(pattern):
            candidates.append(p.with_name('bonds_' + stem[len(pattern):] + '.txt'))
    return next((p for p in candidates if p.is_file()), None)


def validate_bonds(bonds, sequence):
    if not isinstance(bonds, list):
        raise ValueError('Topology bonds must be a list')
    seen = set()
    for bond in bonds:
        if not isinstance(bond, dict):
            raise ValueError('Invalid topology bond')
        endpoints = []
        for suffix in ('1', '2'):
            pos, atom = bond.get('res' + suffix), bond.get('atom' + suffix)
            if type(pos) is not int or not 1 <= pos <= len(sequence):
                raise ValueError('Topology bond position out of range')
            if not isinstance(atom, str) or not re.fullmatch('[A-Z0-9]+', atom):
                raise ValueError('Invalid topology bond atom')
            endpoints.append((pos, atom))
        key = frozenset(endpoints)
        if len(key) != 2 or key in seen:
            raise ValueError('Duplicate or self topology bond')
        seen.add(key)
    return bonds


def read_peptide(path, chain_id=None):
    path = Path(path)
    structure = load_structure(path)
    chains = {c.id: [r for r in c if PDB.is_aa(r, standard=False)] for c in structure[0]}
    chains = {c: rr for c, rr in chains.items() if rr}
    if chain_id is None:
        if not chains:
            raise ValueError(f'No peptide chains in {path}')
        chain_id = min(chains, key=lambda c: len(chains[c]))
        selection = 'shortest_chain'
    else:
        selection = 'explicit'
    if chain_id not in chains:
        raise ValueError(f'Peptide chain {chain_id} missing in {path}')
    residues = chains[chain_id]
    seq = ''.join(protein_letters_3to1_extended.get(r.resname, 'X') for r in residues)
    author = {str(r.id[1]) + r.id[2].strip(): i for i, r in enumerate(residues, 1)}
    bonds, sources = [], []
    def add(i, a, j, b, source):
        i, j = int(i), int(j)
        if i == j or (abs(i-j) == 1 and {a, b} == {'N', 'C'}):
            return
        bond = {'res1': i, 'atom1': a, 'res2': j, 'atom2': b,
                'type': classify_bond(i, a, j, b, len(residues))}
        key = frozenset(((i, a), (j, b)))
        if not any(frozenset(((v['res1'], v['atom1']), (v['res2'], v['atom2']))) == key for v in bonds):
            bonds.append(bond)
            sources.append(source)
    sidecar = bonds_sidecar(path)
    known = False
    if sidecar:
        if sidecar.suffix == '.json':
            topo = json.loads(sidecar.read_text())
            bonds = topo['bonds']
            sources = ['sidecar']
            known = True
        else:
            with sidecar.open() as handle:
                reader = csv.DictReader(handle)
                if not {'res1_chain', 'res2_chain', 'res1_idx', 'res2_idx', 'atom1_name', 'atom2_name'}.issubset(reader.fieldnames or []):
                    raise ValueError(f'Unrecognized bond CSV schema: {sidecar}')
                rows = list(reader)
            known = True
            for row in rows:
                if row.get('res1_chain') != chain_id or row.get('res2_chain') != chain_id:
                    continue
                try:
                    add(author[row['res1_idx']], row['atom1_name'], author[row['res2_idx']], row['atom2_name'], 'bond_csv')
                except KeyError as exc:
                    raise ValueError(f'Unmapped bond sidecar endpoint: {row}') from exc
    if path.suffix.lower() == '.pdb':
        atoms = {a.serial_number: (i, a.name) for i, r in enumerate(residues, 1) for a in r}
        for line in path.read_text().splitlines():
            if line.startswith('CONECT'):
                ids = [int(line[k:k+5]) for k in range(6, len(line), 5) if line[k:k+5].strip()]
                for dst in ids[1:]:
                    if ids[0] in atoms and dst in atoms:
                        add(*atoms[ids[0]], *atoms[dst], 'CONECT')
            if line.startswith('LINK') and line[21:22] == chain_id and line[51:52] == chain_id:
                p1, p2 = line[22:27].strip(), line[52:57].strip()
                if p1 in author and p2 in author:
                    add(author[p1], line[12:16].strip(), author[p2], line[42:46].strip(), 'LINK')
            if line.startswith('SSBOND') and line[15:16] == chain_id and line[29:30] == chain_id:
                p1, p2 = line[17:22].strip(), line[31:36].strip()
                if p1 in author and p2 in author:
                    add(author[p1], 'SG', author[p2], 'SG', 'SSBOND')
    # An explicit sidecar is authoritative. Geometry-only inference is used
    # only when no topology metadata exists, and requires all configured
    # distance, angle and dihedral checks.
    if not sidecar:
        if (len(residues) > 1 and 'N' in residues[0] and 'C' in residues[-1]
                and _passes_geometry(residues[0], 'N', residues[-1], 'C')):
            add(1, 'N', len(residues), 'C', 'geometry')
        for i, r in enumerate(residues, 1):
            for j in range(i + 1, len(residues) + 1):
                s = residues[j - 1]
                if (r.resname == s.resname == 'CYS' and 'SG' in r and 'SG' in s
                        and _passes_geometry(r, 'SG', s, 'SG')):
                    add(i, 'SG', j, 'SG', 'geometry')
    validate_bonds(bonds, seq)
    return {'peptide_chain': chain_id, 'sequence': seq, 'bonds': bonds,
            'topology_status': 'known' if known or bonds else 'unknown',
            'chain_selection': selection, 'topology_source': ','.join(sorted(set(sources))),
            'bonds_path': str(sidecar) if sidecar else ''}


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows))
    tmp.replace(path)


def import_designs(dataset_id, model_id, dataset, model, output_dir):
    output_dir = Path(output_dir)
    source = dataset.get('design_roots', {}).get(model_id, {'root': str(output_dir / 'designs')})
    if isinstance(source, str):
        source = {'root': source}
    rows = []
    if source.get('manifest'):
        manifest = Path(source['manifest'])
        rows = read_jsonl(manifest)
        for row in rows:
            if row.get('structure_path'):
                row['structure_path'] = str((manifest.parent / row['structure_path']).resolve())
    else:
        root = Path(source.get('root', output_dir / 'designs'))
        targets = {p.stem for p in Path(dataset['benchmark_dir']).iterdir() if p.suffix.lower() in STRUCT_EXTS}
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in STRUCT_EXTS:
                continue
            rel = path.relative_to(root)
            if model.get('design_subdir') and model['design_subdir'] not in rel.parts:
                continue
            target = next((t for t in targets if t in rel.parts[:-1]), None)
            if target is None:
                hits = [t for t in targets if path.stem.startswith(t + '_') or path.stem == t]
                if len(hits) != 1:
                    continue
                target = hits[0]
            rows.append({'target_id': target, 'design_id': '__'.join(rel.with_suffix('').parts[1:]) or path.stem,
                         'structure_path': str(path.resolve())})
    result, seen = [], set()
    for item in rows:
        row = dict(item)
        row.update(dataset_id=dataset_id, model_id=model_id)
        row.setdefault('design_id', Path(row.get('structure_path', 'missing')).stem)
        target = row.get('target_id')
        if not target:
            raise ValueError('Manifest row needs target_id')
        if dataset.get('targets') and target not in dataset['targets']:
            continue
        key = tuple(row[k] for k in ID_KEYS)
        if key in seen:
            raise ValueError(f'Duplicate design ID: {key}')
        seen.add(key)
        if any(not re.fullmatch(r'[A-Za-z0-9_.-]+', str(v)) or str(v) in {'.', '..'} for v in key):
            raise ValueError(f'Unsafe design identifier: {key}')
        bench = next((p for p in Path(dataset['benchmark_dir']).glob(target + '.*') if p.suffix.lower() in STRUCT_EXTS), None)
        row.setdefault('benchmark_path', str(bench.resolve()) if bench else '')
        row.setdefault('status', 'ok')
        row.setdefault('error', '')
        row.setdefault('seed', None)
        if row['status'] == 'ok':
            try:
                chain = (row.get('peptide_chain') or dataset.get('cases', {}).get(target, {}).get('design_peptide_chain')
                         or model.get('peptide_chain'))
                info = read_peptide(row['structure_path'], chain)
                if 'bonds' in row:
                    validate_bonds(row['bonds'], info['sequence'])
                    info.update(bonds=row['bonds'], topology_status=row.get('topology_status', 'known'), topology_source='manifest')
                if model_id == 'bondflow':
                    info['bonds'] = _recognized_cyclic_bonds(info.get('bonds', []), info['sequence'])
                if row.get('sequence') and row['sequence'] != info['sequence']:
                    raise ValueError('Manifest sequence does not match structure')
                row.update(info)
            except Exception as exc:
                row.update(status='failed', error=str(exc))
        row['topology_type'] = topology_type(row)
        result.append(row)
    return result
