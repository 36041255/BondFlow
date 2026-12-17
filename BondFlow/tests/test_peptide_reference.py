import json
from pathlib import Path

from Bio.PDB import Atom, Chain, Model, MMCIFIO, Residue, Structure


def mod():
    from BondFlow.experiment.model_eval import peptide_reference
    return peptide_reference


def write_mmcif(path: Path, chains=('A', 'B')):
    structure = Structure.Structure('toy')
    model = Model.Model(0)
    structure.add(model)
    serial = 1
    for chain_id in chains:
        chain = Chain.Chain(chain_id)
        residue = Residue.Residue((' ', 1, ' '), 'ALA', ' ')
        for atom_name, coord in [('N', (0.0, 0.0, 0.0)), ('CA', (1.0, 0.0, 0.0)),
                                 ('C', (2.0, 0.0, 0.0))]:
            residue.add(Atom.Atom(atom_name, coord, 1.0, 1.0, ' ', atom_name, serial, element=atom_name[0]))
            serial += 1
        chain.add(residue)
        model.add(chain)
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(str(path))


def test_manifest_resolves_relative_structure_and_chain(tmp_path):
    m = mod()
    structures = tmp_path / 'structures'
    structures.mkdir()
    write_mmcif(structures / 'toy.cif')
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(json.dumps({
        'id': 'toy:A', 'pdb_id': 'TOY', 'structure_path': 'structures/toy.cif',
        'chain_id': 'A', 'sequence': 'A', 'bonds': [], 'topology_status': 'known',
        'topology_type': 'linear', 'valid': True,
    }) + '\n')
    rows = m.load_reference_manifest(str(manifest))
    assert rows[0]['peptide_chain'] == 'A'
    assert Path(rows[0]['structure_path']).resolve() == (structures / 'toy.cif').resolve()
    assert rows[0]['topology_type'] == 'linear'


def test_extracts_each_manifest_chain_from_shared_mmcif(tmp_path):
    m = mod()
    source = tmp_path / 'toy.cif'
    write_mmcif(source, chains=('A', 'B'))
    rows = [
        {'id': 'toy:A', 'structure_path': str(source), 'peptide_chain': 'A',
         'sequence': 'A', 'bonds': [], 'topology_status': 'known', 'topology_type': 'linear'},
        {'id': 'toy:B', 'structure_path': str(source), 'peptide_chain': 'B',
         'sequence': 'A', 'bonds': [], 'topology_status': 'known', 'topology_type': 'linear'},
    ]
    extracted = m.extract_peptide_records(rows, str(tmp_path / 'out'))
    assert [row['status'] for row in extracted] == ['ok', 'ok']
    assert len({row['peptide_path'] for row in extracted}) == 2
    assert all(Path(row['peptide_path']).is_file() for row in extracted)


def test_parse_reference_to_generated_qtm_coverage(tmp_path):
    m = mod()
    hits = tmp_path / 'hits.tsv'
    hits.write_text('ref_a\tgen_0\t0.80\t8\nref_b\tgen_0\t0.40\t8\nref_b\tgen_1\t0.70\t8\n')
    result = m.parse_coverage_hits(str(hits), ['ref_a', 'ref_b'], [0.5, 0.7])
    assert result['status'] == 'ok'
    assert result['max_qtm'] == {'ref_a': 0.8, 'ref_b': 0.7}
    assert result['coverage']['0.5']['value'] == 1.0
    assert result['coverage']['0.7']['value'] == 1.0


def test_structural_coverage_runs_reference_to_generated_search(tmp_path, monkeypatch):
    m = mod()
    source = tmp_path / 'toy.pdb'
    source.write_text(
        'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 80.00           N\n'
        'ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00 80.00           C\n'
        'ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00 80.00           C\n'
        'END\n'
    )
    refs = [{'id': 'ref:A', 'structure_path': str(source), 'peptide_chain': 'A',
             'sequence': 'A', 'status': 'ok'}]
    generated = [{'id': 'gen:0', 'structure_path': str(source), 'peptide_chain': 'A',
                  'sequence': 'A', 'status': 'ok'}]

    def fake_run(command, **kwargs):
        if command[1] == 'easy-search':
            Path(command[4]).write_text('ref_A\tgen_0\t0.75\t1\n')
        return type('Completed', (), {'returncode': 0, 'stdout': '', 'stderr': ''})()

    monkeypatch.setattr(m.subprocess, 'run', fake_run)
    result = m.structural_coverage(
        generated, refs, {'binary': '/bin/true', 'coverage_thresholds': [0.7]}, str(tmp_path / 'coverage'))
    assert result['status'] == 'ok'
    assert result['coverage']['0.7']['value'] == 1.0
    assert result['matching_qtm'] == 0.75

