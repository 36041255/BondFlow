"""Protect source replacement and declared-bond validity during library import."""
import csv

import numpy as np
import pytest


def _write_design(tmp_path, *, long_bond=False, sidecar=True):
    import gemmi

    structure = gemmi.Structure()
    model = gemmi.Model('1')
    chain = gemmi.Chain('A')
    for i, name in enumerate(('CYS', 'ALA', 'GLY', 'CYS')):
        residue = gemmi.Residue()
        residue.name = name
        residue.seqid = gemmi.SeqId(i + 1, ' ')
        for atom_name, xyz in (
            ('N', (4.0 * i, 0, 0)), ('CA', (4.0 * i + 1.3, 1, i % 2)),
            ('C', (4.0 * i + 2.7, 0, 0)), ('O', (4.0 * i + 2.7, 1, 0)),
        ):
            atom = gemmi.Atom()
            atom.name = atom_name
            atom.element = gemmi.Element(atom_name[0])
            atom.pos = gemmi.Position(*xyz)
            residue.add_atom(atom)
        if name == 'CYS':
            atom = gemmi.Atom()
            atom.name = 'SG'
            atom.element = gemmi.Element('S')
            atom.pos = gemmi.Position(0 if i == 0 else (4.0 if long_bond else 2.05), 5, 0)
            residue.add_atom(atom)
        chain.add_residue(residue)
    model.add_chain(chain)
    structure.add_model(model)
    pdb = tmp_path / 'final_refined_structure_0.pdb'
    structure.write_pdb(str(pdb))
    if sidecar:
        with (tmp_path / ('bonds_' + pdb.stem + '.txt')).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                'res1_chain', 'res1_idx', 'res1_type', 'atom1_name',
                'res2_chain', 'res2_idx', 'res2_type', 'atom2_name', 'is_valid'])
            writer.writeheader()
            writer.writerow(dict(res1_chain='A', res1_idx=1, res1_type='CYS', atom1_name='SG',
                                 res2_chain='A', res2_idx=4, res2_type='CYS', atom2_name='SG',
                                 is_valid=int(not long_bond)))
    return pdb


def test_declared_failed_bond_is_retained_and_rejected_even_without_link(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.replace_bondflow_library import import_refined_design

    path = _write_design(tmp_path, long_bond=True)
    record = import_refined_design(path, 'replacement', 'A')
    assert len(record['bonds']) == 1
    assert record['bonds'][0]['type'] == 'disulfide'
    assert record['upstream_all_bonds_valid'] is False
    assert record['backbone_valid'] is True
    assert record['valid'] is False
    assert 'bond_distance' in record['rejection_reasons']


def test_valid_import_retains_provenance_and_new_library_namespace(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.replace_bondflow_library import import_refined_design

    record = import_refined_design(_write_design(tmp_path), 'replacement', 'A')
    assert record['valid'] is True
    assert record['id'] == 'bondflow:replacement__final_refined_structure_0'
    assert record['sequence'] == 'CAGC'
    assert record['coordinates_n'] == 4
    assert record['n_declared_bonds'] == 1
    assert len(record['structure_sha256']) == 64
    assert len(record['bonds_sha256']) == 64
    assert record['rejection_reasons'] == []


def test_missing_sidecar_cannot_be_silently_treated_as_linear(tmp_path):
    from BondFlow.experiment.analysis.peptide_landscape.replace_bondflow_library import import_refined_design

    with pytest.raises(ValueError, match='[Ss]idecar'):
        import_refined_design(_write_design(tmp_path, sidecar=False), 'replacement', 'A')


def test_new_cohort_excludes_old_generated_rows_and_preserves_natural_feature_alignment():
    from BondFlow.experiment.analysis.peptide_landscape.replace_bondflow_library import replacement_cohort

    old = [{'id': 'p0', 'source': 'natural'}, {'id': 'old', 'source': 'bondflow'},
           {'id': 'p1', 'source': 'natural'}]
    topology = np.arange(3 * 209).reshape(3, 209)
    shape = np.arange(3 * 133).reshape(3, 133)
    new = {'id': 'new', 'source': 'bondflow', 'valid': True, 'length': 4,
           'sequence': 'CAGC', 'bonds': [], 'topology_type': 'linear',
           '_shape_feature': np.full(133, 7.)}
    failed = {**new, 'id': 'failed', 'valid': False}
    records, pooled_topology, pooled_shape = replacement_cohort(old, topology, shape, [new, failed])
    assert [r['id'] for r in records] == ['p0', 'p1', 'new']
    np.testing.assert_array_equal(pooled_topology[:2], topology[[0, 2]])
    np.testing.assert_array_equal(pooled_shape[:2], shape[[0, 2]])
    np.testing.assert_array_equal(pooled_shape[2], new['_shape_feature'])
