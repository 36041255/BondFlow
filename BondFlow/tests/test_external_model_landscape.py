"""Contracts for adding other cyclic-peptide model outputs to the landscape."""
import numpy as np


def test_external_source_styles_have_stable_labels_markers_and_distinct_colors():
    from BondFlow.experiment.analysis.peptide_landscape.external_model_landscape import SOURCE_STYLES

    assert set(SOURCE_STYLES) == {'natural', 'bondflow', 'apcyc', 'rfpeptide'}
    assert SOURCE_STYLES['apcyc']['label'] == 'APCyc'
    assert SOURCE_STYLES['rfpeptide']['label'] == 'RFpeptide'
    assert len({style['marker'] for style in SOURCE_STYLES.values()}) == 4
    assert len({style['color'] for style in SOURCE_STYLES.values()}) == 4


def test_map_eligibility_keeps_unknown_topology_but_requires_complete_ca():
    from BondFlow.experiment.analysis.peptide_landscape.external_model_landscape import map_eligible

    base = {'status': 'ok', 'coordinates_n': 8, 'length': 8,
            '_shape_feature': np.ones(133), 'sequence': 'A' * 8}
    assert map_eligible(base)
    assert map_eligible({**base, 'topology_status': 'unknown'})
    assert not map_eligible({**base, 'coordinates_n': 7})
    assert not map_eligible({**base, '_shape_feature': np.full(133, np.nan)})
    assert not map_eligible({**base, 'status': 'failed'})


def test_model_records_keep_declared_topology_and_quality_flags():
    from BondFlow.experiment.analysis.peptide_landscape.external_model_landscape import normalize_external_record

    raw = {'id': 'x', 'source': 'bondflow', 'model_id': 'rfdiffusion_mpnn',
           'topology_status': 'unknown', 'backbone_valid': False, 'valid': False,
           'coordinates_n': 8, 'length': 8, '_shape_feature': np.ones(133)}
    normalized = normalize_external_record(raw, 'rfpeptide')
    assert normalized['source'] == 'rfpeptide'
    assert normalized['model_id'] == 'rfdiffusion_mpnn'
    assert normalized['topology_status'] == 'unknown'
    assert normalized['chemically_valid'] is False
    assert normalized['map_eligible'] is True
