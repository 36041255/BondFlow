import csv
from pathlib import Path

import pytest
import yaml


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config" / "benchmark"


def test_production_and_smoke_benchmarks_relax_before_energy_scoring():
    production = yaml.safe_load((CONFIG_DIR / "cyclic_peptide.yaml").read_text())
    smoke = yaml.safe_load((CONFIG_DIR / "cyclic_peptide_smoke.yaml").read_text())

    assert production["metrics"]["energy"]["relax"] is True
    assert smoke["metrics"]["energy"]["relax"] is True


def test_energy_uses_open_candidate_when_planned_disulfide_is_absent(tmp_path, monkeypatch):
    from BondFlow.experiment.analysis import evaluate_benchmark_designs as evaluator

    fake_pdb = tmp_path / 'design.pdb'
    fake_pdb.write_text('END\n')
    bond = {'res1': 1, 'atom1': 'SG', 'res2': 4, 'atom2': 'SG', 'type': 'disulfide'}
    record = dict(structure_path=str(fake_pdb), peptide_chain='A', bonds=[bond],
                  topology_status='known', structure_stage='closure_failed_candidate')
    monkeypatch.setattr(evaluator, '_pick_ligand_chain', lambda *args, **kwargs: ('A', 4))
    monkeypatch.setattr(evaluator, '_valid_energy_bonds', lambda *args: [])
    monkeypatch.setattr(evaluator, '_manifest_bonds_csv', lambda row, path: row['bonds'])

    def score(**kwargs):
        assert kwargs['bonds_path'] == []
        return -3.5, ''

    monkeypatch.setattr(evaluator, '_compute_binding_energy_for_ligand_chain', score)
    result = evaluator._score_design_energy(dict(design_path=str(fake_pdb), eval_source='cp_composer',
                                                 energy_relax=True, design_record=record,
                                                 tmp_dir=str(tmp_path), link_csv='link.csv'))
    assert result == (-3.5, '', 'open_candidate')
    assert record['bonds'] == [bond]


def test_benchmark_reports_improvement_from_paired_interface_scores(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval import run_benchmark
    from BondFlow.experiment.model_eval.benchmark_structures import write_jsonl

    model_dir = tmp_path / "toy" / "bondflow"
    model_dir.mkdir(parents=True)
    legacy = model_dir / "legacy.csv"
    designs = [
        {"design_id": f"d{i}", "target_id": "target", "status": "ok",
         "structure_path": str(model_dir / f"d{i}.pdb")}
        for i in range(5)
    ]
    scores = [(-12.0, -8.0), (-7.0, -8.0), (-8.0, -8.0), (-20.0, ""), (-40.0, "nan")]
    with legacy.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Design_Path", "Binding_Energy_dG", "Benchmark_Binding_Energy_dG"])
        writer.writerows((d["structure_path"], score, ref) for d, (score, ref) in zip(designs, scores))
    monkeypatch.setattr(run_benchmark, "run_existing", lambda *args: legacy)
    config = {
        "run": {"datasets": ["toy"], "models": ["bondflow"]},
        "metrics": {"existing": [], "energy": {"relax": True},
                    "novelty": False, "self_consistency": False, "complex_self_consistency": False},
    }

    rows, errors = run_benchmark.evaluate(designs, {}, "bondflow", config, model_dir, {})
    assert errors == []
    assert [row["Binding_Energy_Improvement_vs_Ref"] for row in rows] == [4.0, -1.0, 0.0, None, None]

    # Older design_metrics.jsonl files still contain the two input scores.
    for row in rows:
        del row["Binding_Energy_Improvement_vs_Ref"]
    write_jsonl(model_dir / "design_metrics.jsonl", rows)
    run_benchmark.aggregate(tmp_path, config)
    with (tmp_path / "run_summary.csv").open(newline="") as handle:
        summary = next(csv.DictReader(handle))
    assert float(summary["Binding_Energy_Improvement_vs_Ref"]) == 1.0
    assert int(summary["Binding_Energy_Improvement_vs_Ref_n_valid"]) == 3
    assert float(summary["Binding_Energy_Better_Than_Ref_Rate"]) == pytest.approx(1 / 3)
