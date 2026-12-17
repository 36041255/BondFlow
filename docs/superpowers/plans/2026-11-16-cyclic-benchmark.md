# Cyclic Benchmark Implementation Plan

> **For agentic workers:** Use subagent-driven-development or executing-plans to implement the tasks below. The user approved implementation on 2026-11-16; execute without further design approvals.

**Goal:** Integrate existing model scripts, APCyc, CP-Composer, Novelty and HighFold4 refolding into one YAML and one command.

**Architecture:** A small orchestrator calls existing model runners and uses a JSONL manifest to connect generation, legacy metrics, Foldseek and HighFold4. External code, environments and weights stay outside Git under external or configured Conda prefixes.

**Tech Stack:** Python 3.10+, PyYAML, NumPy, Biopython, pandas, pytest, Conda, Foldseek and the upstream model programs.

## Global Constraints

- Preserve all pre-existing workspace edits and root planning files.
- Relative configuration paths resolve against the repository root.
- IDs are dataset_id, model_id, target_id, design_id.
- Novelty uses peptide-chain qtmscore from easy-multimersearch; never complexqtmscore.
- scRMSD is CA-only Kabsch in Angstroms; refolding gets sequence and bonds, never target coordinates or templates.
- Unsupported topology and failed/no-hit search produce statuses and null metrics.
- Source/weight provenance and input/config hashes govern cache reuse.
- Keep model runners individually callable and integrate the existing evaluator.
- Work on codex/cyclic-benchmark-integration in the requested checkout; external assets go to /home/xjt/BondFlow/external.

## Files and Interfaces

- run_benchmark.py: CLI and generate/evaluate/aggregate stages.
- benchmark_config.py: load_config(path, repo_root) -> resolved dict; reject invalid model/stage/metric names.
- benchmark_structures.py: import_designs(dataset_id, model_id, dataset, model, output_dir) -> list[dict]; extract explicit peptide chain/sequence/bonds.
- benchmark_metrics.py: search_novelty(record, config, output_dir) -> dict; aggregate results and execute legacy evaluator.
- benchmark_models.py: run_model(model_id, dataset, config, output_dir, dry_run=False) -> outputs/manifest records.
- highfold4.py: refold_design(record, config, output_dir, gpu='0') -> metric dict, make_input(record) -> AF3 JSON, ca_rmsd(generated,predicted) -> float.
- setup_benchmark.py and setup_highfold4.py: reproducible official assets and environment preparation; no silent access bypass.
- BondFlow/config/benchmark/cyclic_peptide.yaml: runnable local settings and comments.
- Existing evaluate_benchmark_designs.py: remove FuncBind and support explicit design manifest/chain metadata.
- Existing model shell runners: fix relocated script paths and expose overrides to orchestrator.
- BondFlow/tests/test_benchmark_*.py and test_highfold4_benchmark.py: scientific and workflow tests.
- docs/benchmark.md: Chinese usage, setup, rerun and output interpretation.

Manifest contract: structure_path, benchmark_path, peptide_chain, sequence, bonds (list of {res1,atom1,res2,atom2,type}, 1-based peptide-local positions), topology_status, status, error, seed plus the four IDs. Unknown topology is never inferred as linear merely because metadata is missing.

## Task 1: Configuration, Manifest and Entry Point

- [x] Write tests that parse two datasets, reject unknown models/duplicate IDs, resolve relative paths, and import a non-shortest explicit peptide chain.
- [x] Run `python -m pytest BondFlow/tests/test_benchmark_workflow.py -q`; confirm missing-module failures before implementation.
- [x] Implement configuration validation, import from manifest/output directory and stable ID joining. Use explicit chain metadata before the legacy shortest-chain fallback; preserve source and topology provenance.
- [x] Add CLI entry point accepting `--config`, `--stage`, `--dry-run`, `--output-root`. Stage selection controls which dependencies are required.
- [x] Verify tests and a CLI dry run; update progress.

Example behavior to test:
```python
config = load_config(yaml_path, repo_root=tmp_path)
assert config['datasets']['toy']['benchmark_dir'] == str(tmp_path / 'inputs')
```

## Task 2: Novelty and Existing Evaluation Integration

- [x] Write tests with peptide qTM 0.2/0.6, receptor qTM 1.0 and complex qTM 0.99; expect maximum peptide qTM 0.6 and novelty 0.4. Test no-hit and malformed-chain results separately.
- [x] Implement Foldseek command construction and strict query-chain mapping using controlled query names. Preserve complete complexes, pass custom format fields and record database/search settings.
- [x] Remove FuncBind-only helpers, CLI flags and ligand-grafting logic from evaluate_benchmark_designs.py. Add cp_composer and other existing baseline sources and explicit peptide chain metadata from manifest.
- [x] Join legacy tables by resolved design path and stable IDs. Aggregate per-design novelty with valid counts and separate training database output.
- [x] Run `python -m pytest BondFlow/tests/test_benchmark_metrics.py BondFlow/tests/test_apcyc_benchmark_runner.py -q` and a real tiny Foldseek database smoke test.

## Task 3: HighFold4 Adapter and Deployment

- [x] Write failure tests for monomer-only AF3 JSON with bondedAtomPairs, CA-only rigid-transform invariance, sequence mismatch, unsupported topology and predictor ranking selection.
- [x] Implement highfold4.py with no structure/template leakage and explicit parameter validation. Return metric-specific status/error and null scores on failure.
- [x] Clone pinned official HighFold4 and compatible AF3 sources into external; inspect and correct missing polymer-bond compatibility changes only with recorded patches.
- [x] Create independent HighFold4 Conda environment, download official AF3 weights, check package imports and inference entry point.
- [x] Run `python -m pytest BondFlow/tests/test_highfold4_benchmark.py -q` and one real head-to-tail/disulfide monomer inference when deployable. Record exact upstream limitation if incomplete patches prevent valid inference.

## Task 4: Model Adapters, Resources and Setup

- [x] Write tests for APCyc bundle manifest/CLI and CP-Composer preprocessing, condition selection, closure and normalization. Test generation failures propagate nonzero status.
- [x] Integrate current official APCyc bundle API while preserving explicit legacy mode; download via authenticated Hugging Face if access is available.
- [x] Integrate CP-Composer official checkpoint, PromptDataset preprocessing and supported geometric conditions/closure; validate requested topology rather than publishing linear precursors as closed.
- [x] Fix moved paths in existing shell runners and build model-specific args from YAML. Preserve existing generation settings unless explicitly configured.
- [x] Add setup command and local config, record source revisions and checksums; ignore external assets and track new benchmark modules in Git.
- [x] Run model command tests and CPU/GPU smoke tests where weights/dependencies are available. Report genuine external authorization failures without blocking independent tasks.

## Task 5: Resume, Aggregates and End-to-End Verification

- [x] Write tests for cache invalidation on input/settings changes and for evaluate-only runs using old model outputs.
- [x] Save atomic stage state with hashes of config, inputs and relevant tool versions; reuse only complete outputs with matching provenance.
- [x] Produce resolved_config.yaml, provenance.json, per-model manifest/metrics and root run_summary.csv with finite/failed/unsupported counts.
- [x] Document one-command operation in docs/benchmark.md; provide setup, dry-run, full run and evaluation-only examples.
- [x] Run focused benchmark suite, shell syntax checks, CLI help/preflight and a tiny real Foldseek plus model/refold integration. Review changes for scientific definitions and workspace isolation before completion.

## Progress and Evidence

Track task states, upstream source facts, command outcomes and deployment blockers in docs/reports/2026-11-16-benchmark-implementation.md. This avoids overwriting the user's existing task_plan.md, findings.md and progress.md.

Deployment limitations: the locally supplied APCyc bundle loads and samples, but the 5lso smoke generated 9 designs with 0 passing strict physical closure; full PDB DB download also times out. CP-Composer, HighFold4 and Foldseek toy integrations completed; see implementation report for evidence.
