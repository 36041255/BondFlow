# Peptide Structure and Topology Metrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task with verification checkpoints.

**Goal:** Add peptide-to-peptide structural and covalent-topology Novelty, Coverage, Matching, and Diversity metrics using `/data/xjt/BondFlow/peptide_fromPDB_20261202` as the reference dataset.

**Architecture:** A focused evaluator will load the reference manifest, extract one peptide chain per record, and calculate structural reference-to-generated Coverage with Foldseek. The same reference and generated records will be converted into deterministic topology descriptors and scored with a peptide-specific CS-GED implementation. `run_benchmark` will persist per-model metric JSON and expose pooled, macro, micro, and per-topology values in existing summary CSV files. No receptor, complex, binding-energy, or HighFold4 behavior changes are included.

**Tech Stack:** Python 3, Biopython, NumPy, Foldseek subprocess, existing YAML benchmark runner, pytest.

## Global Constraints

- Reference rows with unknown or invalid topology are excluded from CS-GED numeric aggregates and counted explicitly.
- Missing reference support, including lactone with zero reference rows, is reported as `unavailable`, never as zero.
- Structural comparisons use extracted peptide chains, never complete source mmCIF assemblies.
- Generated sample budgets and filters are recorded in metric metadata; no metric silently changes the generated population.
- Existing novelty, energy, refold, generation, and closure calculations remain behaviorally unchanged.

### Task 1: CS-GED topology evaluator

**Files:**
- Create: `BondFlow/experiment/model_eval/topology_metrics.py`
- Create: `BondFlow/tests/test_topology_metrics.py`

**Interfaces:**
- `topology_descriptor(record: dict) -> dict | None`
- `cs_ged(left: dict, right: dict, weights: dict | None = None) -> float`
- `topology_metrics(generated: list[dict], reference: list[dict], thresholds: list[float], weights: dict | None = None) -> dict`

- [ ] Write failing tests for identical distance, length/spacing distance, bond-type replacement, bond insertion/deletion, reversed disulfide endpoints, cyclic head-tail rotation invariance, pooled/macro/per-type novelty and coverage, low support, and empty sets.
- [ ] Run `python -m pytest BondFlow/tests/test_topology_metrics.py -q` and confirm the new imports/functions fail because the module does not exist.
- [ ] Implement descriptors using peptide length and explicit bonds. Normalize non-cyclic positions by `(position - 1) / max(length - 1, 1)` and represent each extra bond with a deterministic endpoint role signature and normalized spacing vector. Treat disulfide endpoints as unordered; preserve donor/acceptor direction for isopeptide and lactone.
- [ ] Implement minimum bond matching with a small bitmask dynamic program. Match costs combine normalized endpoint/spacing distance and chemical/role substitution; unmatched bonds cost one. Add normalized length difference and divide by a fixed descriptor-size normalizer so the returned distance is finite and bounded.
- [ ] For head-tail records, evaluate all legal cyclic rotations and use the minimum distance. Keep composite topologies such as `disulfide+head_tail` intact.
- [ ] Implement generated-to-reference nearest distances for Novelty, reference-to-generated nearest distances for Matching and Coverage thresholds, and per-type values. Return counts and statuses for every aggregate.
- [ ] Implement topology Diversity as mean pairwise CS-GED and complete-linkage clustering entropy at each configured threshold, preventing chain-merging clusters.
- [ ] Run the focused tests and confirm they pass.

### Task 2: Reference manifest and peptide structural Coverage

**Files:**
- Create: `BondFlow/experiment/model_eval/peptide_reference.py`
- Create: `BondFlow/tests/test_peptide_reference.py`

**Interfaces:**
- `load_reference_manifest(manifest_path: str, structures_root: str | None = None) -> list[dict]`
- `extract_peptide_records(records: list[dict], output_dir: str) -> list[dict]`
- `structural_coverage(generated: list[dict], reference: list[dict], options: dict, output_dir: str) -> dict`

- [ ] Write failing tests for manifest path resolution, chain-specific extraction from mmCIF, duplicate source-file rows, missing chain handling, and Foldseek output parsing for reference-to-generated qTM coverage.
- [ ] Run `python -m pytest BondFlow/tests/test_peptide_reference.py -q` and confirm the expected missing-module failures.
- [ ] Implement manifest loading with `structure_path` resolved relative to the manifest and `chain_id` mapped to the project’s `peptide_chain` field. Preserve sequence, bonds, topology type, PDB ID, and source row ID.
- [ ] Extract each reference and generated peptide chain into stable PDB files keyed by record ID. Reject noncanonical or incomplete chains with explicit per-record status; never substitute the shortest chain when the manifest specifies a chain.
- [ ] Build a temporary Foldseek database for generated peptide files and run `easy-search` with reference peptide files as queries, emitting `query,target,qtmscore,qlen`. Parse maximum qTM per reference and calculate `ShortPeptide_PDB_Coverage_at_<threshold>` and `ShortPeptide_PDB_Matching_qTM` for each threshold.
- [ ] Support `deduplicate: none|sequence_topology` and `exclude_same_pdb_id`; report reference/generated valid counts and `unavailable` when Foldseek or the database is missing.
- [ ] Run the focused tests and confirm they pass with a mocked Foldseek command.

### Task 3: Benchmark integration and aggregation

**Files:**
- Modify: `BondFlow/experiment/model_eval/benchmark_config.py`
- Modify: `BondFlow/experiment/model_eval/run_benchmark.py`
- Modify: `BondFlow/config/benchmark/cyclic_peptide.yaml`
- Create: `BondFlow/tests/test_benchmark_reference_metrics.py`

**Interfaces:**
- Add metric configuration key `metrics.peptide_reference` with `manifest`, `structures_root`, `foldseek_binary`, `coverage_thresholds`, `topology_thresholds`, `deduplicate`, `exclude_same_pdb_id`, and `topology_weights`.
- Persist `<model>/reference_metrics.json` and add flattened fields to `<model>/summary.csv` and `run_summary.csv`.

- [ ] Write failing integration tests that evaluate a toy generated manifest against a toy reference manifest and assert structural Coverage, topology Novelty, macro/micro values, per-type counts, and unavailable statuses.
- [ ] Run the integration test and confirm it fails before wiring the evaluator into `run_benchmark`.
- [ ] Validate the new configuration mapping and path keys without changing existing metric validation.
- [ ] During evaluation, call the reference evaluator once per dataset/model after per-design rows are written. Use generated rows with `status=ok`; use `topology_status=known` for CS-GED and retain explicit counts for excluded rows.
- [ ] Write `reference_metrics.json`, flatten numeric fields into model summaries, and include `reference_metrics.json` in evaluate-state artifacts. Re-running aggregate must reuse the saved JSON without rerunning Foldseek.
- [ ] Preserve old `Novelty`, `Peptide_Novelty`, `Ligand_Diversity_MeanPairTM`, and all existing status fields.
- [ ] Run the integration tests and confirm they pass.

### Task 4: Default configuration, documentation, and full verification

**Files:**
- Modify: `BondFlow/config/benchmark/cyclic_peptide.yaml`
- Modify: `docs/benchmark.md`
- Modify: `outputs/cyclic_benchmark_10_per_target/visualize_results.ipynb` only if its existing summary loader requires a field map.

- [ ] Add the reference manifest path and conservative default threshold arrays to the benchmark YAML, with the metric disabled only when the reference path is unavailable.
- [ ] Document the distinction between structural Coverage and CS-GED Topology Coverage, macro versus micro averaging, per-topology support, qTM/CS-GED thresholds, duplicate handling, and the absence of binding metrics.
- [ ] Run the full focused regression suite covering topology, reference extraction, benchmark workflow, metrics, timing, and aggregation.
- [ ] Run a read-only reference preflight on `/data/xjt/BondFlow/peptide_fromPDB_20261202` and report record counts, topology counts, missing/low-support types, Foldseek availability, and whether a real benchmark rerun is possible.
- [ ] Run `git diff --check` and compile the changed Python modules.

