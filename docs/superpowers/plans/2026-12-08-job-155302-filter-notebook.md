# Job 155302 Filtering Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adapt the pass-rate notebook to job_155302's aggregate and shard layout while keeping custom thresholds editable and writing custom-filter outputs separately from existing job results.

**Architecture:** Keep the workflow self-contained in `calculate_pass_rates.ipynb`. Organize it into configuration/loading, per-metric pass-rate analysis, and custom filtering/output cells. Prefer the root aggregate, fall back to deduplicated shard CSVs, and resolve structures from the manifest input directory and shard trees.

**Tech Stack:** Jupyter notebook JSON, Python, pandas, NumPy, matplotlib, pathlib, shutil, optional Biopython for HighFold alignment.

## Global Constraints

- Keep custom thresholds in one editable code cell.
- Prefer root `all_metrics.csv`; use shard aggregation only when it is absent.
- Keep generated custom results under `filtered/`; do not overwrite existing `passed/` outputs or evaluation inputs.
- Missing optional structures must be reported without aborting filtering.
- Do not commit changes unless explicitly requested.

---

### Task 1: Normalize notebook configuration and data loading

**Files:**
- Modify: `BondFlow/experiment/cyclize/MC1R/condition_MC1R_eval/job_155302/calculate_pass_rates.ipynb`

**Interfaces:**
- Produces `job_dir`, `manifest`, `df`, and `new_thresholds` for subsequent cells.
- `job_dir` uses the kernel working directory when it contains evaluation data and defaults to the known job path otherwise. The configuration cell can override it.
- Defines `load_metrics(job_dir, data_source="auto") -> (DataFrame, list[Path])`. Shard fallback sorts shard paths and keeps the first row for each `PDB`.

- [x] Add a configuration cell for job path, CSV selection, output directory, and structure export settings.
- [x] Read the manifest and prefer the root CSV in automatic mode. Use sorted, deduplicated shard CSVs as a fallback.
- [x] Derive `Ligand_Cys_Count` from `Sequence` and print the input paths and row count.
- [x] Put each threshold and its comparison operator together in `new_thresholds`.
- [x] Validate the notebook JSON and compile its code cells.

### Task 2: Adapt pass-rate analysis to configured operators

**Files:**
- Modify: `BondFlow/experiment/cyclize/MC1R/condition_MC1R_eval/job_155302/calculate_pass_rates.ipynb`

**Interfaces:**
- Consumes `df` and `new_thresholds` from Task 1.
- Produces `results_df` and saves `metric_pass_rates.csv` under `job_dir`.
- Uses `evaluate_metric(values, operator, threshold) -> Series` for both pass-rate and combined-filter calculations.

- [x] Evaluate scalar thresholds and membership lists using the configured operators.
- [x] Exclude missing metric values from each denominator. Report entirely empty metrics and raise a clear error for configured columns that are absent.
- [x] Preserve the table and bar chart and share the comparison logic with joint filtering.
- [x] Save the pass-rate CSV to `job_dir/metric_pass_rates.csv`.

### Task 3: Filter records and collect job-layout structures

**Files:**
- Modify: `BondFlow/experiment/cyclize/MC1R/condition_MC1R_eval/job_155302/calculate_pass_rates.ipynb`

**Interfaces:**
- Consumes `df`, `new_thresholds`, the manifest input path, `job_dir`, and structure-copy settings.
- Produces `passed_df`, `filter_mask`, a summary of missing structures, and outputs under `job_dir/filtered/`.
- Defines `find_structure_file(pdb_name, kind, job_dir, shard_dirs, input_dir)` for original, relaxed, and HighFold files.

- [x] Apply all configured conditions in the combined mask.
- [x] Write `filtered/passed_structures_custom.csv` even when zero records pass.
- [x] Find originals in the manifest input directory, job outputs, or shard inputs.
- [x] Find relaxed structures in the job and shard output directories.
- [x] Support optional HighFold rank-1 export and alignment to the configured chain.
- [x] Summarize missing files and copy available structures into the configured output directory.

### Task 4: Verify notebook behavior with isolated fixtures

**Files:**
- Verify: `BondFlow/experiment/cyclize/MC1R/condition_MC1R_eval/job_155302/calculate_pass_rates.ipynb`

**Interfaces:**
- Exercises the notebook's loading, filtering, and path-resolution functions without copying or modifying the real job's structures.

- [x] Validate notebook format with `nbformat` and compile each code cell.
- [x] Check root aggregate precedence and shard deduplication in a temporary directory.
- [x] Check `<=`, `>=`, membership, and null handling with a small fixture.
- [x] Check manifest and shard structure lookup, missing files, optional HighFold alignment, and replacing results after an empty rerun.
- [x] Check real-data CSV exports in a temporary job directory. Run the requested filter in the actual job and verify that the 388 selected records match the exported original and relaxed files. Compare hashes of the 26 existing `passed/` structures.
