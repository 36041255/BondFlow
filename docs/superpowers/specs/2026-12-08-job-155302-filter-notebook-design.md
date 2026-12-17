# Job 155302 Filtering Notebook Design

## Goal

Adapt `calculate_pass_rates.ipynb` to the sharded evaluation layout in `job_155302` while retaining editable custom thresholds and making filtered structure selection repeatable.

## Inputs

- Treat the notebook's parent directory as `job_dir` by default, with an explicit configuration value users can override.
- In automatic data-source mode, load `job_dir/all_metrics.csv` when available. If absent, concatenate `shards/*/all_metrics.csv` and remove duplicate `PDB` records.
- Read `manifest.json` for the original input directory when available.
- Find relaxed structures and HighFold outputs under each shard rather than assuming a legacy single-directory layout.

## Filtering

- Keep custom thresholds in a single editable notebook cell.
- Make comparison direction explicit per metric: `<=`, `>=`, or membership (`in`).
- Derive `Ligand_Cys_Count` from `Sequence` when requested.
- Ignore unconfigured metrics. Report missing columns and metrics with no valid values clearly.

## Outputs

- Save individual metric pass rates to `metric_pass_rates.csv` in the job directory.
- Save the custom filtered table under `filtered/passed_structures_custom.csv`.
- When structure copying is enabled, copy matching originals and available relaxed structures under `filtered/original/` and `filtered/relaxed/`.
- Optionally copy available HighFold rank-1 structures and produce aligned comparison structures under `filtered/highfold/` and `filtered/compare/` when their source files are present.
- Keep all custom outputs separate from the job's existing `passed/` results.

## Resilience

- Continue when an individual structure file is absent, and report missing files in the notebook output.
- Avoid duplicate PDB records when combining shard CSVs.
- Do not modify evaluation inputs or existing job outputs.

## Acceptance Criteria

- Running from `job_155302` loads the root aggregate without double-counting shard records.
- Users can adjust custom thresholds and copy/output settings in notebook code cells.
- The notebook selects records consistently with the configured comparison operators and writes the filtered CSV and pass-rate CSV to the documented locations.
- Available source structures are found across the manifest input directory and shard subdirectories; missing optional files do not stop filtering.
