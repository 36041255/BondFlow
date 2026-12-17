# Benchmark Generation Speed Implementation Plan

**Goal:** Automatically report generation wall time, amortized seconds per generated structure, and generated structures per hour for every model in the unified benchmark.

**Design:** Time the synchronous model runner with `time.perf_counter`, including its input preparation, process startup, model loading, sampling and built-in closure/export. Exclude setup/downloads, cache checks and independent evaluation. Persist one measurement per dataset/model in `generation_timing.json`, bound to the normalized manifest. Average time uses generated structures, including failed-closure candidates; failed attempts still consume wall time. Record the GPU IDs configured for that runner, without claiming GPU utilization or individual sample latency.

**Constraints:** Reuse historical measurements on cache hits. Imported/older results without timing have null speed. Interrupted or failed runs must not reuse a previous measurement. Zero generated structures have null seconds/design and zero throughput when a completed measurement exists. Do not add model-specific dependencies, modify scientific scores, or change the existing CLI/YAML contract.

## Task 1: Regression tests

- [x] Add `BondFlow/tests/test_benchmark_timing.py`, exercising the real unified workflow with deterministic clock and model runner fixtures. Cover timing boundaries, closure failures, partial/zero output, exceptions, resume, imports, stale timing and changed inputs.
- [x] Run `python -m pytest BondFlow/tests/test_benchmark_timing.py -q` and verify failures identify missing timing behavior. All 13 cases failed before implementation and passed afterward.

## Task 2: Timing and integration

- [x] Add `BondFlow/experiment/model_eval/benchmark_timing.py` for atomic timing capture, manifest binding and summary calculations.
- [x] Modify `BondFlow/experiment/model_eval/run_benchmark.py` to wrap only real model calls, archive timing on regeneration, bind counts after normalization, cache the timing artifact and include timing columns in aggregation. Record executed/cached/imported in run status.
- [x] Run the new tests and existing benchmark regression suite; preserve the current failed-closure policy. Combined suite: 137 passed.

## Task 3: Documentation and actual smoke verification

- [x] Document column names, units, denominator, phase boundaries and cache/import behavior in `docs/benchmark.md`.
- [x] Run the unified entry point on one actual APCyc target with one design and generation/aggregation stages; inspect timing, speed, counts and a cached rerun. Store the smoke config/results under ignored `outputs/`. Actual 5lso/GPU4: 20.479318 seconds, 1 generated structure, 175.787104 designs/hour; failed closure remains counted. Cached rerun preserves timing/manifest hashes and modification times.
- [x] Run focused benchmark tests, compile checks and `git diff --check`; add exact verification results to the implementation report.

Execution is inline in the authorized working tree, preserving existing changes. No merge, deployment or commit is part of this task.
