# Novelty Search Modes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add independent peptide-only and complex-context peptide qTM novelty metrics to the integrated cyclic peptide benchmark.

**Architecture:** Keep `search_novelty` as the shared Foldseek runner with an explicit mode. Peptide-only mode writes a one-chain query and uses `easy-search`; complex-context mode keeps `easy-multimersearch` and exact peptide-chain filtering. The existing `novelty` result namespace becomes the main peptide-only score; `complex_novelty` is independently configurable and aggregated.

**Tech Stack:** Python, Biopython, Foldseek, pytest, YAML.

## Global Constraints

- Scores use query-normalized chain `qtmscore` and matching `qlen`; never use `complexqtmscore`.
- Both searches use Foldseek alignment type 2 by default.
- Search errors and no-hit results remain distinguishable; no-hit novelty remains null.
- CPU-only Foldseek searches share the configured CPU worker budget.
- Preserve existing manifest, state-cache, and result field conventions where practical.

---

### Task 1: Peptide-only Foldseek mode

**Files:**
- Modify: `BondFlow/tests/test_benchmark_metrics.py`
- Modify: `BondFlow/experiment/model_eval/benchmark_metrics.py`

**Interfaces:**
- `search_novelty(record, config, output_dir)` accepts `mode="peptide_only"` or `mode="complex_context"`.
- Parser accepts excluded reference IDs and returns hit/exclusion counts.

- [x] Add tests that peptide-only mode writes a one-chain query and calls `easy-search` with `query,target,qtmscore,qlen`, alignment type 2, and a mapped query identifier.
- [x] Verify tests fail because mode and filtering behavior are absent.
- [x] Implement query extraction, target-ID self-hit filtering, unresolved-target reporting, and mode-specific Foldseek commands.
- [x] Run the metric tests in the analysis environment; all 20 pass (two unrelated tests skip when their optional resources are unavailable).

### Task 2: Independent evaluation and aggregation

**Files:**
- Modify: `BondFlow/tests/test_benchmark_workflow.py`
- Modify: `BondFlow/experiment/model_eval/run_benchmark.py`
- Modify: `BondFlow/experiment/model_eval/benchmark_config.py`

**Interfaces:**
- `metrics.novelty` configures peptide-only novelty.
- `metrics.complex_novelty` configures the optional complex-context metric and inherits shared novelty settings when set to `true`.
- Per-design fields use `novelty_*` and `complex_novelty_*`; summaries use `Peptide_Novelty` and `Complex_Peptide_Novelty`.

- [x] Add tests that both metrics are dispatched independently and produce distinct summary columns and valid counts.
- [x] Verify tests fail because the complex novelty namespace is not recognized.
- [x] Implement config defaults, separate cache keys/jobs, independent result fields, and aggregate statuses.
- [x] Configure both metrics in the canonical cyclic benchmark and smoke config.
- [x] Run workflow regression tests for both metric dispatch, aggregation, resume, and shared evaluation behavior.

### Task 3: Documentation and regression verification

**Files:**
- Modify: `docs/benchmark.md`
- Test: `BondFlow/tests/test_benchmark_metrics.py`
- Test: `BondFlow/tests/test_benchmark_workflow.py`

- [x] Document CPU-only execution, both metric definitions, short-peptide search limitations, and output columns.
- [x] Run the focused test files together.
- [x] Run the broader benchmark tests in the analysis environment; all 91 pass, then inspect `git diff --check`.
