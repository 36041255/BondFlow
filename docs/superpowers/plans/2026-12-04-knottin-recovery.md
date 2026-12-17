# Knottin screening recovery (approved)

Work in the consolidated main workspace. Preserve unrelated changes and job_155302 caches.

## Requirements
- Explicit per-structure errors become auditable failed records, excluded from passing candidates.
- Publication still rejects unexplained missing/nonfinite metrics, missing/duplicate rows, changed source files and incomplete successful artifacts. Resume may finish partial computation before repeating these checks; duplicate/unknown inputs and changed sources stop before computation.
- Resume uses the immutable manifest, its science settings and original shard topology.
- Completed shards and valid energy/HighFold caches are reused. Never launch a full rerun on n4.

## Implementation checklist
- [x] Regression tests and coordinator classification / failure reports / resume validation.
- [x] Pipeline error filtering and safe energy checkpoint / relaxed artifact handling.
- [x] Shell RESUME_OUTPUT_DIR interface and tests matching the current single V100 group.
- [x] Focused tests, real shard 0 validation, independent review.
- [x] Attempt Slurm submission, or record exact command and access blocker.

## Baseline
2026-12-04: 11 focused coordinator / Conda tests passed. Shard 0 contains 17,920 rows, six explicit errors and two candidates. n4 has no sbatch; batch SSH authentication to n15 is denied. Scoped pre-edit snapshots: /tmp/bondflow-knottin-recovery-20261204.

## Outcome
- 40 tests passed in the analysis environment, including science checks and macrocycle energy regressions. Syntax and whitespace checks passed. Independent review has no remaining critical/important findings.
- Real shard 0: 17,920 evaluated, 17,914 succeeded, six explicit failures, two candidates. Wrote failed_structures.csv and shard COMPLETE.json; remaining four shards and root COMPLETE are unfinished.
- Original 89,600-input manifest and five-node / 32-CPU topology validated without rewriting scientific parameters. Resume dry run passed.
- Slurm submission is blocked: n4 has no sbatch/squeue/salloc; available local Slurm copy contains only srun. Batch SSH to n15 rejects authentication. No continuation job was submitted. Exact sbatch command is in docs/reports/2026-12-04-knottin-screen-recovery.md.
