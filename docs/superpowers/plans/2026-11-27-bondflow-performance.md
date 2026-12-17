# BondFlow performance experiment

The user requested the following design and comparisons: quiet tensor/clash logs,
one persistent worker per GPU with cached model weights but fresh task inputs,
stage timing, and a paired 200/50 versus 100/25 quality comparison. Keep single
design scheduling and preserve the 200/50 production settings.

- [x] Establish baseline code, historical timing mismatch, and available GPUs.
- [x] Add tests for model cache isolation, refinement configuration, and timing aggregation.
- [x] Implement optional model reuse, debug flags, and coarse CUDA-synchronized stage timing.
- [x] Run baseline/quiet/cached determinism and speed checks.
- [x] Compare 200/50, 200/25, 100/50, 100/25 on five targets with identical seeds.
- [x] Score closure, structural quality, and other available metrics; report limitations and artifacts.

Current checkout differs from the earlier session: integrated benchmark source
files were removed before this task; only bytecode and outputs remain. Use a
standalone experimental task pool calling the existing sample.py worker, without
attempting to reconstruct unrelated missing adapters.

## Results

The task pool completed 20 single-design jobs on five targets with fixed seed
`20261120`; all jobs returned successfully and all 20 passed the common closure
check. The 100/25, 100/50, 200/25, and 200/50 groups had mean generation times
of 57.54, 67.31, 88.97, and 98.63 seconds respectively. Mean sampling time was
31.18/31.16 and 62.64/62.28 seconds for 100/200 sampling steps; mean side-chain
refinement was 9.98/19.84 and 9.94/20.00 seconds for 25/50 refinement steps.

The first task on each GPU worker incurred about 73 seconds of model loading;
the remaining 16 tasks were cache hits and had about 0.05 seconds of sampler
initialization. The corrected smoke record is in
`outputs/bondflow_performance_check/final_smoke_fixed/`; older paired records
under `paired/` retain the pre-fix duplicated `sampler_init_seconds` field but
their task wall times and generated structures remain valid.

Quality on this small paired set was unchanged between refinement step counts:
closure 5/5 in every group, mean scRMSD 4.16/4.16 (100 steps) and 4.60/4.60
(200 steps), mean pLDDT 85.91/85.91 and 85.71/85.71. Three of five records per
group were supported by the configured refolder; two used unsupported bond
topologies and were retained as evaluation results.

The implementation is therefore feasible and the dominant costs are sampling
and side-chain refinement. The quality comparison is a five-target smoke test,
not evidence that production quality is independent of step count.
