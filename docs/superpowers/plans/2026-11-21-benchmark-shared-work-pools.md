# Benchmark shared work pools

Keep the existing benchmark YAML, per-target design count, geometry and energy definitions, and generation output layout. Within each dataset/model run, put every target's single-design generation jobs in one queue; each configured GPU takes the next available design. Pool all CPU scoring work for that dataset/model run under the configured CPU budget. Existing benchmark processes and directories are left alone.

1. [x] Test and implement BondFlow's global queue of single-design target sampling jobs, with stable output numbering/seeds independent of GPU assignment.
2. [x] Test and implement a weighted CPU work pool for reference energy, per-design geometry and energy, eligible pairwise alignments, and Foldseek. Newly ready dependent jobs enter the same pool immediately; retain legacy partial reruns and failure records.
3. [x] Test and implement dynamic GPU dispatch for every registered generation adapter at one-design task granularity. Every configured model task generates exactly one candidate; topology quotas expand into separate tasks and seeds/output IDs remain stable.
4. [x] Re-run benchmark scheduling and adapter regressions. Update the usage notes to describe GPU/CPU pool boundaries, per-design latency fields, and verify no runner statically partitions targets to devices.

Prior verification for steps 1-2: 201 benchmark workflow, pool, metrics, topology, model-adapter, and HighFold4 tests passed; a fresh CPU-pool evaluation of two existing designs produced geometry, energy improvement, Foldseek no_hit, and pairwise TM outputs.

All-adapter verification: 223 benchmark tests passed in the analysis environment, with the zstandard-dependent HighFold4 installation test run separately in the HighFold4 environment and passing. Python 3.10 compilation and `git diff --check` passed. The static GPU assignment audit found no generation-path target-to-device rotation; only setup preflight still checks the first selected GPU.
