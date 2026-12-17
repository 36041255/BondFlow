# BondFlow unguided and random-site topology experiment

**Goal:** Run two fresh BondFlow experiments on the same 16 cyclic-peptide targets,
10 single-design tasks per target, 200 sampling steps and 50 refinement steps.

**Approved scope:** The user selected exactly one uniformly sampled unordered pair
of peptide residue sites per design, with sequence separation at least 4 for every
target (the user's latest instruction supersedes the earlier value of 5). Do not
fix amino acids, atom identities or chemical bond types. Both arms disable all
guidance. Random-site conditioning uses the existing bond-condition input and
fixes the peptide connectivity; sequence and chemistry remain generated.

**Architecture:** Forward an optional `models.bondflow.random_bond_sites` mapping
through the legacy builder. The existing sampling pool prepares a reproducible
per-design effective config before loading the model. It stores a sidecar plan;
normalization retains planned sites separately from chemically declared/realized
bonds. Use independent output roots and retain the standard evaluator, including
DSSP, unified closure and reference structure/topology metrics.

**Execution:** Preserve the running w=0.1 experiment. Queue new runs after it
releases resources. Generate both arms, then evaluate and aggregate each arm.
Use all 8 GPU slots and 96 CPU workers, without overlapping GPU timing experiments.

- [x] Add failing tests for reproducible well-separated sites, explicit untyped
  input constraints, per-design plans and argument forwarding.
- [x] Implement the small site-plan module and integrate it with the builder,
  sampling pool and normalization; leave default runs unchanged.
- [x] Create the two one-command YAMLs, verify identical non-treatment settings,
  and verify actual Target masks preserve the selected pair without fixing sequence.
- [x] Run targeted tests, shell syntax and CLI dry-runs.
- [x] Launch a durable sequential runner with status and logs, resource waiting,
  and a real GPU smoke before the full generation; preserve failed attempts.
- [x] Verify launch state and provide config/output/log paths. Full scientific
  results remain pending until generation and evaluation finish.

Important interpretation: Numeric A/1..A/L references select residue body nodes,
not N/C terminal clones. This experiment tests one sidechain-site connection with
free chemistry; head-to-tail requires terminal-node conditions and is not silently
included or assigned. Plans never enter realized topology metrics as observed edges.

Verification: 41 focused tests passed, one existing deep-model import test excluded
because the base Python environment lacks networkit. All 160 site plans satisfy
the global separation of 4; both arms share the same 160 target/design sampling
seeds and identical non-treatment configs. Real Target checks for lengths 5 and 14
confirm exactly one fixed body-node connection with all sequence masks mutable.
Shell syntax, Python compilation and both benchmark CLI dry-runs passed.

Execution is recorded under outputs/bondflow_topology_controls_20261205/control.
The detached controller starts with actual GPU smoke on 6d3x and 3wng for both
arms, then generates 160 designs per arm and evaluates them. The original w=0.1
run generated all 160 structures without sampling errors but its already-running
shell wrapper encountered a parse error after sampling (the script changed while
the shell was running). Original diagnostics were saved, manifest/seeds/timings
recovered without generation, and its evaluation queued after these controls.
