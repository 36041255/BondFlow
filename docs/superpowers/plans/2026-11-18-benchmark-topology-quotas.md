# Benchmark topology quotas

Implement the user's approved mixed-topology benchmark request in the existing working branch; preserve unrelated uncommitted changes.

The YAML model option `topology_plan` assigns positive attempt counts, totaling `num_designs`, to supported controllable topologies. CP-Composer supports head-tail and disulfide. BoltzGen additionally supports linear and Lys–Asp/Asn isopeptide constraints. Autonomous APCyc outputs are classified by their predictions, without promising type quotas. A quota counts attempts, never guarantees successful closure. Seeds and sampled bonds are retained, and available failed-closure structures remain eligible for independent metrics.

- [x] Add failing tests for exact quotas, unsupported topologies, reproducible bond-site sampling, and adapter dispatch.
- [x] Implement shared allocation and sampling and initial adapter integration.
- [x] Ensure each sidechain-constrained design has its own sampled endpoints; pin BoltzGen endpoint identities so required atom names exist during schema parsing. Use separate attempts rather than global filtering that could erase a type quota.
- [x] Validate topology plans before generation, including BoltzGen budget semantics, and retain legacy single-topology case overrides.
- [x] Preserve partial results and closure failures; distinguish planned type, declared output type, and physical closure status. Record topology counts for every model during import/aggregation.
- [x] Update default and smoke YAML and usage documentation, including the currently unsupported HighFold4 isopeptide refolding case.
- [x] Run focused and benchmark regression suites; validate generated specifications with the real BoltzGen parser and perform a small real CP-Composer generation when local resources permit. Report actual evidence and limits.

Evidence: `docs/reports/2026-11-18-benchmark-topology-quotas.md`. Regression: 190 passed, 2 skipped. Real CP-Composer mixed generation: 3 structures, independent disulfide sites, adapter closure 3/3, existing Cyclization_Success 2/3. Real BoltzGen parser: three topology specifications accepted; final inference not rerun.

Verification commands use `python -m pytest` on the topology, adapter, workflow and timing suites. Model inference is a separate integration check; passing mocked adapter tests alone does not establish successful chemical closure or predictor support.
