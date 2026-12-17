# Mixed topology benchmark verification, 2026-11-18

The existing one-YAML benchmark now accepts `models.<model>.topology_plan`. Quotas count attempts per target; they do not guarantee successful chemical closure. Default CP-Composer quotas are 4 head-tail + 4 disulfide. Default BoltzGen quotas are 3 head-tail + 3 disulfide + 2 isopeptide. The all-model smoke configuration requests 1 of each controllable cyclic topology.

Sidechain sites are sampled independently with deterministic seeds and a minimum sequence-index difference of 3. CP-Composer changes its geometric condition and cysteine decoder constraints before every design. BoltzGen uses independent sidechain specifications/runs, with fixed endpoint amino acids and native atom-pair constraints. Head-tail endpoints remain fixed at the termini. Autonomous models retain their existing generation logic and receive output topology labels during normalization.

Failures remain in manifests. A parseable failed-closure candidate remains eligible for independent metrics. Missing attempts keep their original topology allocation. The output fields `planned_topology`, `planned_bonds`, `topology_type`, and `closure_status` distinguish requests, output chemistry, and closure checks. Summary files count both planned and output types.

## Local verification

Regression command:

```bash
python -m pytest \
  BondFlow/tests/test_benchmark_topologies.py \
  BondFlow/tests/test_cp_composer_benchmark.py \
  BondFlow/tests/test_boltzgen_benchmark.py \
  BondFlow/tests/test_benchmark_workflow.py \
  BondFlow/tests/test_benchmark_timing.py \
  BondFlow/tests/test_benchmark_metrics.py \
  BondFlow/tests/test_highfold4_benchmark.py \
  BondFlow/tests/test_diffpepbuilder_benchmark.py \
  BondFlow/tests/test_legacy_benchmark_chains.py \
  BondFlow/tests/test_benchmark_energy_config.py \
  BondFlow/tests/test_apcyc_benchmark_runner.py -q
```

Result: **190 passed, 2 skipped**. Both default and all-model smoke YAML files also passed dry-run, producing seven model dispatch records each.

## Real CP-Composer sample

Configuration: `outputs/benchmark_topology_smoke_20261118/cp_composer_config.yaml`. Target `6d3x`, peptide D, receptor B, GPU 4, 1 head-tail + 2 disulfide attempts, 1,000 relaxation iterations. Only generation and the existing bond evaluation were enabled; Novelty, energy and HighFold4 were disabled for this focused integration check.

| Attempt | Sequence | Requested bond | Adapter closure distance | Adapter closure status |
| --- | --- | --- | --- | --- |
| Head-tail | TLEYDVLLIAVGVE | 1:N–14:C | 1.366 Å | validated |
| Disulfide 1 | CYSERTKDVDAGRC | 1:SG–14:SG | 2.043 Å | validated |
| Disulfide 2 | SLAEAQRCVKACVT | 8:SG–12:SG | 2.047 Å | validated |

The run exited 0, retained three generated structures and zero missing attempts, and reported both topology quotas correctly. Generation took 100.394 seconds total (33.465 seconds/design); this includes worker/model startup and relaxation, with these small-sample settings.

The adapter's `validated` status checks bond distances and explicit CONECT records. The existing independent `Cyclization_Success` evaluator returned **2/3**, including a zero for the first disulfide design. These independent criteria are both retained; neither satisfied quotas nor an adapter closure check establishes that every scientific metric passed.

Artifacts are under `outputs/benchmark_topology_smoke_20261118/cp_composer_run/`, including `run_status.json`, `run_summary.csv`, the per-model manifest, structures, and `design_metrics.csv`.

## Real BoltzGen specification checks

The installed official BoltzGen `check` command successfully parsed all three generated specifications for `6d3x`: head-tail, disulfide and Lys–Asn isopeptide. Log: `outputs/benchmark_topology_smoke_20261118/boltzgen_check.log`. Checked structures and specs are retained in the same artifact directory.

This check exposed stale COMPND/SEQRES headers referring to chains removed from the cleaned PDB. The adapter now writes a model-input copy without stale entity annotations, preserving coordinate and covalent-connectivity records. The original dataset file is untouched. Isopeptide endpoints are explicit K and D/N tokens in the sequence template so NZ/CG atoms exist during parsing. Per-residue restrictions are also provided; upstream notes that fixed template residues do not need inverse-folding restrictions.

This was a parser check, **not a complete BoltzGen generation run**. Final isopeptide closure remains unverified in real inference. HighFold4 currently supports linear, head-tail and disulfide records; isopeptide refolding remains explicitly unsupported. No full seven-model/all-metric rerun was performed for this change.
