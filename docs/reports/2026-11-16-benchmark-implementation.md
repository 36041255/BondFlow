# Benchmark implementation and verification

The user approved the one-YAML / one-entry-point design and authorized implementation. Branch: `codex/cyclic-benchmark-integration`, starting from specification commit `790d903`. Pre-existing knottin, energy, sampling and root planning edits were preserved. Implementation is in the working tree, with no implementation commits.

## Delivered

- One entry point for generation/evaluation/aggregation, independent stages, dry run, provenance-aware resume and nonzero exit on failures.
- Multiple datasets, target subsets, explicit peptide/receptor chains and per-case overrides. Explicit chains reach all six generators. Existing shell runners remain independently callable.
- Modern APCyc bundle API plus CPSea physical closure; retained legacy runner. Official CP-Composer checkpoint plus fixed requested constraints, validated physical closure and canonical manifest. FuncBind choices and UNL-specific evaluator code removed.
- Full-complex Foldseek easy-multimersearch, controlled chain mapping, peptide-only qtmscore/full qlen validation, max per design and separate optional BondFlow training comparison. Errors/no hits produce null/status.
- HighFold4 single-chain sequence/topology input, empty MSA/templates, predictor-ranked output, strict same-sequence/complete-CA checks, CA-only Kabsch scRMSD and CA PLDDT. Unsupported topologies produce null/status.
- Atomic manifests/metrics/state, output hashes, input/rule/config/source/weight/database identity checks. Invalidated generations archive old designs/configs; failed reruns cannot publish stale aggregates. Legacy failed/missing attempts appear in counts.

Usage: `docs/benchmark.md`. Configuration: `BondFlow/config/benchmark/cyclic_peptide.yaml`.

## Deployment

| Component | Resources | Evidence / limitation |
| --- | --- | --- |
| APCyc | external/APCyc revision 86073f105eb26fac02969947f1f6ba5db5526dda; independent Conda APCyc, Python3.12.16/Torch2.5.1+cu124/scatter2.1.2; local `apcyc-base.pt` SHA256 `f55cc568218bbd851de0f33dc944acb92fa8a98980e954381b325e25ade5bf5f` | Official strict bundle loader matched all 337 tensors; actual 5lso generation completed, but 0/9 predictions passed chemical-closure validation |
| CPSea closure | external/CPSea revision 7333dd3656147c4b172837927260ff3e2bb5debb; OpenMM8.2/PDBFixer1.12 | Actual APCyc postprocess --strict accepted synthetic HT fixture, C-N1.345605 Angstrom; identity/receptor/handedness/severe-contact checks passed |
| CP-Composer | external/CP-Composer revision e134db6e4a3f6daceae1f3b7a5df0b52d03f1e4a; independent prefix external/CP-Composer/env | Actual official checkpoint generation and HT/disulfide physical closure succeeded |
| HighFold4 | external/HighFold4 official patch f2eea2ba37ecdb057608ac412f969af445d280d4 over AF3 c7a1ad5c5104ac92c9d256d4c0dbba310b3024df; independent Conda HighFold4 | Actual linear/HT/disulfide monomer inference and public adapter succeeded |
| Foldseek | /home/xjt/.conda/envs/BondFlow/bin/foldseek 9.427df8a | Actual tiny database creation/search and integrated chain metrics passed; full PDB download blocked by network timeout |

The configured APCyc weight file was supplied locally and passed strict state-dict loading. Setup reuses existing bundle files without a Hugging Face request; downloads remain gated for fresh deployments and require the user to arrange official access and supply `HF_TOKEN` privately. The model checkpoint records `retrained: false` and is a base/no-guidance checkpoint. The loader reports vocabulary size 24, maximum position embedding 30, and no distance-guidance calibration; the default inference config has `energy_func: null`, so the missing calibration values are compatible.

Actual sampling and closure smoke: on `/data/public/BondFlow/Highfold_cycpep_benchmark/clean_pdbs/5lso.pdb`, using peptide chain D, receptor chain B and GPU 4, 1+8 designs were generated. The one-design sample predicted `PDDDAD` and head-tail topology. In the eight-design run, 6 head-tail outputs had C-N distances of 1.5564-3.4466 Angstrom after CPSea relaxation; one more had a 1.4847 Angstrom C-N distance but failed CA-handedness validation; and the isopeptide prediction was incompatible with its final sequence. The separate one-design run failed closure at 1.8803 Angstrom. Overall 0/9 passed closure. Running the first prediction through CPSea's upstream head-tail relaxer independently left C-N at 2.6982 Angstrom, confirming this is a generated-geometry limitation rather than a difference in the project adapter. Closure failure is now a separate result field: candidates with a structure remain benchmark results and can be scored by metrics that apply, but are not published as closed rings. A failed-closure candidate was run through the existing evaluator and returned `TMscore_DesignNorm=0.19777`, `TMscore_RefNorm=0.19777`, `Cyclization_Success=0`, `AA_Freq_D=0.667`, and `existing_status=ok` without evaluator errors. Novelty was not measured because the full PDB Foldseek database is not installed.

CP-Composer checkpoint SHA256: eed3bcef300036967bbaec7bf9bb0c94f06b21bf3f4e5c5c571181280e2b7133. Real canonical artifacts: external/CP-Composer/smoke/head_tail_final and disulfide_final. HT sequence TDLSVTEQGTPKTKAI, N-C1.353203 Angstrom; SS sequence CDLCVTEQGTPKTKAV, SG1-SG4 2.027694 Angstrom. Manifests, precursors, closed PDBs, topology and logs retained. Failed precursors never become successful structures.

CP-Composer adaptations are recorded in deployment.json: fixed endpoint conditioning, Cys constraints before decoding, official idealize=True, force tolerance with correct units, standard CHARMM DISU instead of the upstream custom template lacking S-S force. Supports HT/disulfide and released checkpoint length<=28. Setup performs an actual CUDA Context/custom-force energy probe, checks plugin failures and installs fixed NVRTC11.8 only inside its independent prefix if needed. Existing environment setup was verified twice with no installation or sampling.

HighFold4 public source lacks polymer feature plumbing. Setup records an explicit bondflow-polymer-v1 monomer compatibility reconstruction; cyclic offsets stay disabled. Published HF4 uses existing official AF3 bond_embedding weights [1,128], with no new random trainable parameters. Report it as **HighFold4 + BondFlow polymer compatibility patch**, not recovered unpublished author code.

Official AF3 weights: https://storage.googleapis.com/alphafold3/af3.bin.zst, 1,020,545,840 compressed bytes, official GCS CRC32C 0h6mjg== verified. Compressed SHA256 74d0258616917cd122f5eab6d076afe4a8930e96823851e65e4f777dfb1f33ff; decompressed SHA256 df8bbf2621f17dd3ee21c2a921e84a50bc2b80cdc0c7971cb915c2826fee1f9b. Evidence: external/models/alphafold3/download_provenance.json.

Actual three-topology inference used single sequence ACGGCG, no target/MSA/templates, recycle1/sample1/bucket256 on A100 GPU4. Public adapter HT returned scRMSD4.578384 Angstrom / PLDDT94.925 against a synthetic reference. Artifacts: external/HighFold4-smoke/inference256-terms and adapter. The one-recycle disulfide output had SG-SG1.2975 Angstrom despite PLDDT97.92: successful prediction/high confidence does not guarantee physical bond geometry. Scores were not improved through post-prediction relaxation.

Full PDB download through foldseek databases PDB and direct official URL probes timed out on this network. Stalled downloader processes were stopped. No toy DB is labeled full PDB. Retry --download-pdb or configure an existing DB prefix/version.

## Verification

Initial focused suite before the later closure-policy and timing additions: **120 passed in 2.92s**:

```bash
python -m pytest BondFlow/tests/test_benchmark_workflow.py BondFlow/tests/test_benchmark_metrics.py BondFlow/tests/test_apcyc_benchmark_runner.py BondFlow/tests/test_cp_composer_benchmark.py BondFlow/tests/test_highfold4_benchmark.py BondFlow/tests/test_legacy_benchmark_chains.py -q
```

RED/GREEN regression evidence covers peptide qTM identity, non-shortest explicit chains, topology validation, missing attempts, stale outputs, rules/DB sidecar cache invalidation, CA rigid-transform invariance, reruns and installation forwarding. Compileall, five runner bash syntax checks and git diff --check passed.

Actual integrations:

1. outputs/benchmark_smoke: one command imports a real complex, runs legacy TM/bond/composition, actual Foldseek against a tiny self DB, then aggregates. Exit0; TM1, peptide qTM1, Novelty0. This is plumbing validation, not formal PDB novelty.
2. outputs/benchmark_integrated_smoke: one command actually generates a CP-Composer HT design, physically closes it, evaluates legacy TM/composition, runs actual HighFold4 monomer refolding and aggregates. Exit0; scRMSD4.886175 Angstrom, PLDDT91.939375.
3. Unified HighFold4 setup repeated successfully after the repeat-install fix, reusing verified source/environment/weights without repeating smoke inference.
4. Unified resource check reports APCyc source, bundle, environment and CPSea closure runtime ready; the full PDB Foldseek database remains missing. Existing baseline paths/environments and deployed CP-Composer/HighFold4 pass the configured checks.

Independent read-only reviews found and verified fixes for legacy chain forwarding, installation reproducibility, stale generations/aggregates, partial failure counts and cache dependencies. Final main and CP-specific reviews reported no remaining Critical/Important issues in scope. No unrelated pre-existing edits were changed as part of benchmark work.

Final all-metric end-to-end validation: `outputs/benchmark_integrated_smoke_final` runs actual CP-Composer generation/closure, legacy TM/bond/composition, Foldseek against a one-reference toy DB, actual HighFold4 monomer inference and aggregation. Exit 0; Novelty=0.784, scRMSD=4.855038350475384 Angstrom, PLDDT=91.939375. A second identical invocation returned 0 and manifest/metrics/predictor-log timestamps were unchanged: True. Thus generation and evaluation were reused. The toy novelty is only an integration check.

## Generation speed addition

All six model integrations now automatically measure one synchronous runner invocation per dataset/model with `time.perf_counter()`. The measurement includes input preparation, process startup, model loading, sampling and built-in optimization/closure/export, and excludes setup/downloads, cache checks, manifest normalization and independent evaluation. Summaries add `generation_wall_seconds`, `generation_seconds_per_design` and `generation_designs_per_hour`, plus output counts, configured GPU IDs/count and timing status. Failed-closure structures count as generated; failed attempts retain their time cost. Imports or unmatched historical measurements have null speed. Cache hits preserve the original measurement. Timing is stored atomically in `generation_timing.json` and bound to the normalized manifest SHA256.

Regression verification after the timing addition: **137 passed in 3.35s**:

```bash
python -m pytest \
  BondFlow/tests/test_benchmark_timing.py \
  BondFlow/tests/test_benchmark_workflow.py \
  BondFlow/tests/test_benchmark_metrics.py \
  BondFlow/tests/test_apcyc_benchmark_runner.py \
  BondFlow/tests/test_cp_composer_benchmark.py \
  BondFlow/tests/test_highfold4_benchmark.py \
  BondFlow/tests/test_legacy_benchmark_chains.py -q
```

The 13 new integration cases were observed failing before implementation and passing afterward. They cover every model, timing boundaries, closure failures, partial/zero generated output, cache reuse, imports, failed regeneration, missing timing and modified manifests. Compileall and `git diff --check` also passed.

Real speed smoke: `python -m BondFlow.experiment.model_eval.run_benchmark --config outputs/benchmark_generation_speed_smoke/config.yaml` completed successfully for APCyc, target 5lso, peptide D/receptor B, one requested design, GPU4, generate/aggregate stages. The runner took **20.479318037629128 seconds**, generated one structure and reported **20.479318037629128 seconds/design** and **175.7871035248969 designs/hour**. The candidate failed chemical closure (`closure_bond_out_of_range:1.6360`) and correctly remained a generated result. These figures are a one-design integration smoke, including startup and closure, rather than a comparative model-speed result.

An identical CLI rerun returned 0 with `generation_execution: cached`. Both timing and manifest SHA256 and nanosecond modification times were unchanged; the summary retained the original speed. Artifacts are under `outputs/benchmark_generation_speed_smoke/run`. This verifies actual APCyc timing and cache behavior; the other five model timing paths were covered by orchestration regression tests, without rerunning their real generators for this addition.
