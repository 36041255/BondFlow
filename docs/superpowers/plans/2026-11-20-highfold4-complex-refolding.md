# HighFold4 Complex Refolding Plan

## Goal

Retain monomer self-consistency metrics and add an independent HighFold4
complex prediction. Compare the generated peptide binding pose after aligning
predicted and generated receptor C-alpha coordinates.

## Design

- Build a multi-protein AF3 input from protein chains in the generated complex
  and the designed peptide sequence. Pass topology bonds on the peptide chain.
- Pass sequences and topology only: no coordinates, MSA, or templates.
- Require a one-to-one receptor chain/sequence mapping in the predicted output.
- Fit a rigid transform using receptor C-alpha atoms only; apply that transform
  to the predicted peptide. Report peptide pose RMSD and peptide C-alpha PLDDT.
- Keep current monomer scRMSD/PLDDT; report complex results as
  complex_scRMSD/complex_PLDDT and separate status/error fields.
- Make the metric opt-in through metrics.complex_self_consistency, with the
  smoke config enabled for the existing supported example.

## Files

- BondFlow/experiment/model_eval/highfold4.py: complex input, chain parsing,
  receptor-frame transform and predictor execution.
- BondFlow/experiment/model_eval/run_benchmark.py: dispatch, caching and
  aggregation of complex metrics.
- BondFlow/tests/test_highfold4_benchmark.py: input, mapping and RMSD tests.
- BondFlow/tests/test_benchmark_workflow.py: metric dispatch and aggregation.
- BondFlow/config/benchmark/cyclic_peptide_smoke.yaml, docs/benchmark.md:
  configuration and metric semantics.

## Validation

Run focused tests, then the benchmark workflow regression suite. Run the new
metric on existing smoke structures in a fresh output directory where the
HighFold4 deployment supports the topology. Do not regenerate designs.
