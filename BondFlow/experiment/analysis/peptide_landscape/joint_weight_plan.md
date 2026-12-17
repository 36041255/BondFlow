# Joint embedding topology-weight comparison — 2026-12-03

User request: increase topology's contribution to the joint two-dimensional
landscape and retain independent-cycle-rank coloring. This authorizes the
reversible comparison and new plots; previous artifacts remain untouched.

## Design and implementation plan

- [x] Inspect historical joint embedding, corrected records, and dependencies.
- [x] Add meaningful tests for block-distance calibration, invalid inputs, and
  pooled row alignment; observe failure before implementing the new module.
- [x] Implement `joint_weight_sweep.py` as a consumer of the corrected cache.
  Re-extract full 133D shape fingerprints with CPU processes, validate their
  shared 67D subset against existing fingerprints, and checkpoint them.
- [x] Joint features: 209D topology and full 133D shape, separately standardized.
  Divide each block by the square root of its total variance so a nominal weight
  refers to relative mean squared distances, independent of active column count.
  Concatenate sqrt(w)*topology and sqrt(1-w)*shape. Keep legacy normalization as
  an explicitly labelled alternative, without changing the historical function.
- [x] Fit weights 0.50, 0.65, 0.80, UMAP seeds 0/1/2 in separate CPU processes;
  also fit the historical spectral route at seed 0, reporting any PCA/SVD
  fallback. The same corrected 15,037 rows enter every fit. Each fit uses one
  numerical thread to avoid oversubscription and keep seeds reproducible.
- [x] Export same-scale discrete beta1-colored comparison PNG/PDF, individual
  plots, source-colored variants, coordinates/metadata, diagnostics, and exact
  parameters. Coordinate axes have no separate topology/structure semantics.
- [x] Verify row counts, input hashes, finite coordinates, beta1 counts, feature
  reproduction, mathematical weighting tests, and inspect actual figures.

## Interpretation

Use the corrected 13,930 PDB + 1,107 BondFlow cohort, rather than the legacy
17,711 points with an earlier chain mapping and length-80 policy. Refit every
comparison baseline on the same cohort and preprocessing. Full shape features
include length and radius of gyration, as in the historical joint route.
Beta1 is an annotation and is not separately appended to the fingerprint.
Measure high-dimensional topology/shape dissimilarity within 2D neighborhoods,
including constrained-only diagnostics. Do not select weights to favor source
separation, equate UMAP area with coverage, or hide conformational detail lost at
larger topology weights.
