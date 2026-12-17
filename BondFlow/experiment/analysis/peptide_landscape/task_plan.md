# Split linear-peptide panel — 2026-11-27

User-approved design: retain separate one-dimensional topology and Cα-conformation
UMAP axes; move linear peptides into their own panel.

## Inputs and coordinate policy

- Read only the corrected 2026-11-26 feature/record cache, verifying the hashes
  recorded by the previous UMAP analysis and exact row alignment.
- Extra covalent bonds define the constrained subset; no extra bonds define linear.
- Fit StandardScaler + UMAP(1) on pooled constrained topology fingerprints only.
  Identical fingerprints share x; do not jitter.
- Reuse the previous pooled conformation UMAP(1), aligned by global row index.
- Main panel: constrained scatter, natural/PDB and BondFlow colored separately.
- Linear side panel: source-normalized conformation histograms, same y limits.
- Write new artifacts under `umap_split_linear/`; preserve all input artifacts.

## Work

1. [x] Add regression tests for partition/alignment, cache validation, density
   normalization, and equal-fingerprint coordinates. Observe initial failure.
2. [x] Implement standalone plotting CLI and brief reproducibility documentation.
3. [x] Run the corrected full dataset. Parallelize independent topology fits for a
   small seed/neighbor comparison; fixed seeds use one thread per UMAP fit.
4. [x] Inspect the main plot and parameter comparison, verify tests and exported rows,
   and record results. One-dimensional projections are exploratory coordinates;
   scatter area is not a coverage metric.

## Conformation-band audit — 2026-11-30

User requested checking why different points appear at the same structural y.
Keep all existing axes/figures unchanged while auditing original coordinates.

1. [x] Validate caches and reproduce duplicates/bands; inspect feature construction.
2. [x] Add a reproducible diagnostic script with tested rigid alignment and
   long-range distance comparison. Extract constrained-peptide Cα coordinates
   using corrected label/auth chain mapping, grouped by file in CPU processes.
3. [x] Compare close-y pairs of equal length using full Cα distance matrices,
   proper-rotation Kabsch RMSD and contact patterns. Include cyclic shifts only
   when both peptides have explicit head-to-tail bonds. Export unbiased pair
   distributions separately from deliberately selected illustrative examples.
4. [x] Render representative structural overlays and diagnostic plots, verify
   measured findings, document limitations and a supported recommendation.
