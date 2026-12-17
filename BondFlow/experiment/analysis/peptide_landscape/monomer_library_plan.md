# Replace BondFlow library — 2026-12-04

Source requested by user: `/home/xjt/BondFlow/BondFlow/experiment/monomer_20261203/post_refine/`.
Reuse the corrected 13,930-row PDB reference. Preserve all historical cohorts,
coordinates, and plots. Use the latest joint UMAP configuration: neighbors 100,
min_dist 0.3, spectral initialization, 800 epochs, balanced block weights
0.50/0.65/0.80, seed 0 for main panels (seeds 1/2 for stability).

1. [x] Audit PDB/bond pairs, chain identifiers, lengths, and import schema.
2. [x] Import the replacement library with existing chemical/backbone checks;
   save all candidates, reasons for rejection, input hashes, and the new cohort.
3. [x] Reuse exact PDB feature rows, extract replacement features with CPU
   processes, and fit/replot the pooled joint UMAP with unchanged parameters.
4. [x] Verify source exclusion, row alignment, feature provenance, plotted counts,
   coordinates/parameters, tests, and visual output; document paths/results.

## Decisions

- This is a source replacement: none of the former 1,600 benchmark attempts
  or 1,107 selected benchmark samples should enter the new cohort.
- Refit pooled scaling/UMAP on the new cohort. Coordinates are not transferable
  unchanged from the earlier cohort.
- Follow existing joint-cohort validity and deduplication policy; do not silently
  substitute the separate US-align/RMSD-de-duplicated constrained-only cohort.
- Existing user configuration edits are outside this work.

## Errors

- Four expected missing-module failures in the initial regression run; the
  replacement module was then implemented and all four new tests passed.
- One documentation patch had an unmatched anchor; reapplied to the plan only.

## Audit

- 256 PDBs and 256 sidecars; 603 declared bonds. Upstream flags mark 446 bonds
  valid and 157 invalid. Chain A throughout. Lengths 15--28.
- Pilot with existing read_peptide + landscape importer selects 77/256. Failure
  categories overlap: 172 backbone, 23 bond distance, 15 endpoint chemistry.
- Preserve historical sidechain-ester classification as `other`; annotate quality
  flags separately. Reference features and existing thresholds stay unchanged.
- Four new source/provenance/validity tests plus six weighting tests pass.
- Final pooled UMAP finished with 14,007 rows, three weights, three seeds, and
  the requested 100-neighbor / 0.3 min-distance / spectral-init / 800-epoch
  configuration. Main and source-color PNG/PDF artifacts were inspected.
