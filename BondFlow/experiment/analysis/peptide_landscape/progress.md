# Progress — split linear panel

## Joint topology-weight comparison — 2026-12-03

- User authorized increasing topology weighting in joint dimensional reduction.
  Inspected historical and corrected cohorts, code, and plan. Will fit a common
  corrected baseline and larger weights, preserving all previous output files.
- Added six numerical/provenance tests and observed missing-module failures.
  Implemented calibrated joint features and an isolated parallel comparison CLI;
  all six tests pass. Full 133D shape extraction started with 32 CPU processes.
- Full extraction completed; shared 67D descriptor reproduction maximum error
  is 2.98e-8. Twelve fits (nine UMAP, three historical spectral-route comparisons)
  started with six independent one-thread CPU processes.
- Completed all 12 fits and 11 PNG/PDF figure pairs. Historical spectral-route
  graphs are disconnected at all three weights, so all three take the original
  PCA fallback; titles and metadata explicitly say so. Actual UMAP plots are
  exported separately. Inspected comparisons and the recommended w=0.65 plot.
- UMAP seed-averaged constrained-neighborhood topology disagreement decreases
  4.10% at w=0.65 versus 0.50, with shape disagreement increasing 3.16%.
  At w=0.80 the corresponding values are -4.59% and +5.51%; recommend w=0.65
  as a moderate adjustment. Historical route gives -7.47%/+3.71% at w=0.65.
- Tests: 31 passed, with 14 third-party Matplotlib/PyParsing deprecations.
  Verified exact source hashes, all 12 row-aligned finite embeddings, six
  15,037-row CSV exports, calibrated distance contributions, and independently
  reproduced constrained diagnostics. Saved result_notes.md, diagnostics CSV,
  and validation.json in the new output directory. No historical inputs changed.
- A final documentation checkbox patch had stale context and made no changes;
  reapplied just the intended checkbox replacements successfully.

- Inspected the corrected cache and prior UMAP metadata. Old plotting Python
  sources are missing; implemented a standalone cache consumer instead.
- Wrote regression tests first and observed failure because the new module did
  not yet exist.
- Implemented the CLI, checksum/row-alignment validation, constrained-only topology
  fitting, shared conformation y, source-normalized linear densities, and exports.
- Initial regression run: 6 passed (including a real UMAP duplicate-input test).
- Completed six topology fits in parallel (neighbors 15/30 × seeds 0/1/2); each
  fit took approximately 12 seconds, excluding process/dependency import startup.
- Exported main PNG/PDF, parameter comparison, all-row CSV/NPZ, source-normalized
  density tables, and provenance under the new `umap_split_linear/` directory.
- Visual review caught a clipped side-panel title and a horizontal-histogram
  orientation error (`step` interpolated along density rather than bin edges).
  Confirmed the latter with a three-bin example and used horizontal `stairs`.
  Re-rendered from the same fitted coordinates and inspected the corrected PNG.
- Final regression run: 6 passed. Verified all 15,037 exported rows, exact reuse
  of conformation y, identical x for each of the 820 constrained fingerprints,
  NaN/blank x for linear rows, and density integral = 1 within each source.
- Verified source cache and prior UMAP SHA256 hashes unchanged. Compilation and
  `git diff --check` passed. Original outputs remain intact.

## Conformation-band audit — 2026-11-30

- Implemented reproducible all-constrained coordinate extraction and exhaustive
  equal-length pair diagnostics, with 24 CPU processes for independent files and
  length groups. Initial audit stopped on a modified-residue/sequence mismatch;
  documented it and added observed-residue identity flags and strict-subset stats.
- Validated proper-rotation alignment, cyclic shifts, long-range metric units,
  missing values, batched/single-pair agreement, and modified-residue detection.
- Reproduced the 67D cached features to 2.98e-8 from all 3,322 original coordinate
  sets. Compared all 338,275 equal-length pairs; no old axes were changed.
- Detected 192 noncanonical observed-residue PDB chains. Strict subset contains
  3,130 chains; close-y strict pairs have median RMSD 1.226 Å and 31.45% >3 Å.
- Built tmtools 0.3.0 in /tmp/bondflow_landscape_audit_tools (pip recovered two
  download interruptions). Validated 1,205 unique pairs, including random close-y
  samples, matched controls, and illustrative examples, using 24 CPU processes.
  A rigid-transform/cyclic self-comparison sanity check gave TM-score=1, full
  coverage, and RMSD below 1e-6 Å.
- Rendered/visually inspected full and compact structural overlays with distance
  maps and TM-align annotations, plus exhaustive diagnostic plots. Wrote a Chinese
  inspection report, pair tables, residue flags, extracted Cα structures and PML.
- Tests: 36 passed across the new audit, split-panel, and existing landscape
  suites (14 third-party Matplotlib/PyParsing deprecation warnings). Compilation
  and scoped whitespace checks passed. Final artifact/provenance checks passed:
  input cache/old-axis hashes unchanged; all 338,275 pairs exported; strict close-y
  count confirmed; 30 persisted-coordinate pairs independently recomputed and
  matched; all 12 Cα PDB files parsed with expected lengths/canonical residue
  names; supplementary TM-align source hashes verified.

## US-align replacement — 2026-11-30

- User approved actual US-align distances and full-chain RMSD <0.5 Å redundancy
  removal. Strict 3,130 chains reduce to 2,268 geometric representatives and
  2,294 source/typed-topology/conformation tuples. Four new regression checks pass.
- Obtained official US-align source tarball after a shallow clone GnuTLS failure.
  Compiled version 20261019 with g++ -O3; saved binary/source/SHA256 provenance.
  Native batch pilot: 24,000 pairs in ~4 seconds (24 CPU processes).
- Full initial run completed 2,555/2,572 checkpoints before stopping on a US-align
  circular-permutation auxiliary line prefixed by @. Added a regression case and
  filtered auxiliary summary lines while retaining the 11-column alignment rows.
  A cyclically shifted/rigidly transformed chain gives TM1=TM2=1 and 14/14 coverage
  with native -mm 3. Resuming from validated checkpoints; no invalid batch saved.
- Completed all 2,570,778 native pair comparisons, UMAP seeds 0/1/2, main PNG/PDF,
  old/new comparison, region labels and regional representative montage. New y
  is constrained-only; it is not shared with the earlier linear side panel.
- Validated matrix finiteness/symmetry/zero diagonal; direct and reverse native
  pair sample; every member threshold; all retained-representative thresholds;
  exact all-row group partition; original input hashes. Saved validation.json.
- Same US-align-neighbor diagnostic: old y retains 5.96%, new y 21.85–22.50%
  across two seeds and 21.33% for the third. One-dimensional compression remains
  substantial and the plot cannot establish coverage by area.
- Full suite with actual native binary: 41 passed, 14 third-party deprecations;
  final focused run after diagnostic refactor: 5 passed. Code compilation and
  scoped diff checks passed. Result notes and reproducibility documentation saved.


## Replacement monomer library — 2026-12-04

- Audited complete 256-structure paired-sidecar library. Reproduced preliminary counts with existing import/filter code.
- Added `replace_bondflow_library.py` after observing four expected initial test failures; four source/provenance/failed-bond tests and six existing weighting tests passed.
- Imported with 32 CPU processes; selected 77 and saved all 256 candidates/rejections/input hashes, paired flags, and pooled caches. PDB feature rows copied exactly; old BondFlow cohort excluded.
- Started latest joint UMAP settings (neighbors=100, min_dist=.3, spectral initialization, epochs=800), weights .5/.65/.8 and seeds 0/1/2, six parallel single-thread fitting processes. Historical outputs remain read-only.

## BondFlow source palette — 2026-12-04

- Kept PDB circles on the beta1 viridis scale and added a harmonious coral-orange
  fill/deep-orange edge for BondFlow triangles, preserving coordinates and beta1
  coloring for the reference points.
- Re-rendered all saved fits without refitting, with `_sourcepalette` suffixes;
  original figures remain unchanged. Fixed one duplicate `linewidths` argument
  exposed by the first re-render attempt.

## External model overlays — 2026-12-05

- Located existing benchmark manifests: APCyc and `rfdiffusion_mpnn` each have
  160 status-ok structures. Added the local display label RFpeptide while keeping
  the original model_id and manifest path in provenance.
- Added `external_model_landscape.py` and four regression tests. The cache keeps
  all complete finite C-alpha traces, with separate `map_eligible`,
  `topology_available`, and `chemically_valid` flags. Unknown topology is not
  converted to linear.
- Built a new pooled cache and fitted 12 UMAP/spectral configurations with 32 CPU
  workers and six single-thread fitting processes. Four-source markers/colors are
  PDB circle, BondFlow triangle, APCyc square, and RFpeptide diamond.
- Final counts: PDB 13,930; BondFlow 77; APCyc 160; RFpeptide 160; total 14,327.
  Full tests: 38 passed, 1 skipped. Main images were visually inspected.

## Pooled PCA model landscape — 2026-12-05

- Added `pca_model_landscape.py` and test-first contracts for calibrated `w=0.5`
  PCA features, deterministic source-specific quotas, inset selection, and the
  pale PDB beta1 palette.
- Imported all 512 new BondFlow post-refine structures with 32 CPU processes;
  145 passed the existing strict chemical/geometry validity checks. The strict
  external cohort retains 61 RFpeptide and 85 BoltzGen records; all manifest
  candidates remain available through their source manifests.
- Fitted PCA to the chemistry-valid pooled rows. Standardized topology and full 133D C-alpha
  blocks are RMS-balanced before sqrt-weighting, giving measured energy shares
  0.5/0.5 and explained-variance ratios 0.08895/0.06795. Selected exactly 25
  representatives per generated source and six maximin-spread structural callouts.
- Wrote the map, Nature-style PNG/PDF, coordinates, feature cache, records,
  representative list, and summary under
  `outputs/peptide_landscape_pca_models_20261205_final_valid/`. Focused
  regression tests: 39 passed, 1 skipped before the final full-suite rerun.
- Updated the figure from the saved PCA cache only: retained a labeled darker
  beta1 color gradient, removed parenthetical legend text, and moved six
  BondFlow-only callouts to three per side. Rendered cartoon images with the
  open-source PyMOL 3.1 build, highlighted sidechain crosslinks as sticks, and
  arranged leaders by source-point height to avoid crossings. The map coordinates
  were not refitted.
- Added a nonbonded heavy-atom clash audit for all 145 valid BondFlow structures.
  Seven were clash-free under the 0.75 summed-VDW threshold; six were selected
  for the callouts, with minimum VDW ratios 0.752–0.803 and zero severe clashes.
- Final visual and artifact checks confirm six open-source PyMOL renders, three
  BondFlow callouts on each side, all three 25-point model sets, and the PDB β₁
  colorbar. Focused regression suite: 41 passed, 1 skipped; 14 upstream
  Matplotlib/PyParsing deprecation warnings.

## BondFlow 30-structure cohort — 2026-12-06

- Added multi-root BondFlow import with collision-free library IDs for
  `monomer_20261203` and `monomer_20261206`; six malformed sidecars are retained
  as rejected import records instead of aborting the scan.
- Added deterministic required-type plus maximin PCA coverage selection. The
  new cache contains PDB=13,930, RFpeptide=61, BoltzGen=85, BondFlow=30.
- Selected cohort has 29 strict-valid structures and one declared lactone
  fallback (`final_refined_structure_290`) whose endpoint chemistry is valid but
  whose measured bond distance fails the existing local geometry threshold.
- Eleven selected BondFlow structures are clash-free; six are used as callouts.
  The callout leaders now use the same row index as the ring and image key.
- PyMOL crosslink rendering uses yellow disulfide, blue isopeptide, red lactone,
  and gray head-to-tail/other colors; non-head-tail bonds show only sidechains.
- New cache and figure: `outputs/peptide_landscape_pca_models_20261206_bondflow30_v2/`.
- Notebook execution with the `alloviz` kernel succeeded; scoped regression
  suite: 22 passed.
