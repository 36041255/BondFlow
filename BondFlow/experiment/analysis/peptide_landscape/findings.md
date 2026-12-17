# Conformation-band audit — 2026-11-30

## Joint topology-weight comparison — 2026-12-03

- Historical joint embedding combines standardized 209D topology and 133D shape
  blocks, with sqrt(w) coefficients but no block-dimension calibration.
- Historical saved coordinates are labelled spectral, but the implementation
  silently falls back to PCA when its affinity graph is disconnected. New
  comparisons must report the actual method used.
- Corrected cache has 15,037 records (13,930 PDB and 1,107 BondFlow), 821 unique
  topology fingerprints; legacy joint cache has 17,711 embedded records and no
  geometry_extraction_version=2. The new comparison uses corrected records.
- Full 133D shape vectors are not saved for the corrected cohort. Extract them
  by source file in CPU processes, checking the shared 67D subset against cache.
- Full shape extraction reproduced the cached 67D subset to 2.98e-8. Current
  data have 67 varying topology columns and 87 varying shape columns. Legacy
  w=0.5 yields topology variance share 67/(67+87)=43.51%, not 50%. Balanced
  block RMS normalization makes weights 0.50/0.65/0.80 actual pooled variance
  shares, verified numerically. Merely comparing nominal 209 vs 133 dimensions
  is insufficient and the earlier claim of larger topology contribution based
  only on these dimensions was inaccurate.
- Seed-averaged actual UMAP constrained-neighborhood topology disagreement is
  0.86584/0.83031/0.82614 at weights .50/.65/.80; shape disagreement is
  1.12835/1.16404/1.19056. Weight .65 gives a moderate shift with less additional
  shape loss than .80. Seed effects mean individual improvements are not monotonic.
- All three historical spectral graphs are disconnected in this corrected
  cohort; the historical fallback produces PCA, explicitly named in new plots.
  No conclusion is drawn that the old saved 17,711 coordinates were necessarily
  produced by the same fallback without reconstructing their original inputs.

- The previous plotting sources have reappeared in the current workspace.
- Prior scalar-y checks found 3,321 distinct y values among 3,322 constrained
  rows; only one exact collision. The 15,037 conformation feature rows are unique.
- Current 67D conformation descriptor consists of the first four sequence-gap
  histograms (gaps 1–4, 16 bins each) plus three normalized covariance eigenvalues.
  The shape extractor normalizes distances by radius of gyration. It omits the
  longer-range distance histogram blocks from the full shape fingerprint.
- Therefore the descriptor loses both residue-position information within each
  histogram and explicit long-range contact patterns. This is a hypothesis for
  the apparent bands, to be tested against original Cα coordinates.
- Existing caches and figures are read-only; new analysis will use a separate
  `conformation_band_audit/` output directory.
- Original constrained data occupy 2,731 structure files (~526 MB). There are
  338,275 equal-length pairs, including 30,134 with scalar-y difference <=0.1.
- First extraction stopped on a sequence mismatch: 5IOP:E (global row 7826)
  has residue 4BF at position 3; cached canonical entity sequence has Tyr, while
  the extended observed-residue mapping returns Phe. This is a modified residue,
  not a chain-label extraction failure. Original CIF predates the cached scan.
- Audit now records observed-residue identities separately and flags every chain
  containing a noncanonical residue or a sequence mismatch. All coordinate-based
  results are reported alongside a strict standard-residue subset; input cache
  and original landscape are preserved. Re-extracted descriptor agreement remains
  required before any structural comparison.
- Added numerical tests for proper rotation (no mirror superposition), circular
  indexing, long-range distance units/missing values, batched metrics, and the
  modified-residue flag. Observed initial failures before implementation.
- Completed coordinate extraction and exhaustive pair comparisons with 24 CPU
  processes in ~17 seconds. All coordinate-derived descriptors reproduce cache
  values (maximum error 2.98e-8); there is no chain-coordinate mixup causing bands.
- Exactly 192 constrained PDB reference chains contain observed modified residues;
  all 780 BondFlow chains have canonical residue names. Strict standard-residue
  constrained subset: 2,350 PDB + 780 BondFlow = 3,130. One flagged chain also has
  a normalized entity/observed sequence mismatch (5IOP:E).
- Among 28,076 close-y equal-length pairs in the strict subset: median ordered
  Cα RMSD=1.226 Å, 90th percentile=5.185 Å, 31.45% exceed 3 Å. These are paired
  comparisons, weighted by redundancy, not an estimate of independent fold types.
- Exact scalar collision control 1ZNJ:G vs 8IPZ:A: RMSD=0.290 Å, long-range
  distance RMS difference=0.241 Å. They are indeed similar.
- Illustrative close-y pairs show large full-coordinate differences: 1KQI:A vs
  7T9R:A (38 aa, Δy=.077, RMSD=10.51 Å); BondFlow rows 13944/14691 (14 aa,
  Δy=.085, RMSD=7.03 Å). Six overlays and distance-map differences were rendered
  and inspected. Sequence-independent alignment validation is running separately.
- TM-align completed on 1,205 unique pairs. 1KQI:A/7T9R:A score=0.357 and aligned
  coverage=20/38; BondFlow example rows13944/14691 score=.294, coverage=6/14.
  Random BF/BF close-y score median=.218 vs .224 in matched far-y controls,
  supporting weak whole-conformation discrimination by the old scalar for these
  samples. Natural/natural close-y pairs include genuinely similar structures.
- Full results and methodological limitations are in the output inspection report.
  Recommendations: incorporate residue-specific longer-range information before
  refitting conformation embeddings; keep one-dimensional axes exploratory; audit
  observed residue identities when rebuilding the canonical reference filter.

## US-align replacement — 2026-11-30

- User approved actual US-align structure distances and full-chain RMSD <0.5 Å
  redundancy removal. Preserved source/typed-topology/structural-cluster membership.
- Initial strict 3,130 chains reduce to 2,268 greedy whole-chain representatives,
  with 2,294 source/topology/conformation tuples. Native comparisons: 2,570,778.
- Official source obtained from GitHub source tarball after shallow clone failed
  with GnuTLS error. Compiled US-align version 20261019 with g++ -O3. Binary, source
  snapshot and SHA256 provenance saved under the new output tools directory.
- Verified native -dirpair batch mode and -mm 3 circular-permutation option. No
  fast/approximate/flexible/mirror switches. Main matrix uses -mm 3 only for two
  representatives explicitly marked head-to-tail, -mm 0 otherwise.
- Four regression tests passed after an initial missing-module failure: greedy
  nontransitive strict-threshold clustering, topology/source member preservation,
  symmetric full-length-normalized score dissimilarity, and tabular parsing.
- Pilot completed 24,000 actual US-align pairs in ~4 seconds (24 processes,
  including process startup); all rows/lengths parsed, checkpoints persisted.
- Completed all 2,570,778 native comparisons and persisted all 2,572 checkpoints.
  Direct native reruns of 24 random pairs exactly match cached scores/coverage;
  reversed-order symmetric score differences are <=5.6e-17 in this sample.
- All 3,130 input rows are partitioned exactly once into 2,294 source/typed-topology/
  conformation groups (PDB=1,530, BondFlow=764). Every assigned member directly has
  full-chain RMSD <0.5 Å to its representative; maximum=.49870 Å. No comparable
  pair of retained representatives remains below .5 Å.
- Full precomputed US-align distance matrix is finite, symmetric, zero diagonal.
  Seeds 0/1/2 retain 21.85%/22.50%/21.33% of US-align 15-neighbor sets. The old
  scalar axis on these same representatives retains 5.96% of those US-align
  neighbors. This is an improvement in agreement with the same alignment-based
  reference, not elimination of 1D information loss or a coverage claim.
- Rendered and inspected new PNG/PDF, same-member old/new comparison, seed panel,
  region-labelled plot and eight actual regional representative traces. Native
  binary/source snapshots, exact clustering members, matrices, and notes retained.
- Test suite with native binary: 41 passed (14 third-party plotting warnings).
  Final focused US-align test rerun: 5 passed. Compilation, scoped whitespace,
  original input hashes, all cluster thresholds and exports verified.


## Replacement monomer library — 2026-12-04

- User changed the generated source to `BondFlow/experiment/monomer_20261203/post_refine/`. It contains 256 final PDBs and 256 complete bond CSV sidecars (603 declared bonds); all selected chains are A.
- Existing landscape criteria select 77 rows and reject 179. Rejection counts overlap: backbone C–N 172, declared-bond distance 23, chemical endpoints/atom reuse 15. Thresholds were not relaxed.
- All declared sidecar bonds are imported, including upstream `is_valid=0`; using only PDB LINK lines would omit failed bonds. Generic existing reader may additionally detect disulfide/head-tail connections geometrically.
- Sidechain esters remain `other` under the historical fingerprint to keep the source substitution controlled. Current validity covers local distances and supported endpoint rules, not complete stereochemistry. Of 77 selected rows, 47 pass all upstream bond flags and 30 have one or more upstream angle/dihedral flags; the flags are retained separately and are not a changed selection criterion.
- Reused the exact 13,930 PDB reference rows and cached full 133D shape features, verified against prior run hashes. Excluded all 1,107 former selected BondFlow samples. New pooled cohort: 14,007.
- Replacement module and 4 regression tests added; combined source/weight tests: 10 passed. New output root: `outputs/peptide_landscape_monomer_20261203_20261204/`.

## Pooled PCA model landscape — 2026-12-05

- The current `monomer_20261203/post_refine/` directory contains 512 PDB/sidecar
  pairs, not the 256-pair batch used by the previous replacement run. Existing
  strict checks retain 145 chemically/geometry-valid rows.
- The strict pooled PCA cohort is PDB=13,930, BondFlow=145, RFpeptide=61, and
  BoltzGen=85. The reference remains the 4–60 residue, 100% standard-amino-
  acid PDB filter. RFpeptide's unknown or failed-topology rows are excluded from
  the strict map and remain labelled in the source manifest; none are silently
  treated as linear.
- Full topology (209D) and C-alpha shape (133D) blocks are independently
  standardized and RMS-balanced before `sqrt(w)` weighting. At `w=0.5`, the
  measured pooled squared-energy fractions are exactly 0.5/0.5; strict-run PCA
  variance ratios are recorded in the output summary JSON.
- Per-source KMeans representatives are nearest observed points to 25 centers
  (seed 0, n_init 20), yielding exactly 25 BondFlow, 25 RFpeptide, and 25
  BoltzGen markers. Six maximin-spread points drive the structural callouts.
- The revised figure uses an opaque multi-hue viridis PDB beta1 gradient with an explicit discrete
  gradient colorbar, coral BondFlow triangles, blue RFpeptide diamonds, and
  muted purple BoltzGen squares. It removes parenthetical legend text. Six
  BondFlow-only structures are split three per side and vertically ordered to
  keep leader lines from crossing.
- Structure images are rendered with open-source PyMOL 3.1 Cartoon, smooth loop
  ribbons, and sidechain sticks for declared crosslinks. The prior PCA cache and
  all coordinates are reused without refitting.
- Clash audit found 7 of 145 valid BondFlow structures with zero nonbonded heavy-
  atom contacts below the 0.75 summed-VDW threshold. The six displayed callouts
  are drawn from these seven; their minimum VDW ratios are 0.752–0.803 and all
  have zero severe contacts. A farthest-point subset is used to maximize their
  spread in the PCA map; the final six are 181, 155, 47, 274, 316, and 368.
- Output: `outputs/peptide_landscape_pca_models_20261205_final_valid/`. The figure is
  a pooled PCA visualization and should be described as evidence of observed
  topology–conformation coverage, not as a direct coverage-area estimator.

## BondFlow 30-structure cohort — 2026-12-06

- The two post-refine roots contain 1,024 files. 1,018 have finite imported
  C-alpha features; 277 pass the existing strict validity checks. Six duplicate
  or unretained sidecar rows are reported as import errors.
- The final pooled cache excludes the previous 145 BondFlow rows and contains
  30 selected rows. Selection seeds required disulfide, head-tail, isopeptide,
  and lactone types, then fills by maximin distance in the provisional pooled
  PCA. Counts are 21, 2, 7, and 1 respectively.
- No selected lactone passes the local 1.0–1.9 Å geometry interval. The retained
  lactone is `bondflow:monomer_20261206__final_refined_structure_290`, with a
  declared endpoint-compatible bond but a 4.036 Å measured distance; it remains
  `valid=false` in all exports.
- The selected cohort has 11 clash-free structures under the 0.75 summed-VDW
  threshold. Six are used for callouts, including a clean head-tail structure
  and a clean disulfide+isopeptide structure.
