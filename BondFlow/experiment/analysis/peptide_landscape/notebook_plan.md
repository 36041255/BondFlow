# Editable PCA landscape notebook — 2026-12-06

The user requested a runnable notebook for adjusting the current figure. Keep
the input cohort and saved coordinates as the default; export notebook variants
to a separate output folder. All settings are editable Python cells.

- [x] Inspect cache, source plotting/rendering functions, and available kernels.
- [x] Create `peptide_landscape_tuner.ipynb` with Chinese instructions, grouped
  parameters, cached data loading, optional weighted PCA, candidate diagnostics,
  manual/automatic clash-free selection, editable Matplotlib layout, and export.
- [x] Expose optional PyMOL color, image size, zoom, rotation, and stick radius
  settings while preserving CLI defaults; cache renders by input and settings.
- [x] Execute the complete notebook on real data, inspect the resulting PNG,
  run the existing regression tests, and document usage.
- [x] Add RFpeptide-targeted BondFlow marker selection with per-point clash
  status and nearest-neighbor coverage exports.

Validation uses notebook execution and real data rather than tests mirroring
configuration cells. Circle centers, filled BondFlow markers, and leader starts
must resolve to the same row; retain 25 model markers including six callouts.
Manual structure IDs with missing clash metrics or detected clashes fail with
actionable diagnostics. Coordinate exports use active arrays, not stale record
fields, after optional PCA refitting. Save figure settings and selected IDs with
each export for reproducibility.

## RFpeptide coverage audit

- 61 RFpeptide rows and 145 chemistry-filtered BondFlow rows share the current
  saved PCA coordinates. The nearest full-cohort BondFlow distance covers 25/61
  RF points within 0.10 PCA units and 36/61 within 0.15.
- The seven strictly clash-free BondFlow structures cover 2/61 RF points within
  0.10 and 12/61 within 0.15. Nearest clash-free examples are structure 181
  (0.0562), structure 11 (0.0833), and structure 274 (0.0934).
- The notebook can select BondFlow markers near KMeans regions of the RFpeptide
  cloud and exports row-wise distances. In the 50-marker exploratory view,
  46 markers have detected nonbonded clashes; these are hollow triangles.
  Periphery structures remain independently filtered to zero detected clashes.
- This selection reuses fixed PCA positions, so marker selection can reveal
  existing overlap but cannot fill regions where the BondFlow cohort has no
  points. The targeted and standard notebook exports are saved separately.
