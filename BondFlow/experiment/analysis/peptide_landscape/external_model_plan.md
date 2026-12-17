# External model overlays — 2026-12-05

Goal: show existing APCyc and RFpeptide (`rfdiffusion_mpnn` benchmark output)
structures on the same pooled topology–structure UMAP as the PDB/BondFlow map.

1. [x] Locate manifests and audit source counts, chains, topology status, and
   structure availability.
2. [x] Import external manifests in parallel; preserve declared topology,
   chemical validity, and C-alpha geometry flags.
3. [x] Build a new pooled cache without modifying the PDB/BondFlow cache; fit
   the latest UMAP settings and render four-source markers/colors.
4. [x] Verify row alignment, source counts, finite coordinates, parameters,
   tests, and image output.

## Source policy

- `map_eligible` means status is `ok`, C-alpha count equals sequence length, and
  the 133D shape descriptor is finite. It intentionally allows topology
  `unknown`/`invalid` so raw model coverage is visible.
- `chemically_valid` is the existing strict local topology/backbone check and is
  retained as metadata. It does not silently remove map-eligible external rows.
- Unknown topology is never relabeled as linear. Empty bond lists therefore have
  beta1=0 only as a graph annotation; topology availability is reported separately.
- RFpeptide is the local label for the existing `rfdiffusion_mpnn` benchmark
  manifest; model_id and source manifest remain unchanged for provenance.

## Results

- 13,930 PDB + 77 BondFlow + 160 APCyc + 160 RFpeptide = 14,327 pooled rows.
- All 320 external rows have complete finite C-alpha traces.
- APCyc: 88 known, 72 invalid topology; 1 chemically valid by the strict local
  check. RFpeptide: 118 known, 42 unknown topology; 61 chemically valid.
- UMAP: n_neighbors=100, min_dist=0.3, spectral initialization, 800 epochs,
  topology weights 0.50/0.65/0.80, seeds 0/1/2.
- Main artifacts are under `outputs/peptide_landscape_with_models_20261205/`.

## Errors

- An exploratory stdin multiprocessing audit failed because Python spawn cannot
  import `<stdin>`; the module CLI was used instead and completed with 32 workers.
