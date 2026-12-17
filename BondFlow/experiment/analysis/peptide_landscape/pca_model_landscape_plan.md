# PCA model landscape — 2026-12-05

## Goal

Fit one pooled PCA to the 13,930-chain PDB reference, the newest BondFlow
post-refine batch, RFpeptide, and BoltzGen. Use balanced topology/C-alpha
features with `w=0.5`, display 25 deterministic representatives per generated
model, and render six structural callouts connected to the PCA map.

## Data policy

- PDB rows are reused from the corrected cache built with length 4–60 and
  100% standard amino-acid sequence filtering.
- BondFlow rows come from every `final_refined_structure_*.pdb` and its paired
  bond sidecar in `monomer_20261203/post_refine/`. Only rows passing the
  existing strict backbone, declared-bond geometry, endpoint, and topology
  chemistry checks enter the PCA cohort; all 512 candidates are retained in a
  separate export.
- RFpeptide and BoltzGen use the benchmark manifests. The PCA cohort retains
  only complete finite C-alpha traces with an explicit chemical-validity flag;
  all candidates and their topology flags remain available in the source
  manifests. Unknown RFpeptide topology is not relabelled as linear.

## Feature and figure policy

- Topology is the existing 209-dimensional bond fingerprint; structure is the
  full 133-dimensional C-alpha descriptor.
- Each block is standardized, balanced by pooled RMS, and multiplied by
  `sqrt(0.5)` before a two-component PCA. The resulting block energy fractions
  are checked and exported as 0.5/0.5.
- KMeans (`n_clusters=25`, `n_init=20`, seed 0) selects nearest observed points
  independently within each generated source. Six maximin-spread points are
  used for inset structures.
- PDB points use an opaque, muted multi-hue viridis beta1 palette. Model points use
  coral triangles (BondFlow), blue diamonds (RFpeptide), and muted purple
  squares (BoltzGen). Six BondFlow representatives are split between the left
  and right sides, three per side, with vertical ordering matched to the map.
  PyMOL 3.1 Cartoon renders use the open-source build, Baker-style smooth loops
  and ribbons, and sidechain sticks for declared covalent crosslinks. The PDB
  beta1 palette has a matching labeled discrete color gradient; opaque points
  prevent density overlap from creating darker colors through alpha stacking.
- Before selecting the six callouts, each BondFlow structure is checked for
  nonbonded heavy-atom contacts below 0.75 of the summed van der Waals radii;
  same/adjacent residues and declared covalent bonds are excluded. The six
  retained points maximize PCA spread within the clash-free candidate set.

## Output

`outputs/peptide_landscape_pca_models_20261205_final_valid/`

The strict run summary records 13,930 PDB rows, 145 BondFlow rows, 61 RFpeptide
rows, and 85 BoltzGen rows. PCA explained-variance ratios are 0.08895 and
0.06795. The final illustration reuses these PCA coordinates. The map and
structure figure are exploratory coverage visualizations; PCA area is not
itself a proof of design-space coverage.
