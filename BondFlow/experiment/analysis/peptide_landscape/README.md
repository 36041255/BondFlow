# Split topology–conformation landscape

`split_linear.py` plots the corrected cached PDB reference and BondFlow designs:

- **Main panel:** peptides with extra covalent bonds; x is topology UMAP(1),
  y is Cα-conformation UMAP(1).
- **Linear panel:** peptides without extra covalent bonds; source-normalized
  conformation histograms on exactly the same y axis.

Topology is refitted on the 3,322 constrained rows pooled across sources, using
the existing 209-dimensional fingerprints, StandardScaler, and UMAP(1).
`unique=True` preserves identical coordinates for identical fingerprints. No
jitter is applied. Discrete fingerprints can therefore still produce vertical
bands among constrained peptides.

The conformation coordinate is reused **without any change** from the previous
UMAP fitted to all 15,037 rows using their cached 67-dimensional features.
The panels thus share conformation coordinates. The topology x axis is a new
fit and should not be compared numerically with the previous all-peptide x axis.

The cache SHA256 checksums are validated against the previous UMAP metadata.
Coordinates are aligned by global `row_index`, because BondFlow design IDs can
repeat across different targets. Linear rows have NaN (NPZ) or blank (CSV) x.

## Run

With numpy, matplotlib, scikit-learn, umap-learn, numba, and threadpoolctl installed:

```bash
python BondFlow/experiment/analysis/peptide_landscape/split_linear.py \
  --compare --workers 6
```

In the current workspace the extra UMAP packages are available in a temporary
dependency directory:

```bash
PYTHONPATH=/tmp/bondflow_peptide_landscape_umap \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
/home/miniconda3/miniconda3/bin/python \
  BondFlow/experiment/analysis/peptide_landscape/split_linear.py \
  --compare --workers 6
```

`--compare` runs neighbors 15/30 × seeds 0/1/2 as six independent CPU processes.
The main figure always uses neighbors=30, seed=0, min_dist=0.1, Euclidean metric,
random initialization and the legacy UMAP layout (explicit compatibility option
when available). Each fit uses one thread to keep fixed-seed results reproducible
and avoid multiplying BLAS threads. Without `--compare`, only the main fit runs.
The dataset does not need to be rescanned.

Defaults:

- Input: `outputs/peptide_landscape_corrected_20261126/`
- Shared y: `umap_separate_axes/axes_n30_seed0.npz` below the input directory
- New output: `umap_split_linear/` below the input directory

`--cache-root`, `--reuse-axes`, `--output-dir`, and `--bins` override these defaults.
All input caches and earlier figure artifacts are read-only to this script.

## Interpretation

| Source | Constrained | Linear | Total |
| --- | ---: | ---: | ---: |
| PDB reference | 2,542 | 11,388 | 13,930 |
| BondFlow | 780 | 327 | 1,107 |

This is a PDB-derived reference, not a verified collection of exclusively
biosynthetic natural peptides. Existing filtering checks local backbone/bond
geometry and typed chemical-graph consistency; the figure adds no stability or
experimental validation. One-dimensional UMAP axes describe neither novelty nor
physical distance. Their ordering, direction and spacing are arbitrary; visual
area alone does not establish coverage. Histogram densities integrate to one
separately within each source, and panel labels report the actual sample counts.

## Verify

```bash
PYTHONPATH=/tmp/bondflow_peptide_landscape_umap \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
/home/miniconda3/miniconda3/bin/python -m pytest -q \
  BondFlow/tests/test_split_linear_landscape.py
```

## Audit of horizontal conformation bands (2026-11-30)

The original coordinates were checked using:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/miniconda3/miniconda3/bin/python -m \
  BondFlow.experiment.analysis.peptide_landscape.audit_conformation_bands --workers 24

# Optional independent structural-correspondence validation (requires tmtools):
PYTHONPATH=/tmp/bondflow_landscape_audit_tools \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/miniconda3/miniconda3/bin/python -m \
  BondFlow.experiment.analysis.peptide_landscape.validate_band_alignment --workers 24
```

New outputs are in `conformation_band_audit/` under the corrected cache directory.
The audit extracts every constrained chain, reproduces the cached descriptor,
compares all equal-length pairs, and renders deliberately chosen illustrative
superpositions and distance-map differences. Fixed-order RMSD and long-range
distance RMS differences use Å; head-to-tail cyclic pairs allow cyclic shifts
but no reversal. The supplementary alignment sample uses seed 20261130 with up
to 200 close-y pairs per source-pair category and length/source-matched far-y
controls. Neither ordered RMSD nor TM-score is treated as a universal fold
classifier for short peptides.

**Reference-filter correction:** observed residue-name checks found modified
residues in 192 of the 2,542 constrained PDB reference chains. The previous
canonical-sequence criterion did not enforce canonical observed residue names.
The strict standard-residue constrained subset is 2,350 PDB + 780 BondFlow.
The audit reports this subset separately and saves all flags; original figures
and input caches retain their original definitions and are not overwritten.
This audit does not establish a strict-residue count for the linear reference
chains, whose original structures were outside the coordinate audit.

The 67D conformation descriptor contains four 16-bin distance histograms for
sequence separations 1–4 plus normalized covariance eigenvalues. It omits
longer-range distance blocks and residue-specific contact patterns. The audit
confirms that both genuinely similar structures and different conformations can
occupy almost the same scalar height. Improve the representation before using
this projection to argue structural equivalence or distinguishable coverage.

## US-align conformation axis and 0.5 Å structure redundancy removal

`usalign_landscape.py` consumes the audited constrained-coordinate/pair cache.
It filters out the 192 observed noncanonical-residue PDB chains and removes
whole-chain structural redundancy at **Cα RMSD strictly below 0.5 Å**. Only equal
lengths are compared under this criterion. Proper rigid-body rotation is allowed;
cyclic shifts are permitted when both peptides have explicit head-to-tail closure.
Representatives are selected greedily by global row order. Members map to their
closest already selected representative, so every member directly satisfies the
threshold; transitive chains of similarity do not merge distant structures.

The 3,130 chains yield 2,268 geometry representatives. US-align version 20261019
compares all 2,570,778 representative pairs using full monomeric structure search;
native circular-permutation mode (`-mm 3`) is used only for two closed backbones.
The native `-dirpair` mode batches 1,000 pairs per process task, avoiding millions
of executable startups. No `-fast`, mirror, flexible, or arbitrary nonsequential
residue-order modes are used.

The input dissimilarity is `1 - (TM1 + TM2) / 2`, where TM1 and TM2 are normalized
by the full lengths of the two chains. It is symmetric by construction (each pair
is computed once, then mirrored) and is not asserted to satisfy the triangle
inequality. Both length-normalized scores, aligned residue counts and RMSD are
saved in the batch checkpoints. Partial alignments must be interpreted with
coverage; short-peptide TM scores do not inherit universal protein thresholds.

This matrix directly drives UMAP with `metric=precomputed`, one component,
neighbors=30, min_dist=0.1, random initialization, and seeds 0/1/2. The topology
axis is preserved from the previous constrained plot. The new structure axis is
fitted only to the geometry representatives, so the earlier linear-peptide side
panel **cannot share this new y axis**. The new main figure covers constrained
peptides; all previous linear figures remain available unchanged.

To preserve different chemical topologies attached to the same conformation,
display one point per **source / typed topology signature / geometry cluster**.
There are 1,530 PDB and 764 BondFlow combinations (2,294 total), drawn from 2,268
geometry representatives. The retained members, cluster representatives and
direct RMSD-to-representative values are exported. This is not sequence dedup.

The main joint UMAP colors each point by the residue-level independent cycle
rank (the first Betti number, `beta1 = E - V + C`) and uses marker shape for the
source: circles are PDB reference chains and triangles are BondFlow. The peptide
backbone is included in the graph, so a linear chain has `beta1 = 0`, one
head-to-tail closure or one crosslink has `beta1 = 1`, and each additional
independent crosslink increases the value by one. This is a discrete loop-count
annotation, not a complete topology descriptor: bond type, normalized endpoints,
crossing/nesting pattern and three-dimensional threading remain separate
features. The constrained main panel currently has beta1 values 1--7; linear
chains remain in the separate linear panel.

Run with an actual US-align executable (the completed output also preserves the
binary, source tarball, and SHA256 build provenance in `usalign_rmsd05/tools/`):

```bash
PYTHONPATH=/tmp/bondflow_peptide_landscape_umap \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
/home/miniconda3/miniconda3/bin/python -m \
  BondFlow.experiment.analysis.peptide_landscape.usalign_landscape \
  --usalign outputs/peptide_landscape_corrected_20261126/usalign_rmsd05/tools/USalign \
  --workers 48
```

`--pilot 24` runs the first 24 batches. Resume by omitting `--pilot`. The same
output directory requires exactly the same source/binary checksums, threshold,
representatives and batch size. Checkpoints are written atomically after score
rows and pair identifiers validate. Use `--output-dir` for a new configuration.
Use `--replot` without `--usalign` to regenerate the figures from the saved
US-align matrix and UMAP axes without rerunning pairwise alignments.

The 1D US-align projection still overlaps conformations. Fifteen-neighbor
retention is approximately 21–23% across seeds; scatter area remains unsuitable
as a coverage metric. Region labels are exploratory KMeans of standardized plot
coordinates and are only used to select representative structures, not to define
validated conformation classes.

## Joint embedding topology-weight comparison (2026-12-03)

`joint_weight_sweep.py` fits a joint 2D embedding, combining the 209D topology
fingerprint with the complete historical 133D shape descriptor. It uses the
corrected 15,037-row cache (13,930 PDB + 1,107 BondFlow), rather than the legacy
17,711-row length-80 cohort. Full shape descriptors are extracted by source
file with CPU processes. Their shared 67D subset must reproduce the corrected
cache before any embedding is fitted. Length and radius of gyration remain
part of this full shape descriptor, as in the original joint route.

After per-column standardization, each block is divided by the square root of
its total variance. Concatenate `sqrt(w)*T` and `sqrt(1-w)*S`, so the requested
weight measures the topology fraction of pooled mean squared distances. The
`legacy` option preserves the historical column-only standardization, where
different numbers of varying columns affect the effective contribution.

```bash
PYTHONPATH=/tmp/bondflow_peptide_landscape_umap \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
/home/miniconda3/miniconda3/bin/python -m \
  BondFlow.experiment.analysis.peptide_landscape.joint_weight_sweep \
  --workers 32 --fit-workers 6
```

Default output: `joint_topology_weight_20261203/` under the corrected cache.
UMAP fits weights 0.50/0.65/0.80 with seeds 0/1/2; the historical spectral
route is also fitted at seed 0. Any disconnected-graph PCA fallback is clearly
reported in metadata and figure titles. Both axes in every joint plot mix
topology and conformation. Colors indicate beta1 and markers identify sources.
Neighborhood diagnostics report both topology and shape disagreement, over
all rows and separately over constrained rows. They are descriptive fidelity
measures; plot area is not a coverage statistic. Existing outputs are preserved.
