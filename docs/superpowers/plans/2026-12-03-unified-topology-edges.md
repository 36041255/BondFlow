# Unified Topology Edge Matching

**Goal:** Include head-to-tail N–C closure edges in the same chemical, spacing,
and insertion/deletion matching as disulfide, isopeptide, and lactone edges.
The user approved this approach explicitly on 2026-12-03.

**Design:** Keep every declared covalent crosslink in the descriptor. Remove
the independent head-tail mismatch penalty. Preserve cyclic renumbering by
treating the head-tail edge as the whole-backbone seam with spacing `(0,1,0)`;
rotate sidechain edges relative to that seam, preserving atom/residue pairing.
Enumerate legal origins for cyclic descriptors, including unequal lengths.
The same bitmask minimum-edit matcher and bond-count normalization apply to
all edges. Existing configured weights and population filters remain fixed.
Add `cs_ged_unified_edges_v2` metadata so old scores remain identifiable.

**Scope:** `topology_metrics.py`, benchmark summary flattening, regression tests,
and benchmark documentation. Recalculate only topology in saved reference
metrics; preserve structural results and other evaluation artifacts. BoltzGen
historical chain identity problems remain excluded from conclusions.

## Tasks

- [x] Write regression tests for head-tail/disulfide substitution, the common
  insertion/deletion rule, chemical/spacing changes, cyclic renumbering with
  sidechain crosslinks, atom association, symmetry, and result versioning.
- [x] Run tests against the old implementation and confirm intended failures.
- [x] Implement unified edges, rotation handling, and version metadata.
- [x] Run topology/reference/workflow regressions and compilation checks.
- [x] Back up six existing model reference metrics and summaries, recompute
  topology against the identical reference set, and aggregate saved outputs.
- [x] Check unchanged structural metrics, fresh version metadata, numerical
  examples and old/new comparisons. Update docs and progress notes.

## Findings

- Previously head-tail edges were removed and represented by a boolean penalty
  of 1, separate from the unit insertion/deletion cost. This saturated the
  disulfide-to-head-tail distance at 1.
- CP-Composer has a configured 80/80 topology split; BondFlow has 160 records.
- BoltzGen's old metrics contain receptor-chain records; its ranking is not
  scientifically interpretable until chain mapping is repaired.

## Verification / Progress

Plan recorded before implementation. No default weights were changed.

- Red phase: 8 expected failures / 8 passes on the original implementation.
- Green phase: 20 focused tests passed. Random checks: 400 pairs symmetric,
  finite and bounded, 20 self-distances zero. Wider regressions are running.

- Final regression: 73 passed; compileall and git diff --check passed.
- Refreshed six available models; structural metrics, reference/generated counts
  and weights preserved exactly. DiffPepBuilder had no reference/design records.
- BondFlow Diversity 0.529127 -> 0.466607; CP-Composer 0.559917 -> 0.312341.
- Before/after outputs: outputs/topology_unified_edges_20261203/.
