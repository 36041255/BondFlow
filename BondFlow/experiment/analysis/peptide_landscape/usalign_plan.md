# US-align conformation axis and 0.5 Å redundancy removal

User approved replacing the structure descriptor distance with US-align and
requested whole-chain Cα RMSD <0.5 Å redundancy removal. Keep previous artifacts.

## Design and scope

- Work on the 3,130 constrained chains whose observed residues are all standard,
  using coordinate and exact full-chain RMSD caches from the audited extraction.
- Whole-chain redundancy: equal length, proper-rotation Kabsch, no reversal;
  optimize cyclic shifts only when both backbones have explicit head-to-tail bonds.
  Greedy representatives in global row order; every member lies strictly below
  0.5 Å of its representative (avoid transitive connected-component chaining).
- Pool both sources to fit one conformation coordinate per structural cluster.
  Retain source and typed topology membership. Plot once per source/topology/
  structural-cluster tuple; export all members and clusters. This preserves
  distinct topology–conformation combinations while removing repeated ones.
- Keep the existing constrained topology x coordinates. Align isolated peptide
  Cα traces using the actual US-align binary, not the tmtools TM-align substitute.
- Symmetric input dissimilarity: 1 - mean(TM normalized by each full chain length).
  Save alignment coverage and RMSD. Circular-permutation support must be verified
  from actual binary help. Preserve backbone order; do not use arbitrary residue
  permutations or mirror fits. No short-peptide fold thresholds.
- Exact all-pairs US-align on geometric representatives, CPU process batches,
  provenance-validated checkpoints, finite/symmetric matrix validation, then
  UMAP(metric=precomputed, n_components=1) jointly across sources.
- The new constrained conformation axis does not share the old all-chain linear
  y coordinate. Keep the old linear panel only as explicitly separate context,
  or omit it in the main replacement figure; never imply shared coordinates.

## Tasks

- [x] Build/pin US-align, verify parameters and run representative timing/sanity.
- [x] Write meaningful tests for threshold/greedy clustering, membership,
  output parsing and input dissimilarity; observe failures before implementation.
- [x] Implement extraction-from-audit, clustering, checkpointed US-align batches,
  matrix assembly and pooled precomputed UMAP with exports.
- [x] Run complete representative comparisons in CPU parallel; inspect failures,
  symmetric matrix, UMAP neighbor retention and seeds; render PNG/PDF.
- [x] Inspect representative structures, document exact counts and limitations,
  verify tests/provenance/checkpoints and provide figure links.

No upstream model code or previous landscape artifacts will be changed.
