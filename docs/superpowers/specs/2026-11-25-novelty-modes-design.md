# Novelty Search Modes

## Goal

Report two structural novelty metrics for every generated design without mixing
peptide-only and complex-search scores:

- `Peptide_Novelty`: extract the generated peptide chain and search it with
  Foldseek `easy-search`.
- `Complex_Peptide_Novelty`: search the complete generated complex with
  `easy-multimersearch`, then keep only the mapped peptide-chain `qtmscore`.

Both metrics use the maximum peptide qTM score per design and aggregate as
`1 - mean(max_qtm)`. A missing hit remains `no_hit` with a null metric. Search
errors and chain mapping errors remain separate error states. The optional
BondFlow training database remains independent from the reference database.

## Configuration

`metrics.novelty` configures the peptide-only metric. `metrics.complex_novelty`
configures the complex-context metric. Both accept `alignment_type` (default 2),
`ignore_same_id` (default true), `threads`, `sensitivity`, `max_seqs`, `evalue`,
and `tmscore_threshold`. The canonical cyclic benchmark enables both; either
can be disabled independently. Dataset-level `pdb_db` and `training_db`
overrides apply to both metrics.

## Execution

The peptide search writes a standalone one-chain PDB query for each design and
runs `easy-search` with `query,target,qtmscore,qlen`. The query identifier maps
to the design ID, and the parser validates qTM range and query length. The
complex search retains the existing chain remapping and runs
`easy-multimersearch` with the same chain-level output. Neither metric uses
`complexqtmscore`.

When `ignore_same_id` is enabled, target identifiers are normalized by removing
chain suffixes and common Foldseek/database separators. A hit is excluded only
when its normalized PDB identifier exactly matches the design's reference
identifier; unresolvable identifiers are retained and recorded in the search
metadata. This prevents accidental self-hit removal for unrelated names.

## Results and aggregation

Each design receives independent fields:

- `novelty_max_qtm`, `novelty_novelty`, `novelty_status`;
- `complex_novelty_max_qtm`, `complex_novelty_novelty`,
  `complex_novelty_status`.
- Both search results include `n_hits`, `excluded_hits`, and
  `unresolved_target_ids` for auditability.

Model summaries expose `Peptide_Novelty` and `Complex_Peptide_Novelty`, valid
counts, and per-status counts. `Novelty` remains as a compatibility alias for
`Peptide_Novelty`. Existing `training_novelty` remains attached to the
peptide-only metric. The existing `novelty_*` namespace remains the peptide-only
result namespace for backward compatibility. Result caches are keyed by metric
mode, so the two searches cannot reuse each other's output.

## Testing

Tests cover peptide-chain extraction, `easy-search` command construction,
alignment type 2, qTM and qlen validation, same-ID filtering, no-hit/error
states, independent complex metric dispatch, and aggregate column names. The
existing full-complex chain-specific tests remain in place.
