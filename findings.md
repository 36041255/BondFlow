# Findings & Decisions

## Requirements
- Run local HighFold4 and Boltz-2 on the supplied PDB complex.
- Focus on whether cyclic-peptide `B:4 CYS` and PIN Cys form a disulfide.
- Report both model evidence and direct SG-SG geometry.

## Repository Findings
- `BondFlow/experiment/model_eval/boltz2_fold.py` supports a direct comparison between an unlinked prediction and a prediction conditioned on an explicit SG-SG bond.
- The Boltz-2 adapter defaults to protein chain `A`, peptide chain `B`, PIN Cys index `113`, and cyclic peptide input.
- The adapter emits `summary.csv` with confidence fields and the predicted `A:113 SG` to `B:4 SG` distance.
- HighFold4 support is implemented in `BondFlow/experiment/model_eval/highfold4.py` plus the setup/provenance patch in `setup_highfold4.py`.

## Structure Findings
- The input has five models.
- Chain `A` is the PIN protein and has Cys residues 57 and 113.
- Chain `B` is the cyclic peptide and has Cys residue 4.
- Primary candidate: `A:113 SG`–`B:4 SG`; control candidate: `A:57 SG`–`B:4 SG`.

## Evidence Standard
- A covalent disulfide requires compatible SG-SG geometry, typically near 2.0–2.2 Å for a modeled S-S bond; substantially larger distances argue against a formed bond.
- A linked model should be judged together with the unlinked model, confidence/interface metrics, and the direct SG-SG distance rather than by the constraint alone.

## Decisions
- Use the repository's existing adapters and environments rather than inventing a new runner.
- Preserve all model logs and summaries under a new output directory beside the input.
