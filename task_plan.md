# Task Plan: PIN1-Cyclic-Peptide Disulfide Detection

## Goal
Run the local HighFold4 and Boltz-2 workflows on the supplied PIN1-cyclic-peptide complex and determine whether the peptide Cys forms a disulfide bond with PIN Cys, with explicit geometry and model-confidence evidence.

## Current Phase
Phase 1

## Phases
### Phase 1: Requirements & Discovery
- [x] Identify the input structure and chain/Cys topology
- [x] Locate local HighFold4 and Boltz-2 adapters
- [ ] Document runtime and input requirements
- **Status:** in_progress

### Phase 2: Planning & Structure
- [ ] Select the principal Cys pair and control pair
- [ ] Prepare model-specific input specifications
- [ ] Record decisions and assumptions
- **Status:** pending

### Phase 3: Model Runs
- [ ] Run HighFold4 on unlinked and linked hypotheses
- [ ] Run Boltz-2 on unlinked and linked hypotheses
- [ ] Preserve logs and generated structures
- **Status:** pending

### Phase 4: Testing & Verification
- [ ] Measure SG-SG distances in all input and predicted models
- [ ] Compare confidence/interface metrics and model rankings
- [ ] Verify outputs are complete and interpretable
- **Status:** pending

### Phase 5: Delivery
- [ ] Summarize whether the disulfide is supported
- [ ] Report exact output paths and limitations
- **Status:** pending

## Key Questions
1. Which PIN Cys is intended for the peptide Cys: `A:113` or `A:57`?
2. Can the local HighFold4 and Boltz-2 environments run on the available A100 GPUs?
3. Do geometry, confidence, and linked-vs-unlinked model comparisons agree?

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Use `A:113–B:4` as the primary pair | The local Boltz-2 adapter is explicitly designed around PIN1 pocket Cys 113. |
| Also inspect `A:57–B:4` | The PDB contains a second PIN Cys and its proximity must be ruled out. |
| Compare bonded and unbonded hypotheses | A forced-bond prediction alone cannot establish that the input structure supports the bond. |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| Initial skill path was incorrect | 1 | Located the skill under `/home/xjt/.codex/skills/using-superpowers/`. |

## Notes
- Input: `/home/xjt/BondFlow/BondFlow/experiment/cyclize/PIN1/BOLZT-2_CHECHK/final_refined_structure_50207_relaxed_afcycdesign_multimodel.pdb`
- Input contains five `MODEL` records.
- Observed Cys residues: `A:57`, `A:113`, and `B:4`.
