#!/bin/bash
# RFdiffusion + ProteinMPNN(LigandMPNN) baseline batch runner.
#
# It exports designed structures:
#   <out_root>/<benchmark_name>/design_XXX_seedYYY.pdb
#
# Example:
#   bash BondFlow/experiment/model_eval/rfdiffusion_mpnn/run_rfdiffusion_mpnn_benchmark.sh \
#     --input-dir /data/public/BondFlow/Highfold_cycpep_benchmark/clean_pdbs \
#     --out-root /data/public/BondFlow/Highfold_cycpep_benchmark/rfdiffusion_mpnn_outputs \
#     --gpus 0,1,2,3 \
#     --num-designs 8

set -euo pipefail

CASE_METADATA=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PY_SCRIPT="${PROJECT_ROOT}/BondFlow/experiment/model_eval/rfdiffusion_mpnn/design_cyclic_peptides_rfdiffusion_mpnn.py"

# Defaults
INPUT_DIR="/data/public/BondFlow/Highfold_cycpep_benchmark/clean_pdbs"
OUT_ROOT="/data/public/BondFlow/Highfold_cycpep_benchmark/rfdiffusion_mpnn_outputs"

RFDIFF_REPO="/home/public/RFdiffusion"
LIGANDMPNN_REPO="/home/public/LigandMPNN"
RFDIFF_ENV="rfdiff_env"
MPNN_ENV="ligandmpnn_env"
GPUS="0,1,2,3,4,5,6,7"

NUM_DESIGNS=8
MPNN_BATCH_SIZE=1
MPNN_NUMBER_OF_BATCHES=1
MPNN_PACK_SIDE_CHAINS="true"
MPNN_PACKS_PER_DESIGN=1
MPNN_CHECKPOINT_PATH_SC=""
MPNN_PACK_WITH_LIGAND_CONTEXT=0
SEED=2026
DIFFUSER_T=50
RF_CONFIG_NAME="base"
RF_CKPT_OVERRIDE_PATH=""
RF_CYCLIC="true"
RF_CYC_CHAINS="a"

RECURSIVE_INPUT="false"
SKIP_EXISTING="false"
MAX_PARALLEL_CASES=""

print_help() {
  cat <<EOF
Usage:
  bash BondFlow/experiment/model_eval/rfdiffusion_mpnn/run_rfdiffusion_mpnn_benchmark.sh [options]

Options:
  --case-metadata <json>      Explicit peptide/receptor chains by target stem
  --input-dir <dir>            Benchmark PDB directory
  --out-root <dir>             Output root directory
  --rfdiff-repo <dir>          RFdiffusion repo path
  --ligandmpnn-repo <dir>      LigandMPNN repo path
  --rfdiff-env <name>          Conda env for RFdiffusion (default: rfdiff_env)
  --mpnn-env <name>            Conda env for LigandMPNN (default: ligandmpnn_env)
  --gpus <ids>                 Comma-separated GPU ids (default: 0,1,2,3,4,5,6,7)
  --num-designs <int>          Designs per benchmark target (default: 8)
  --mpnn-batch-size <int>      LigandMPNN --batch_size (default: 1)
  --mpnn-number-of-batches <n> LigandMPNN --number_of_batches per RF backbone (default: 1)
  --mpnn-pack-side-chains      Enable LigandMPNN sidechain packing (default: on)
  --no-mpnn-pack-side-chains   Disable LigandMPNN sidechain packing
  --mpnn-packs-per-design <n>  LigandMPNN --number_of_packs_per_design (default: 1)
  --mpnn-checkpoint-path-sc <p> Optional LigandMPNN sidechain packer checkpoint
  --mpnn-pack-with-ligand-context <0|1> LigandMPNN --pack_with_ligand_context (default: 0)
  --seed <int>                 Global seed (default: 2026)
  --diffuser-t <int>           RFdiffusion diffuser.T (default: 50)
  --rf-config-name <name>      RFdiffusion config-name (default: base)
  --rf-ckpt-override <path>    Optional RF checkpoint override path
  --rf-cyclic                  Enable RFpeptides macrocycle mode (default: on)
  --no-rf-cyclic               Disable RFpeptides macrocycle mode
  --rf-cyc-chains <str>        inference.cyc_chains, e.g. "a" (default: a)
  --max-parallel-cases <n>     Max benchmark cases to run in parallel (default: number of GPUs)
  --recursive-input            Recursively search input dir for .pdb
  --skip-existing              Skip case when enough designs already exist
  -h, --help                   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-metadata) CASE_METADATA="$2"; shift 2 ;;
    --input-dir) INPUT_DIR="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --rfdiff-repo) RFDIFF_REPO="$2"; shift 2 ;;
    --ligandmpnn-repo) LIGANDMPNN_REPO="$2"; shift 2 ;;
    --rfdiff-env) RFDIFF_ENV="$2"; shift 2 ;;
    --mpnn-env) MPNN_ENV="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --num-designs) NUM_DESIGNS="$2"; shift 2 ;;
    --mpnn-batch-size) MPNN_BATCH_SIZE="$2"; shift 2 ;;
    --mpnn-number-of-batches) MPNN_NUMBER_OF_BATCHES="$2"; shift 2 ;;
    --mpnn-pack-side-chains) MPNN_PACK_SIDE_CHAINS="true"; shift 1 ;;
    --no-mpnn-pack-side-chains) MPNN_PACK_SIDE_CHAINS="false"; shift 1 ;;
    --mpnn-packs-per-design) MPNN_PACKS_PER_DESIGN="$2"; shift 2 ;;
    --mpnn-checkpoint-path-sc) MPNN_CHECKPOINT_PATH_SC="$2"; shift 2 ;;
    --mpnn-pack-with-ligand-context) MPNN_PACK_WITH_LIGAND_CONTEXT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --diffuser-t) DIFFUSER_T="$2"; shift 2 ;;
    --rf-config-name) RF_CONFIG_NAME="$2"; shift 2 ;;
    --rf-ckpt-override) RF_CKPT_OVERRIDE_PATH="$2"; shift 2 ;;
    --rf-cyclic) RF_CYCLIC="true"; shift 1 ;;
    --no-rf-cyclic) RF_CYCLIC="false"; shift 1 ;;
    --rf-cyc-chains) RF_CYC_CHAINS="$2"; shift 2 ;;
    --max-parallel-cases) MAX_PARALLEL_CASES="$2"; shift 2 ;;
    --recursive-input) RECURSIVE_INPUT="true"; shift 1 ;;
    --skip-existing) SKIP_EXISTING="true"; shift 1 ;;
    -h|--help) print_help; exit 0 ;;
    *) echo "Unknown option: $1"; print_help; exit 1 ;;
  esac
done

echo "=============================================="
echo "RFdiffusion + ProteinMPNN baseline runner"
echo "=============================================="
echo "Input dir:             ${INPUT_DIR}"
echo "Out root:              ${OUT_ROOT}"
echo "RFdiff repo:           ${RFDIFF_REPO}"
echo "LigandMPNN repo:       ${LIGANDMPNN_REPO}"
echo "RFdiff env:            ${RFDIFF_ENV}"
echo "MPNN env:              ${MPNN_ENV}"
echo "GPUs:                  ${GPUS}"
echo "Designs per target:    ${NUM_DESIGNS}"
echo "MPNN batch size:       ${MPNN_BATCH_SIZE}"
echo "MPNN number batches:   ${MPNN_NUMBER_OF_BATCHES}"
echo "MPNN pack sidechains:  ${MPNN_PACK_SIDE_CHAINS}"
echo "MPNN packs/design:     ${MPNN_PACKS_PER_DESIGN}"
echo "MPNN sc checkpoint:    ${MPNN_CHECKPOINT_PATH_SC:-<default>}"
echo "MPNN ligand context:   ${MPNN_PACK_WITH_LIGAND_CONTEXT}"
echo "Seed:                  ${SEED}"
echo "diffuser.T:            ${DIFFUSER_T}"
echo "RF config-name:        ${RF_CONFIG_NAME}"
echo "RF ckpt override:      ${RF_CKPT_OVERRIDE_PATH:-<default>}"
echo "RF cyclic mode:        ${RF_CYCLIC}"
echo "RF cyc_chains:         ${RF_CYC_CHAINS}"
echo "Max parallel cases:    ${MAX_PARALLEL_CASES:-<auto by GPUs>}"
echo "Recursive input:       ${RECURSIVE_INPUT}"
echo "Skip existing:         ${SKIP_EXISTING}"
echo "=============================================="

cd "${PROJECT_ROOT}"

ARGS=(
  --input_dir "${INPUT_DIR}"
  --out_root "${OUT_ROOT}"
  --rfdiff_repo "${RFDIFF_REPO}"
  --ligandmpnn_repo "${LIGANDMPNN_REPO}"
  --rfdiff_env "${RFDIFF_ENV}"
  --mpnn_env "${MPNN_ENV}"
  --gpus "${GPUS}"
  --num_designs_per_target "${NUM_DESIGNS}"
  --mpnn_batch_size "${MPNN_BATCH_SIZE}"
  --mpnn_number_of_batches "${MPNN_NUMBER_OF_BATCHES}"
  --mpnn_packs_per_design "${MPNN_PACKS_PER_DESIGN}"
  --mpnn_pack_with_ligand_context "${MPNN_PACK_WITH_LIGAND_CONTEXT}"
  --seed "${SEED}"
  --diffuser_T "${DIFFUSER_T}"
  --rf_config_name "${RF_CONFIG_NAME}"
  --rf-cyc-chains "${RF_CYC_CHAINS}"
)
if [[ -n "${CASE_METADATA}" ]]; then
  ARGS+=(--case_metadata "${CASE_METADATA}")
fi
if [[ -n "${RF_CKPT_OVERRIDE_PATH}" ]]; then
  ARGS+=(--rf_ckpt_override_path "${RF_CKPT_OVERRIDE_PATH}")
fi
if [[ -n "${MPNN_CHECKPOINT_PATH_SC}" ]]; then
  ARGS+=(--mpnn_checkpoint_path_sc "${MPNN_CHECKPOINT_PATH_SC}")
fi
if [[ "${MPNN_PACK_SIDE_CHAINS}" == "true" ]]; then
  ARGS+=(--mpnn_pack_side_chains)
else
  ARGS+=(--no-mpnn-pack-side-chains)
fi
if [[ "${RF_CYCLIC}" == "true" ]]; then
  ARGS+=(--rf-cyclic)
else
  ARGS+=(--no-rf-cyclic)
fi
if [[ -n "${MAX_PARALLEL_CASES}" ]]; then
  ARGS+=(--max_parallel_cases "${MAX_PARALLEL_CASES}")
fi

if [[ "${RECURSIVE_INPUT}" == "true" ]]; then
  ARGS+=(--recursive_input)
fi
if [[ "${SKIP_EXISTING}" == "true" ]]; then
  ARGS+=(--skip_existing)
fi

python -u "${PY_SCRIPT}" "${ARGS[@]}"

echo "Done. Outputs are under: ${OUT_ROOT}"

