#!/bin/bash
# Multi-GPU cyclic binder design benchmark runner using ColabDesign AfDesign.
#
# Example:
#   bash BondFlow/experiment/model_eval/afcycdesign/run_colabdesign_cycpep_benchmark.sh \
#     --env BondFlow \
#     --gpus 0,1,2,3 \
#     --num-designs 8

set -euo pipefail

CASE_METADATA=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PY_SCRIPT="${PROJECT_ROOT}/BondFlow/experiment/model_eval/afcycdesign/design_cyclic_binders_colabdesign.py"

CONDA_ENV="BondFlow"
GPUS="0,1,2,3,4,5,6,7"
INPUT_DIR="/data/public/BondFlow/Highfold_cycpep_benchmark/clean_pdbs/"
OUT_ROOT="/data/public/BondFlow/Highfold_cycpep_benchmark/colabdesign_cyclic_binders"
AF_PARAMS_DIR="/data/public/AF2/params/"
COLABDESIGN_ROOT="${PROJECT_ROOT}/ColabDesign-main"
CONDA_EXE="${BONDFLOW_CONDA_EXE:-conda}"
NUM_DESIGNS=8

print_help() {
  cat <<EOF
Usage:
  bash BondFlow/experiment/model_eval/afcycdesign/run_colabdesign_cycpep_benchmark.sh [options]

Options:
  --case-metadata <json>      Explicit peptide/receptor chains by target stem
  --env <name>               Conda env name (default: BondFlow)
  --gpus <ids>               Comma-separated GPU ids (default: 0,1,2,3,4,5,6,7)
  --input-dir <dir>          Benchmark PDB directory
  --out-root <dir>           Output directory root
  --af-params-dir <dir>      AF2 params directory
  --colabdesign-root <dir>   ColabDesign repo root
  --conda-exe <path>         Conda executable
  --num-designs <int>        Designs per PDB (default: 8)
  -h, --help                 Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-metadata) CASE_METADATA="$2"; shift 2 ;;
    --env) CONDA_ENV="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --input-dir) INPUT_DIR="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --af-params-dir) AF_PARAMS_DIR="$2"; shift 2 ;;
    --colabdesign-root) COLABDESIGN_ROOT="$2"; shift 2 ;;
    --conda-exe) CONDA_EXE="$2"; shift 2 ;;
    --num-designs) NUM_DESIGNS="$2"; shift 2 ;;
    -h|--help) print_help; exit 0 ;;
    *) echo "Unknown option: $1"; print_help; exit 1 ;;
  esac
done

echo "=============================================="
echo "ColabDesign cyclic binder benchmark"
echo "=============================================="
echo "Conda env:        ${CONDA_ENV}"
echo "GPUs:             ${GPUS}"
echo "Input dir:        ${INPUT_DIR}"
echo "Output root:      ${OUT_ROOT}"
echo "AF params:        ${AF_PARAMS_DIR}"
echo "ColabDesign root: ${COLABDESIGN_ROOT}"
echo "Designs/PDB:      ${NUM_DESIGNS}"
echo "=============================================="

cd "${PROJECT_ROOT}"
CASE_ARGS=()
if [[ -n "${CASE_METADATA}" ]]; then
  CASE_ARGS+=(--case_metadata "${CASE_METADATA}")
fi
"${CONDA_EXE}" run --no-capture-output -n "${CONDA_ENV}" \
  python -u "${PY_SCRIPT}" \
    --input_dir "${INPUT_DIR}" \
    --out_root "${OUT_ROOT}" \
    --af_params_dir "${AF_PARAMS_DIR}" \
    --colabdesign_root "${COLABDESIGN_ROOT}" \
    --gpus "${GPUS}" \
    --num_designs_per_target "${NUM_DESIGNS}" \
    --position_mode hotspot \
    --optimizer pssm_semigreedy \
    --soft_iters 120 \
    --hard_iters 32 \
    --tries 10 \
    --num_models 2 \
    --num_recycles 0 \
    --gd_method sgd \
    --learning_rate 0.1 \
    --norm_seq_grad \
    --plddt_weight 0.1 \
    --i_con_weight 1.0 \
    --i_pae_weight 0.1 \
    --con_weight 0.0 "${CASE_ARGS[@]}"

