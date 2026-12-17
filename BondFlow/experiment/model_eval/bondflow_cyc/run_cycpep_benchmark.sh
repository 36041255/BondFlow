#!/bin/bash
# Batch run BondFlow cyclic-peptide redesign benchmark:
# 1) auto-generate per-PDB configs
# 2) sample batches across all generated configs using a shared GPU queue
#
# Example:
#   bash BondFlow/experiment/model_eval/bondflow_cyc/run_cycpep_benchmark.sh \
#     --env BondFlow \
#     --gpus cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7 \
#     --num-designs 8 \
#     --num-cycle 20 \
#     --inference-step 120 \
#     --length-range 8-16 \
#     --guidance-mode file \
#     --guidance-file /home/xjt/BondFlow/BondFlow/config/guidance_bond.yaml

set -euo pipefail

CASE_METADATA=""
RANDOM_BOND_SITES=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

PY_BUILD_CFG="${PROJECT_ROOT}/BondFlow/experiment/model_eval/bondflow_cyc/build_cycpep_benchmark_configs.py"

# Defaults
CONDA_ENV="BondFlow"
GPUS="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7"

INPUT_DIR="/data/public/BondFlow/Highfold_cycpep_benchmark/clean_pdbs"
TEMPLATE_CFG="${PROJECT_ROOT}/BondFlow/config/Keap1_cyc_design.yaml"
OUTPUT_CFG_DIR="/data/public/BondFlow/Highfold_cycpep_benchmark/bondflow_auto_configs"
OUTPUT_DESIGN_ROOT="/data/public/BondFlow/Highfold_cycpep_benchmark/bondflow_design_samelength_outputs3"

CHAIN_SELECT_RATIO="0.25"
HOTSPOT_MAX_TOTAL="6"
LENGTH_RANGE="8-16"
MATCH_LIGAND_LENGTH="true"

GUIDANCE_MODE="file"  # none | template | file
GUIDANCE_FILE="/home/xjt/BondFlow/BondFlow/config/guidance_bond.yaml"
CONDA_EXE="${BONDFLOW_CONDA_EXE:-conda}"

NUM_DESIGNS="8"
NUM_CYCLE="8"
INFERENCE_STEP="200"
SIDECHAIN_REFINE_STEPS="50"

ONLY_GENERATE="false"
SKIP_GENERATE="false"
SKIP_EXISTING="false"

print_help() {
  cat <<EOF
Usage:
  bash BondFlow/experiment/model_eval/bondflow_cyc/run_cycpep_benchmark.sh [options]

Options:
  --case-metadata <json>      Explicit peptide/receptor chains by target stem
  --random-bond-sites <json>  Optional untyped per-design random site policy
  --env <name>                 Conda env name (default: BondFlow)
  --gpus <device_list>         Device string for sample.py (default: cuda:0)
                               e.g. cuda:0 or cuda:0,cuda:1,...,cuda:7
  --input-dir <dir>            Benchmark PDB directory
  --template-cfg <yaml>        Template YAML
  --output-cfg-dir <dir>       Output folder for generated configs
  --output-design-root <dir>   Output root for generated structures
  --chain-select-ratio <f>     Multi-chain selection ratio (default: 0.25)
  --hotspot-max-total <int>    Max hotspots per case (default: 6)
  --length-range <x-y>         New peptide length range, e.g. 8-16
  --match-ligand-length        Force New_ length to equal original ligand length per PDB

  --guidance-mode <mode>       none | template | file (default: none)
  --guidance-file <yaml>       Required when guidance-mode=file
  --conda-exe <path>           Conda executable

  --num-designs <int>          Override inference.num_designs
  --num-cycle <int>            Override inference.num_cycle
  --inference-step <int>       Override inference.inference_step
  --sidechain-refine-steps <int>
                               Override inference.sidechain_refine_steps (default: 50)

  --only-generate-configs      Only generate YAML configs, do not run sample.py
  --skip-generate-configs      Skip config generation and only run existing YAMLs
  --skip-existing              Skip config if output pre_refine already exists
  -h, --help                   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-metadata) CASE_METADATA="$2"; shift 2 ;;
    --random-bond-sites) RANDOM_BOND_SITES="$2"; shift 2 ;;
    --env) CONDA_ENV="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --input-dir) INPUT_DIR="$2"; shift 2 ;;
    --template-cfg) TEMPLATE_CFG="$2"; shift 2 ;;
    --output-cfg-dir) OUTPUT_CFG_DIR="$2"; shift 2 ;;
    --output-design-root) OUTPUT_DESIGN_ROOT="$2"; shift 2 ;;
    --chain-select-ratio) CHAIN_SELECT_RATIO="$2"; shift 2 ;;
    --hotspot-max-total) HOTSPOT_MAX_TOTAL="$2"; shift 2 ;;
    --length-range) LENGTH_RANGE="$2"; shift 2 ;;
    --match-ligand-length) MATCH_LIGAND_LENGTH="true"; shift 1 ;;
    --guidance-mode) GUIDANCE_MODE="$2"; shift 2 ;;
    --guidance-file) GUIDANCE_FILE="$2"; shift 2 ;;
    --conda-exe) CONDA_EXE="$2"; shift 2 ;;
    --num-designs) NUM_DESIGNS="$2"; shift 2 ;;
    --num-cycle) NUM_CYCLE="$2"; shift 2 ;;
    --inference-step) INFERENCE_STEP="$2"; shift 2 ;;
    --sidechain-refine-steps) SIDECHAIN_REFINE_STEPS="$2"; shift 2 ;;
    --only-generate-configs) ONLY_GENERATE="true"; shift 1 ;;
    --skip-generate-configs) SKIP_GENERATE="true"; shift 1 ;;
    --skip-existing) SKIP_EXISTING="true"; shift 1 ;;
    -h|--help) print_help; exit 0 ;;
    *) echo "Unknown option: $1"; print_help; exit 1 ;;
  esac
done

if [[ "${GUIDANCE_MODE}" == "file" && -z "${GUIDANCE_FILE}" ]]; then
  echo "ERROR: --guidance-file is required when --guidance-mode file"
  exit 1
fi

echo "=============================================="
echo "BondFlow cyclic benchmark batch runner"
echo "=============================================="
echo "Conda env:            ${CONDA_ENV}"
echo "GPUs:                 ${GPUS}"
echo "Input dir:            ${INPUT_DIR}"
echo "Template cfg:         ${TEMPLATE_CFG}"
echo "Output cfg dir:       ${OUTPUT_CFG_DIR}"
echo "Output design root:   ${OUTPUT_DESIGN_ROOT}"
echo "Length range:         ${LENGTH_RANGE}"
echo "Match ligand length:  ${MATCH_LIGAND_LENGTH}"
echo "Chain select ratio:   ${CHAIN_SELECT_RATIO}"
echo "Hotspot max total:    ${HOTSPOT_MAX_TOTAL}"
echo "Guidance mode:        ${GUIDANCE_MODE}"
echo "Guidance file:        ${GUIDANCE_FILE:-<none>}"
echo "Num designs override: ${NUM_DESIGNS:-<template>}"
echo "Num cycle override:   ${NUM_CYCLE:-<template>}"
echo "Inference step ovrd:  ${INFERENCE_STEP:-<template>}"
echo "Sidechain refine:     ${SIDECHAIN_REFINE_STEPS:-<template>}"
echo "Only generate cfgs:   ${ONLY_GENERATE}"
echo "Skip generate cfgs:   ${SKIP_GENERATE}"
echo "Skip existing runs:   ${SKIP_EXISTING}"
echo "=============================================="

cd "${PROJECT_ROOT}"

if [[ "${SKIP_GENERATE}" != "true" ]]; then
  BUILD_ARGS=(
    --input_dir "${INPUT_DIR}"
    --template_cfg "${TEMPLATE_CFG}"
    --output_cfg_dir "${OUTPUT_CFG_DIR}"
    --output_design_root "${OUTPUT_DESIGN_ROOT}"
    --new_length_range "${LENGTH_RANGE}"
    --chain_select_ratio "${CHAIN_SELECT_RATIO}"
    --hotspot_max_total "${HOTSPOT_MAX_TOTAL}"
    --guidance_mode "${GUIDANCE_MODE}"
  )
  if [[ -n "${CASE_METADATA}" ]]; then
    BUILD_ARGS+=(--case_metadata "${CASE_METADATA}")
  fi
  if [[ -n "${RANDOM_BOND_SITES}" ]]; then
    BUILD_ARGS+=(--random-bond-sites "${RANDOM_BOND_SITES}")
  fi
  if [[ "${MATCH_LIGAND_LENGTH}" == "true" ]]; then
    BUILD_ARGS+=(--match_ligand_length)
  fi

  if [[ -n "${GUIDANCE_FILE}" ]]; then
    BUILD_ARGS+=(--guidance_file "${GUIDANCE_FILE}")
  fi
  if [[ -n "${NUM_DESIGNS}" ]]; then
    BUILD_ARGS+=(--num_designs "${NUM_DESIGNS}")
  fi
  if [[ -n "${NUM_CYCLE}" ]]; then
    BUILD_ARGS+=(--num_cycle "${NUM_CYCLE}")
  fi
  if [[ -n "${INFERENCE_STEP}" ]]; then
    BUILD_ARGS+=(--inference_step "${INFERENCE_STEP}")
  fi
  if [[ -n "${SIDECHAIN_REFINE_STEPS}" ]]; then
    BUILD_ARGS+=(--sidechain_refine_steps "${SIDECHAIN_REFINE_STEPS}")
  fi

  echo "[1/2] Generating benchmark configs..."
  "${CONDA_EXE}" run --no-capture-output -n "${CONDA_ENV}" \
    python -u "${PY_BUILD_CFG}" "${BUILD_ARGS[@]}"
else
  echo "[1/2] Skipped config generation."
fi

if [[ "${ONLY_GENERATE}" == "true" ]]; then
  echo "Done: configs generated only."
  exit 0
fi

echo "[2/2] Queueing all target batches..."
shopt -s nullglob
CFG_FILES=("${OUTPUT_CFG_DIR}"/*.yaml)
if [[ ${#CFG_FILES[@]} -eq 0 ]]; then
  echo "ERROR: no YAML configs found in ${OUTPUT_CFG_DIR}"
  exit 1
fi

TOTAL=${#CFG_FILES[@]}
IDX=0
QUEUED_CONFIGS=()
for CFG in "${CFG_FILES[@]}"; do
  IDX=$((IDX + 1))
  BASENAME="$(basename "${CFG}" .yaml)"
  OUT_DIR="${OUTPUT_DESIGN_ROOT}/${BASENAME}"
  PRE_DIR="${OUT_DIR}/pre_refine"

  if [[ "${SKIP_EXISTING}" == "true" && -d "${PRE_DIR}" ]]; then
    echo "[${IDX}/${TOTAL}] Skip ${BASENAME} (existing: ${PRE_DIR})"
    continue
  fi

  QUEUED_CONFIGS+=("${CFG}")
done

if [[ ${#QUEUED_CONFIGS[@]} -gt 0 ]]; then
  "${CONDA_EXE}" run --no-capture-output -n "${CONDA_ENV}" \
    python -u -m BondFlow.experiment.model_eval.bondflow_cyc.sample_pool \
      --devices "${GPUS}" "${QUEUED_CONFIGS[@]}"
fi

echo "All benchmark configs completed."
