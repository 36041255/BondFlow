#!/bin/bash
# DiffPepBuilder: De Novo 设计基准批处理
# 说明：
# - 从复合物 PDB 目录读取 2-3 链复合物，最短链视作 ligand
# - 多 GPU 并行（进程级），每个 PDB 生成若干条设计
# - 实际模型调用需在 design_de_novo_diffpepbuilder.py 内对接
#
# 用法示例：
#   bash BondFlow/experiment/model_eval/diffpepbuilder/run_diffpepbuilder_benchmark.sh \
#     --env diffpepbuilder \
#     --gpus 0,1,2,3 \
#     --input-dir /path/to/pdbs \
#     --out-root /path/to/out \
#     --num-designs 64

set -euo pipefail

CASE_METADATA=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PY_SCRIPT="${PROJECT_ROOT}/BondFlow/experiment/model_eval/diffpepbuilder/design_de_novo_diffpepbuilder.py"

# 默认参数
CONDA_ENV="diffpepbuilder"
GPUS="0,1,2,3,4,5,6,7"
INPUT_DIR="/data/public/BondFlow/Highfold_cycpep_benchmark/clean_pdbs/"
OUT_ROOT="/data/public/BondFlow/Highfold_cycpep_benchmark/diffpepbuilder_outputs"
NUM_DESIGNS=64
SAMPLES_PER_DESIGN=8
RECURSIVE_INPUT="false"
DIFFPEPBUILDER_ROOT="${BONDFLOW_SHARED_ROOT:-/home/public/BondFlow}/DiffPepBuilder"
KEEP_TMP="false"
ENABLE_SS_BOND="true"
MAX_SS_BOND=2
ENTROPY_THRESHOLD=0.01
LD_PRELOAD_LIB="/usr/lib/x86_64-linux-gnu/libstdc++.so.6"

print_help() {
  cat <<EOF
Usage:
  bash BondFlow/experiment/model_eval/diffpepbuilder/run_diffpepbuilder_benchmark.sh [options]

Options:
  --case-metadata <json>      Explicit peptide/receptor chains by target stem
  --env <name>           Conda 环境名 (默认: diffpepbuilder)
  --gpus <ids>           逗号分隔 GPU 列表 (默认: 0,1,2,3,4,5,6,7)
  --input-dir <dir>      复合物 PDB 目录（2-3 链，最短为 ligand）
  --out-root <dir>       输出根目录
  --num-designs <int>    每个 PDB 设计条数 (默认: 64)
  --samples-per-design <int> 每条设计采样的 backbone 候选数 (默认: 8)
  --diffpepbuilder-root  DiffPepBuilder 仓库根目录
  --disable-ssbond       关闭二硫键构建（默认开启）
  --max-ss-bond <int>    最大二硫键数量 (默认: 2)
  --entropy-threshold <f> SS 构建 entropy 阈值 (默认: 0.01)
  --recursive-input      递归搜集 PDB
  --keep-tmp             保留每个 design 中间文件（排查用）
  --ld-preload-lib <p>   指定 LD_PRELOAD 的 libstdc++ 路径
  -h, --help             显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-metadata) CASE_METADATA="$2"; shift 2 ;;
    --env) CONDA_ENV="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --input-dir) INPUT_DIR="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --num-designs) NUM_DESIGNS="$2"; shift 2 ;;
    --samples-per-design) SAMPLES_PER_DESIGN="$2"; shift 2 ;;
    --diffpepbuilder-root) DIFFPEPBUILDER_ROOT="$2"; shift 2 ;;
    --disable-ssbond) ENABLE_SS_BOND="false"; shift 1 ;;
    --max-ss-bond) MAX_SS_BOND="$2"; shift 2 ;;
    --entropy-threshold) ENTROPY_THRESHOLD="$2"; shift 2 ;;
    --recursive-input) RECURSIVE_INPUT="true"; shift 1 ;;
    --keep-tmp) KEEP_TMP="true"; shift 1 ;;
    --ld-preload-lib) LD_PRELOAD_LIB="$2"; shift 2 ;;
    -h|--help) print_help; exit 0 ;;
    *) echo "Unknown option: $1"; print_help; exit 1 ;;
  esac
done

echo "=============================================="
echo "DiffPepBuilder De Novo benchmark"
echo "=============================================="
echo "Conda env:     ${CONDA_ENV}"
echo "GPUs:          ${GPUS}"
echo "Input dir:     ${INPUT_DIR}"
echo "Output root:   ${OUT_ROOT}"
echo "Designs/PDB:   ${NUM_DESIGNS}"
echo "DPB root:      ${DIFFPEPBUILDER_ROOT}"
echo "Enable SSBond: ${ENABLE_SS_BOND}"
echo "Max SSBond:    ${MAX_SS_BOND}"
echo "Entropy thr:   ${ENTROPY_THRESHOLD}"
echo "Recursive:     ${RECURSIVE_INPUT}"
echo "Keep tmp:      ${KEEP_TMP}"
echo "LD_PRELOAD:    ${LD_PRELOAD_LIB}"
echo "=============================================="

cd "${PROJECT_ROOT}"
if [[ -n "${LD_PRELOAD_LIB}" && -f "${LD_PRELOAD_LIB}" ]]; then
  export LD_PRELOAD="${LD_PRELOAD_LIB}${LD_PRELOAD:+:${LD_PRELOAD}}"
else
  echo "WARNING: LD_PRELOAD lib not found, skip preload: ${LD_PRELOAD_LIB}"
fi
ARGS=(
  --input_dir "${INPUT_DIR}"
  --out_root "${OUT_ROOT}"
  --gpus "${GPUS}"
  --num_designs_per_target "${NUM_DESIGNS}"
  --samples_per_design "${SAMPLES_PER_DESIGN}"
  --diffpepbuilder_root "${DIFFPEPBUILDER_ROOT}"
  --max_ss_bond "${MAX_SS_BOND}"
  --entropy_threshold "${ENTROPY_THRESHOLD}"
)
if [[ -n "${CASE_METADATA}" ]]; then
  ARGS+=(--case_metadata "${CASE_METADATA}")
fi
if [[ "${RECURSIVE_INPUT}" == "true" ]]; then
  ARGS+=(--recursive_input)
fi
if [[ "${KEEP_TMP}" == "true" ]]; then
  ARGS+=(--keep_tmp)
fi
if [[ "${ENABLE_SS_BOND}" != "true" ]]; then
  ARGS+=(--disable_ss_bond)
fi

conda run --no-capture-output -n "${CONDA_ENV}" \
  python -u "${PY_SCRIPT}" "${ARGS[@]}"

echo "All tasks submitted. Check outputs under: ${OUT_ROOT}"

