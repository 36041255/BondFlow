#!/usr/bin/env bash
#SBATCH --job-name=mc4r5-screen
#SBATCH --nodes=5
#SBATCH --partition=V100
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --chdir=/home/xjt/BondFlow
#SBATCH --output=/home/xjt/BondFlow/outputs/slurm_mc1r5_screen.%j.out
#SBATCH --error=/home/xjt/BondFlow/outputs/slurm_mc1r5_screen.%j.err
#SBATCH --no-requeue

# Submit from any host with sbatch access:
# sbatch /home/xjt/BondFlow/BondFlow/experiment/analysis/run_knottin_pipeline.sh
# Continue an existing run (same node/CPU topology; original science settings):
# sbatch --export=ALL,RESUME_OUTPUT_DIR=/path/to/job_155302 /path/to/run_knottin_pipeline.sh
# Each V100 node gets one CPU-only worker. No GPU is requested or used.
# Change --nodes above to change the number of worker nodes.
set -Eeuo pipefail

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

[[ -n "${SLURM_JOB_ID:-}" ]] || fail "Submit with sbatch: sbatch $0"
V100_NODES="${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-}}"
[[ "$V100_NODES" =~ ^[1-9][0-9]*$ ]] || fail "Missing Slurm V100 node count"
[[ "${SLURM_CPUS_PER_TASK:-32}" == 32 ]] || fail "V100 workers require 32 CPUs/task"

PROJECT_ROOT="${BOND_FLOW_ROOT:-/home/xjt/BondFlow}"
PIPELINE_SCRIPT="${PROJECT_ROOT}/BondFlow/experiment/analysis/knottin_pipeline.py"
DISTRIBUTED_SCRIPT="${PROJECT_ROOT}/BondFlow/experiment/analysis/knottin_distributed.py"

INPUT_DIR="${INPUT_DIR:-${PROJECT_ROOT}/BondFlow/experiment/cyclize/MC1R/condition_MC1R/slurm_150668/merged/post_refine}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/BondFlow/experiment/cyclize/MC1R/condition_MC1R_eval/job_${SLURM_JOB_ID}}"
if [[ -n "${RESUME_OUTPUT_DIR:-}" ]]; then
    OUTPUT_DIR="$RESUME_OUTPUT_DIR"
fi
CONDA_EXE="${CONDA_EXE:-/home/miniconda3/miniconda3/bin/conda}"
ANALYSIS_ENV="${ANALYSIS_ENV:-/home/xjt/.conda/envs/analysis}"
HIGHFOLD_ENV="${PROJECT_ROOT}/HighFold2/localcolabfold/colabfold-conda"
PARAMS_DIR="${PROJECT_ROOT}/HighFold2/localcolabfold/colabfold/params"
# n7 runs Slurm 24.11.1, while V100 runs 25.11.4. The old client can launch both.
# Isolated client+plugins copied from n7; system Slurm services remain untouched.
SRUN_EXE="${SRUN_EXE:-/home/xjt/.local/opt/slurm-24.11.1/compat-bin/srun}"
[[ -x "$SRUN_EXE" ]] || fail "Compatible srun is unavailable: $SRUN_EXE"

[[ -x "$CONDA_EXE" ]] || fail "Conda executable is unavailable: $CONDA_EXE"
[[ -f "$PIPELINE_SCRIPT" && -f "$DISTRIBUTED_SCRIPT" ]] || fail "Pipeline scripts are unavailable"
[[ -x "$ANALYSIS_ENV/bin/python" ]] || fail "Analysis Python is unavailable: $ANALYSIS_ENV"
[[ -x "$HIGHFOLD_ENV/bin/colabfold_batch" ]] || fail "HighFold executable is unavailable: $HIGHFOLD_ENV"
[[ -f "$PARAMS_DIR/params_model_1_ptm.npz" ]] || fail "AF2 pTM weights are unavailable: $PARAMS_DIR"
if [[ -z "${RESUME_OUTPUT_DIR:-}" ]]; then
    [[ -d "$INPUT_DIR" ]] || fail "Input directory is unavailable: $INPUT_DIR"
fi

export BOND_FLOW_ROOT="$PROJECT_ROOT" BOND_FLOW_CONDA_EXE="$CONDA_EXE"
export PATH="$(dirname "$CONDA_EXE"):$HIGHFOLD_ENV/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS="cpu"
export PYTHONDONTWRITEBYTECODE=1
unset XLA_PYTHON_CLIENT_MEM_FRACTION XLA_CLIENT_MEM_FRACTION
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"

# Complete scientific settings copied from the remote screening entry point.
# Resource/path configuration above is local; all scoring controls below mirror remote.
RESUME_FROM_RELAXED="${RESUME_FROM_RELAXED:-true}"
# Thresholds (JSON format) - Note: Binding_Energy threshold (lower is better, so use negative value)
# dslf_fa13: disulfide bond score (lower is better, typical good values < 1.0, acceptable < 2.0)
# target_chain_Energy: target chain stability energy (lower is better, more stable)
# target_chain_Energy_per_Res: target chain energy per residue (lower is better, more comparable across different lengths)
#   This is more meaningful than total energy as it normalizes by chain length
# Covalent bond metrics (from LINK records, higher is better):
#   Disulfide_Bonds: number of disulfide bonds (SG-SG)
#   Amide_Bonds: number of amide bonds (C-N, includes both backbone and sidechain)
#   Lactone_Bonds: number of lactone bonds (C-O ester bonds, includes both backbone and sidechain)
#   Covalent_Bonds: total number of covalent bonds (disulfide + amide + lactone)
# Hydrogen bond metrics (higher is better, indicates better structure stability):
#   Hydrogen_Bonds_Inter_Chain: number of hydrogen bonds between chains
#   Hydrogen_Bonds_Intra_Target_Chain: number of hydrogen bonds within target chain
#   Hydrogen_Bonds_Total: total number of hydrogen bonds
# Rg_Calpha: radius of gyration using C-alpha atoms of target chain (lower is better, indicates more compact structure, typical values 5-20 Å for small proteins)
# Example: target_chain_Energy_per_Res threshold of 2.0 means only structures with target chain energy/residue <= 2.0 will pass
# Example: Disulfide_Bonds threshold of 2 means only structures with >= 2 disulfide bonds will pass
# Example: Hydrogen_Bonds_Total threshold of 10 means only structures with >= 10 hydrogen bonds will pass
# Example: Rg_Calpha threshold of 20 means only structures with Rg <= 20 Å will pass (lower is more compact)
# Packstat: packing quality of target chain (higher is better). Example: "Packstat": 0.6 means only structures with Packstat >= 0.6 pass
# Optional complex AF2/HighFold2 metrics:
#   Complex_iPTM / Complex_PLDDT: higher is better
#   Complex_IPAE_mean / Complex_IPAE_min / Complex_IPAE_median: lower is better
# Example: add "Complex_iPTM": 0.6, "Complex_IPAE_mean": 10 after enabling RUN_COMPLEX_HIGHFOLD=true
DEFAULT_THRESHOLDS='{"Binding_Energy": -40, "SAP_total": 35, "PLDDT": 80, "scRMSD": 3, "dslf_fa13": -1, "target_chain_Energy_per_Res": 10, "Disulfide_Bonds": 0, "Amide_Bonds": 0, "Lactone_Bonds": 0, "Covalent_Bonds": 2, "Hydrogen_Bonds_Inter_Chain": 0, "Hydrogen_Bonds_Intra_Target_Chain": 0, "Hydrogen_Bonds_Total": 0, "Rg_Calpha": 50}'
THRESHOLDS="${THRESHOLDS:-$DEFAULT_THRESHOLDS}"

# Extract disulfide bond score (dslf_fa13) from Rosetta energy calculation
EXTRACT_DSLF_FA13="${EXTRACT_DSLF_FA13:-true}"  # Set to false to disable
# Extract inter-chain disulfide energy (if no inter-chain disulfide exists, set to penalty value)
EXTRACT_INTERCHAIN_DSLF_ENERGY="${EXTRACT_INTERCHAIN_DSLF_ENERGY:-true}"  # Set to false to disable
INTERCHAIN_DSLF_MISSING_PENALTY="${INTERCHAIN_DSLF_MISSING_PENALTY:-1000000}"  # Large penalty when no inter-chain disulfide is present

# Extract Dunbrack rotamer energy (fa_dun) for sidechain-bonded residues from Rosetta energy calculation
EXTRACT_FA_DUN="${EXTRACT_FA_DUN:-true}"  # Set to false to disable

# Compute PyRosetta PackStat for target chain (packing quality, higher is better)
EXTRACT_PACKSTAT="${EXTRACT_PACKSTAT:-true}"  # Set to false to disable

# Constraint options
NO_DISULFIDE_CONSTRAINTS="${NO_DISULFIDE_CONSTRAINTS:-true}"  # Set to true to disable disulfide bond constraints in HighFold prediction
NO_CYCLIC_CONSTRAINTS="${NO_CYCLIC_CONSTRAINTS:-false}"     # Set to true to disable head-to-tail cyclization constraints in HighFold prediction (does NOT affect Rosetta energy calculation)

# Constraint weight for crosslink geometric constraints in Rosetta energy calculation
# Higher values enforce stricter constraints (default: 1.0, recommended: 2.0-5.0 for stronger constraints)
# WARNING: Values too high (e.g., 15) can cause structure distortion during relax, especially for sidechain amide bonds
# The optimizer may over-optimize constraints at the expense of other energy terms (vdW, H-bonds, etc.)
CONSTRAINT_WEIGHT="${CONSTRAINT_WEIGHT:-1}"  # Recommended: 2-5 for balanced optimization. Lower values (2-3) allow more structural flexibility

# Binding_Energy only: if true, drop link.csv geometric constraints between chains when computing Binding_Energy
# (clone pose, re-apply intra-chain constraints only). Total_Energy / relax unchanged. See energy.py flag.
EXCLUDE_INTERCHAIN_COV_FROM_BINDING="${EXCLUDE_INTERCHAIN_COV_FROM_BINDING:-true}"
# Increased from 1 to 2 to better optimize dihedral constraints during relax

# Dihedral constraint sigma (degrees)
# Larger values allow more flexibility in dihedral angles (default: 10.0)
# Recommended: 15-20 degrees for better dihedral optimization during relax
CONSTRAINT_DIHEDRAL_SIGMA="${CONSTRAINT_DIHEDRAL_SIGMA:-20.0}"  # Increased from default 10.0 to allow more flexibility

# GPU configuration for HighFold
GPUS="" #"${5:-0}"                    # Comma-separated GPU IDs for HighFold (e.g. "0,1,2,3")
                                        # If empty and no GPU available, will use CPU mode (JAX_PLATFORMS=cpu)
# JOBS_PER_GPU: Number of concurrent HighFold jobs per GPU (or per CPU in CPU mode)
# WARNING: High values (e.g., 8) may cause XLA compilation conflicts and "Delay kernel timed out" errors
# CRITICAL: Each MSA search task estimates ~71GB memory usage. With 8 jobs = 568GB total, causing OOM and system hang!
# Recommended: 1-2 for MSA search (mmseqs2_uniref), 2-3 for single_sequence mode
# The script now uses shared XLA compilation cache to reduce conflicts, but still recommend lower values
# CPU MODE NOTE: In CPU mode, this controls concurrent HighFold prediction tasks. Each task will use all available
# CPU affinity assigned by the local worker pool; each task gets HIGHFOLD_CPU_THREADS CPUs.
JOBS_PER_GPU="${JOBS_PER_GPU:-auto}"  # auto: 8 jobs on 16 CPU, 16 on 32 CPU (2 CPU/job)
                                      # In CPU mode: number of concurrent prediction tasks

# Number of CPU cores for energy/SAP calculation
# N_CORES is supplied per worker from the Slurm allocation (16 or 32).

# Chain ID (usually A for knottin binder)
CHAIN="${CHAIN:-A}"

# Optional HighFold2 complex confidence metrics for binding assessment
# When enabled, the pipeline predicts binder+receptor complex and adds:
# Complex_iPTM, Complex_pTM, Complex_PLDDT, Complex_IPAE_mean/min/median
RUN_COMPLEX_HIGHFOLD="${RUN_COMPLEX_HIGHFOLD:-false}"
COMPLEX_RECEPTOR_CHAINS="${COMPLEX_RECEPTOR_CHAINS:-B}"
COMPLEX_ONLY_MISSING="${COMPLEX_ONLY_MISSING:-true}"
RECOMPUTE_COMPLEX_HIGHFOLD="${RECOMPUTE_COMPLEX_HIGHFOLD:-false}"

# HighFold/AF2 MSA configuration
# Set to single_sequence to disable external MSA for both monomer and complex AF2.
MSA_MODE="${MSA_MODE:-single_sequence}"  # Options: single_sequence, mmseqs2_uniref_env, mmseqs2_uniref
MSA_THREADS="${MSA_THREADS:-}"              # Empty when MSA is disabled.
MAX_MSA="${MAX_MSA:-}"                  # Empty when MSA is disabled.
MSA_DB_PATH="${MSA_DB_PATH:-}"              # Keep empty to prevent colabfold_search and MSA DB preloading.

if [ "${MSA_MODE}" = "single_sequence" ]; then
    MSA_THREADS=""
    MAX_MSA=""
    MSA_DB_PATH=""
fi

# HighFold prediction configuration (optional)
NUM_RECYCLE="${NUM_RECYCLE:-3}"  # Number of recycle iterations (default: None, uses ColabFold default, typically 3)
NUM_SAMPLES="${NUM_SAMPLES:-3}"  # Number of model samples/predictions (default: None, uses ColabFold default, typically 1)

# CPU mode configuration (only applies when GPUS="" and using CPU mode)
# JAX_CPU_THREADS: Number of CPU threads per HighFold prediction task (JAX/XLA)
# If not set, JAX will use all available CPU cores per task
# Recommended: Set based on total CPU cores and JOBS_PER_GPU
# Example: With 80 CPU cores and JOBS_PER_GPU=8, set JAX_CPU_THREADS=10 (80/8=10 per task)
HIGHFOLD_CPU_THREADS="${HIGHFOLD_CPU_THREADS:-2}"
export HIGHFOLD_CPU_THREADS


# Build command arguments
PIPELINE_ARGS=(
    --chain "${CHAIN}"
    --jobs_per_gpu "${JOBS_PER_GPU}"
    --msa-mode "${MSA_MODE}"
    --relax
    --link_config "${PROJECT_ROOT}/BondFlow/config/link.csv"
    --thresholds "${THRESHOLDS}"
)

if [ "${RESUME_FROM_RELAXED}" = "true" ]; then
    PIPELINE_ARGS+=(--resume-from-relaxed)
fi

# Add extract_dslf_fa13 option if enabled
if [ "${EXTRACT_DSLF_FA13}" = "true" ]; then
    PIPELINE_ARGS+=(--extract_dslf_fa13)
fi
if [ "${EXTRACT_INTERCHAIN_DSLF_ENERGY}" = "true" ]; then
    PIPELINE_ARGS+=(--extract_interchain_dslf_energy)
    PIPELINE_ARGS+=(--interchain_dslf_missing_penalty "${INTERCHAIN_DSLF_MISSING_PENALTY}")
fi

# Add extract_fa_dun option if enabled
if [ "${EXTRACT_FA_DUN}" = "true" ]; then
    PIPELINE_ARGS+=(--extract_fa_dun)
fi

# Add extract_packstat option if enabled
if [ "${EXTRACT_PACKSTAT}" = "true" ]; then
    PIPELINE_ARGS+=(--extract_packstat)
fi

if [ "${EXCLUDE_INTERCHAIN_COV_FROM_BINDING}" = "true" ]; then
    PIPELINE_ARGS+=(--exclude-interchain-covalent-from-binding)
fi

# Add constraint weight if specified
if [ ! -z "${CONSTRAINT_WEIGHT}" ]; then
    PIPELINE_ARGS+=(--constraint-weight "${CONSTRAINT_WEIGHT}")
fi

# Add constraint dihedral sigma if specified
if [ ! -z "${CONSTRAINT_DIHEDRAL_SIGMA}" ]; then
    PIPELINE_ARGS+=(--constraint-dihedral-sigma "${CONSTRAINT_DIHEDRAL_SIGMA}")
fi

# Enable constraints during relax (default: True)
# This ensures dihedral constraints are optimized during FastRelax
PIPELINE_ARGS+=(--constrain-in-relax)

# Add constraint options if enabled
if [ "${NO_DISULFIDE_CONSTRAINTS}" = "true" ]; then
    PIPELINE_ARGS+=(--no-disulfide-constraints)
fi
if [ "${NO_CYCLIC_CONSTRAINTS}" = "true" ]; then
    PIPELINE_ARGS+=(--no-cyclic-constraints)
fi

if [ "${RUN_COMPLEX_HIGHFOLD}" = "true" ]; then
    PIPELINE_ARGS+=(--run-complex-highfold)
    PIPELINE_ARGS+=(--complex-binder-chain "${CHAIN}")
    PIPELINE_ARGS+=(--complex-receptor-chains "${COMPLEX_RECEPTOR_CHAINS}")
    if [ "${COMPLEX_ONLY_MISSING}" = "true" ]; then
        PIPELINE_ARGS+=(--complex-only-missing)
    fi
    if [ "${RECOMPUTE_COMPLEX_HIGHFOLD}" = "true" ]; then
        PIPELINE_ARGS+=(--recompute-complex-highfold)
    fi
fi

# Note: LINK record filtering parameters (MIN_DISULFIDE, MIN_AMIDE, MIN_LACTONE, MIN_COVALENT)
# are no longer used. Covalent bond metrics are automatically added to results and can be
# used in THRESHOLDS for final filtering.

# Add optional MSA parameters only when external MSA is enabled.
if [ "${MSA_MODE}" != "single_sequence" ] && [ ! -z "${MSA_THREADS}" ]; then
    PIPELINE_ARGS+=(--msa-threads "${MSA_THREADS}")
fi
if [ "${MSA_MODE}" != "single_sequence" ] && [ ! -z "${MAX_MSA}" ]; then
    PIPELINE_ARGS+=(--max-msa "${MAX_MSA}")
fi
if [ "${MSA_MODE}" != "single_sequence" ] && [ ! -z "${MSA_DB_PATH}" ]; then
    PIPELINE_ARGS+=(--msa-db-path "${MSA_DB_PATH}")
fi
if [ ! -z "${NUM_RECYCLE}" ]; then
    PIPELINE_ARGS+=(--num-recycle "${NUM_RECYCLE}")
fi
if [ ! -z "${NUM_SAMPLES}" ]; then
    PIPELINE_ARGS+=(--num-samples "${NUM_SAMPLES}")
fi

# Coordinator uses only the standard library. Scientific workers enter Conda.
PREPARE=("$ANALYSIS_ENV/bin/python" "$DISTRIBUTED_SCRIPT" prepare
    --input-dir "$INPUT_DIR" --output-dir "$OUTPUT_DIR"
    --group-sizes "$V100_NODES" --group-cpus 32 -- "${PIPELINE_ARGS[@]}")
if [[ -n "${RESUME_OUTPUT_DIR:-}" ]]; then
    PREPARE=("$ANALYSIS_ENV/bin/python" "$DISTRIBUTED_SCRIPT" resume
        --output-dir "$OUTPUT_DIR" --group-sizes "$V100_NODES" --group-cpus 32)
    printf 'Resume: original manifest supplies all scientific settings.\n'
fi
WORKER=("$CONDA_EXE" run --no-capture-output -p "$ANALYSIS_ENV" python -u
    "$DISTRIBUTED_SCRIPT" worker --output-dir "$OUTPUT_DIR" --pipeline-script "$PIPELINE_SCRIPT")
V100_COMMAND=("$SRUN_EXE" --nodes="$V100_NODES" --ntasks="$V100_NODES"
    --ntasks-per-node=1 --cpus-per-task=32 --cpu-bind=cores --exact --kill-on-bad-exit=1 --label
    "${WORKER[@]}" --rank-offset 0 --cpus 32)
MERGE=("$ANALYSIS_ENV/bin/python" "$DISTRIBUTED_SCRIPT" merge --output-dir "$OUTPUT_DIR")

printf 'Job %s: CPU-only; V100 %s nodes x 32 CPU\n' "$SLURM_JOB_ID" "$V100_NODES"
printf 'Input: %s\nOutput: %s\n' "${RESUME_OUTPUT_DIR:+original manifest: }${RESUME_OUTPUT_DIR:-$INPUT_DIR}" "$OUTPUT_DIR"
printf 'One worker per node; inputs are distributed evenly across V100 workers.\n'
printf 'HighFold concurrency: %s; CPUs per prediction: %s; CPU affinity enforced.\n' "$JOBS_PER_GPU" "$HIGHFOLD_CPU_THREADS"
if [[ "${PIPELINE_DRY_RUN:-0}" == 1 ]]; then
    for command_name in PREPARE V100_COMMAND MERGE; do
        declare -n command_ref="$command_name"
        printf 'DRY_RUN:'
        printf ' %s' "${command_ref[@]}"
        printf '\n'
    done
    exit 0
fi

# Fresh runs require an empty directory; resumes validate the existing manifest.
"${PREPARE[@]}"
"${V100_COMMAND[@]}"
"${MERGE[@]}"
printf 'Pipeline completed successfully. Validated results: %s\n' "$OUTPUT_DIR"
