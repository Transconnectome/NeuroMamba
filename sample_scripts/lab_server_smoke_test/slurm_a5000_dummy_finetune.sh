#!/bin/bash
# ==============================================================================
# Lab-server smoke test — single-GPU dummy FINE-TUNING from a pretrained ckpt.
# Target hardware: NVIDIA A5000 / A6000 / A100 / RTX 30/40 (Ampere+, ≥24 GB VRAM).
# Purpose: confirm that a v1.0.0 release .pt checkpoint loads correctly and that
# the training loop runs for two epochs of limited batches on synthetic data,
# under either ddp OR deepspeed_stage_1. Exercises the four paper scenarios:
#   Frozen / Full-FT   ×   Linear / Mamba head
# (paper Table 1 + Table 2). NOT a paper-result reproduction.
#
# Prerequisites:
#   1. setup_env.sh has been run (NEUROMAMBA_VENV_PATH points at the venv).
#   2. Pretrained checkpoint downloaded, e.g.:
#        wget https://github.com/Transconnectome/NeuroMamba/releases/download/v1.0.0/3M_E192.pt \
#             -O checkpoints/3M_E192.pt
#
# Usage:
#   export PROJECT_ROOT=/abs/path/to/NeuroMamba
#   export CKPT_PATH=$PROJECT_ROOT/checkpoints/3M_E192.pt
#   # optional toggles (defaults shown):
#   #   export FREEZE=1                # 1 = frozen (Table 1) / 0 = full FT (Table 2)
#   #   export HEAD=mamba              # mamba = Mamba head / v1 = Linear head
#   #   export STRATEGY=deepspeed_stage_1   # or ddp
#   sbatch sample_scripts/lab_server_smoke_test/slurm_a5000_dummy_finetune.sh
# ==============================================================================
#SBATCH --job-name=neuromamba_ft_dummy
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/ft_dummy_%x-%j.out
#SBATCH --error=logs/ft_dummy_%x-%j.err

set -e
mkdir -p logs output

######################################################################
# Environment
######################################################################
PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
cd "${PROJECT_ROOT}"
echo "[INFO] PROJECT_ROOT = ${PROJECT_ROOT}"

NEUROMAMBA_VENV_PATH="${NEUROMAMBA_VENV_PATH:-$HOME/neuromamba_env}"
if [ -f "${NEUROMAMBA_VENV_PATH}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${NEUROMAMBA_VENV_PATH}/bin/activate"
    echo "[INFO] venv: ${NEUROMAMBA_VENV_PATH}"
else
    echo "[ERROR] Venv not found at ${NEUROMAMBA_VENV_PATH}. Run setup_env.sh first."
    exit 1
fi

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export OMP_NUM_THREADS=1
export TORCH_EXTENSIONS_DIR="${PROJECT_ROOT}/deepspeed"
export TRITON_CACHE_DIR="${PROJECT_ROOT}/.triton"

# Checkpoint (required)
CKPT_PATH="${CKPT_PATH:-${PROJECT_ROOT}/checkpoints/3M_E192.pt}"
if [ ! -f "${CKPT_PATH}" ]; then
    echo "[ERROR] Checkpoint not found: ${CKPT_PATH}"
    echo "        Download from https://github.com/Transconnectome/NeuroMamba/releases/tag/v1.0.0"
    exit 1
fi

# ── Toggles (paper Table 1/2 × Linear/Mamba head × ddp/deepspeed) ────────────
STRATEGY="${STRATEGY:-deepspeed_stage_1}"   # ddp | deepspeed_stage_1
FREEZE="${FREEZE:-1}"                       # 1 = frozen (Table 1) / 0 = full FT (Table 2)
HEAD="${HEAD:-mamba}"                       # mamba | v1 (linear)
PROJECT_NAME="${PROJECT_NAME:-neuromamba-ft-dummy}"

case "$FREEZE/$HEAD" in
    1/mamba) MODE="Frozen backbone + Mamba head (paper Table 1)";;
    1/v1)    MODE="Frozen backbone + Linear head (paper Table 1)";;
    0/mamba) MODE="Full fine-tuning + Mamba head (paper Table 2)";;
    0/v1)    MODE="Full fine-tuning + Linear head (paper Table 2)";;
    *)       MODE="custom (FREEZE=$FREEZE HEAD=$HEAD)";;
esac
FREEZE_ARG=""
[ "$FREEZE" = "1" ] && FREEZE_ARG="--freeze_feature_extractor"
# ─────────────────────────────────────────────────────────────────────────────

echo "[INFO] === GPU ==="
nvidia-smi | head -15

# Dummy synthesises samples; an empty hdf5/ dir lets make_subject_dict's path
# check pass without any real data.
DUMMY_ROOT="${DUMMY_ROOT:-${PROJECT_ROOT}/.nm_dummy}"
mkdir -p "${DUMMY_ROOT}/hdf5"
echo "[INFO] Dummy image_path: ${DUMMY_ROOT}"

echo ""
echo "[INFO] === Dummy fine-tune smoke ==="
echo "[INFO] MODE      : ${MODE}"
echo "[INFO] STRATEGY  : ${STRATEGY}"
echo "[INFO] CKPT      : ${CKPT_PATH}"
echo "[INFO] (toggle:  FREEZE=${FREEZE} HEAD=${HEAD})"
echo ""

python project/main.py \
    --model fmamba \
    --dataset_name Dummy \
    --image_path "${DUMMY_ROOT}" \
    --use_hdf5 \
    --downstream_task sex \
    --downstream_task_type classification \
    --load_model_path "${CKPT_PATH}" \
    --load_ds_ckpt_manually \
    --clf_head_version "${HEAD}" \
    ${FREEZE_ARG} \
    --embed_dim 192 --depth 12 \
    --patch_size 6 6 6 2 \
    --img_size 96 96 96 20 \
    --sequence_length 20 \
    --batch_size 1 \
    --precision bf16 \
    --max_epochs 2 \
    --limit_batches \
    --learning_rate 1e-4 \
    --weight_decay 1e-2 \
    --accelerator gpu --devices 1 --num_nodes 1 \
    --strategy "${STRATEGY}" \
    --loggername tensorboard \
    --project_name "${PROJECT_NAME}" \
    --seed 1

echo ""
echo "[INFO] === Finetune smoke finished (${MODE}) ==="
echo "[INFO] TensorBoard logs: output/${PROJECT_NAME}/"
echo ""
echo "[INFO] To exercise the other scenarios, re-run with:"
echo "  FREEZE=0 HEAD=mamba sbatch sample_scripts/lab_server_smoke_test/slurm_a5000_dummy_finetune.sh"
echo "  FREEZE=1 HEAD=v1    sbatch sample_scripts/lab_server_smoke_test/slurm_a5000_dummy_finetune.sh"
echo "  STRATEGY=ddp        sbatch sample_scripts/lab_server_smoke_test/slurm_a5000_dummy_finetune.sh"
