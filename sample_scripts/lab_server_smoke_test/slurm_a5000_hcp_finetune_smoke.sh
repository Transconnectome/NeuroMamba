#!/bin/bash
# ==============================================================================
# Lab-server smoke test — single-GPU HCP sex classification fine-tuning
# Target hardware: NVIDIA A5000 / A6000 / RTX 3090 / 4090 (Ampere+, ≥24 GB VRAM)
# Purpose: short fine-tuning run on real HCP data using a downloaded pretrained
#          checkpoint. Useful as a final sanity check before launching a full
#          paper-reproduction run on the cluster.
#
# Prerequisites:
#   1. setup_env.sh has been run; NEUROMAMBA_VENV_PATH points at the venv.
#   2. HCP preprocessed HDF5 data exists at $HCP_HDF5_PATH (see ADDING_YOUR_DATASET.md).
#   3. Pretrained checkpoint downloaded:
#        wget https://github.com/Transconnectome/NeuroMamba/releases/download/v1.0.0/3M_E192.pt \
#             -O checkpoints/3M_E192.pt
#
# Usage:
#   export PROJECT_ROOT=/abs/path/to/NeuroMamba
#   export HCP_HDF5_PATH=/abs/path/to/hcp_hdf5
#   sbatch sample_scripts/lab_server_smoke_test/slurm_a5000_hcp_finetune_smoke.sh
#
# Logger: TensorBoard (logs to output/<project_name>/lightning_logs/).
# ==============================================================================
#SBATCH --job-name=neuromamba_ft_smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/ft_smoke_%x-%j.out
#SBATCH --error=logs/ft_smoke_%x-%j.err

set -e
mkdir -p logs

######################################################################
# Environment
######################################################################
PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
cd "${PROJECT_ROOT}"
echo "[INFO] PROJECT_ROOT = ${PROJECT_ROOT}"

NEUROMAMBA_VENV_PATH="${NEUROMAMBA_VENV_PATH:-$HOME/neuromamba_env}"
source "${NEUROMAMBA_VENV_PATH}/bin/activate"
echo "[INFO] venv: ${NEUROMAMBA_VENV_PATH}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export OMP_NUM_THREADS=1
export TORCH_EXTENSIONS_DIR="${PROJECT_ROOT}/deepspeed"
export TRITON_CACHE_DIR="${PROJECT_ROOT}/.triton"
# If your GPU's compute capability is newer than your CUDA toolkit's nvcc
# supports (e.g. Blackwell sm_121 with CUDA 12.8), pin the DeepSpeed JIT build
# to the highest arch your nvcc knows and rely on forward compatibility:
#   export TORCH_CUDA_ARCH_LIST="12.0"

# Checkpoint
CKPT_PATH="${CKPT_PATH:-${PROJECT_ROOT}/checkpoints/3M_E192.pt}"
if [ ! -f "${CKPT_PATH}" ]; then
    echo "[ERROR] Checkpoint not found: ${CKPT_PATH}"
    echo "        Download from https://github.com/Transconnectome/NeuroMamba/releases/tag/v1.0.0"
    exit 1
fi

# Data
HCP_HDF5_PATH="${HCP_HDF5_PATH:-/path/to/hcp_hdf5}"
if [ ! -d "${HCP_HDF5_PATH}" ]; then
    echo "[ERROR] HCP HDF5 path not found: ${HCP_HDF5_PATH}"
    exit 1
fi

# TensorBoard project name (becomes output/<PROJECT_NAME>/)
export PROJECT_NAME="${PROJECT_NAME:-neuromamba-ft-smoke}"

######################################################################
# Fine-tuning — NeuroMamba-Base + Mamba head, 5 epochs (smoke; not paper run)
######################################################################
echo "[INFO] === GPU ==="
nvidia-smi | head -20
echo ""
echo "[INFO] === Fine-tuning HCP sex (NeuroMamba-Base, Mamba head, 5 epochs) ==="

python project/main.py \
    --model fmamba \
    --dataset_name S1200 \
    --image_path "${HCP_HDF5_PATH}" \
    --use_hdf5 \
    --downstream_task sex \
    --downstream_task_type classification \
    --load_model_path "${CKPT_PATH}" \
    --clf_head_version mamba \
    --embed_dim 192 --depth 12 \
    --patch_size 6 6 6 2 \
    --img_size 96 96 96 20 \
    --sequence_length 20 \
    --batch_size 1 \
    --gradient_accumulation_steps 4 \
    --precision bf16 \
    --max_epochs 5 \
    --learning_rate 1e-4 \
    --weight_decay 1e-2 \
    --accelerator gpu --devices 1 --num_nodes 1 \
    --strategy deepspeed_stage_1 \
    --loggername tensorboard \
    --project_name "${PROJECT_NAME}" \
    --seed 1

echo ""
echo "[INFO] === Fine-tuning smoke test finished ==="
echo "[INFO] Expected behaviour: val_acc should rise above chance (0.5) within 5 epochs."
echo "[INFO] TensorBoard logs at: output/${PROJECT_NAME}/"
echo "[INFO] View with:           tensorboard --logdir output/${PROJECT_NAME} --port 6006"
echo "[INFO] For the full paper result (30 epochs, multi-node), see sample_scripts/downstream/HCP/."
