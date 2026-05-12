#!/bin/bash
# ==============================================================================
# Lab-server smoke test — single-GPU dummy sex classification
# Target hardware: NVIDIA A5000 / A6000 / RTX 3090 / 4090 (Ampere or newer, ≥24 GB VRAM)
# Purpose: 5-minute sanity check that the venv + data + model + training loop work
#          end-to-end. NOT a paper-result reproduction.
#
# Usage (from the NeuroMamba repo root, with venv activated):
#   sbatch sample_scripts/lab_server_smoke_test/slurm_a5000_dummy_smoke.sh
#
# Required env vars before sbatch (export or set inline):
#   PROJECT_ROOT          - absolute path to this NeuroMamba checkout
#   NEUROMAMBA_VENV_PATH  - absolute path to venv (default: $HOME/neuromamba_env)
#
# Logger: TensorBoard (logs to output/<project_name>/lightning_logs/).
# View with:
#   tensorboard --logdir output/neuromamba-smoke --port 6006
# ==============================================================================
#SBATCH --job-name=neuromamba_smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_%x-%j.out
#SBATCH --error=logs/smoke_%x-%j.err

set -e
mkdir -p logs

######################################################################
# Environment
######################################################################
PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
cd "${PROJECT_ROOT}"
echo "[INFO] PROJECT_ROOT = ${PROJECT_ROOT}"

# Activate Python venv (created by setup_env.sh)
NEUROMAMBA_VENV_PATH="${NEUROMAMBA_VENV_PATH:-$HOME/neuromamba_env}"
if [ -f "${NEUROMAMBA_VENV_PATH}/bin/activate" ]; then
    source "${NEUROMAMBA_VENV_PATH}/bin/activate"
    echo "[INFO] venv activated: ${NEUROMAMBA_VENV_PATH}"
else
    echo "[ERROR] Venv not found at ${NEUROMAMBA_VENV_PATH}. Run setup_env.sh first."
    exit 1
fi

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export OMP_NUM_THREADS=1
export TORCH_EXTENSIONS_DIR="${PROJECT_ROOT}/deepspeed"
export TRITON_CACHE_DIR="${PROJECT_ROOT}/.triton"
# If your GPU's compute capability is newer than your CUDA toolkit's nvcc
# supports (e.g. Blackwell sm_121 with CUDA 12.8), pin the DeepSpeed JIT build
# to the highest arch your nvcc knows and rely on forward compatibility:
#   export TORCH_CUDA_ARCH_LIST="12.0"

# TensorBoard project name (becomes output/<PROJECT_NAME>/)
export PROJECT_NAME="${PROJECT_NAME:-neuromamba-smoke}"

######################################################################
# Sanity: GPU + imports
######################################################################
echo "[INFO] === GPU ==="
nvidia-smi | head -20
echo ""
echo "[INFO] === Python + Torch + Mamba check ==="
python -c "
import torch
print('  torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| bf16:', torch.cuda.is_bf16_supported())
print('  device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
from mamba_ssm import Mamba2
print('  mamba-ssm: OK')
from project.module.models.fmamba import FMamba
print('  FMamba import: OK')
"

######################################################################
# Smoke training — 2 epochs, 4 batches each, single GPU, no pretrained
######################################################################
echo ""
echo "[INFO] === Starting 2-epoch dummy smoke training ==="

# The Dummy dataset synthesizes tensors in-code (torch.randn). NeuroMamba
# requires --use_hdf5 (the non-hdf5 path imports a non-existent debug_datasets
# module). make_subject_dict scans <image_path>/hdf5/*.h5; an empty hdf5/ dir
# → empty subject list → Dummy's synthetic samples. No real data needed.
DUMMY_ROOT="${DUMMY_ROOT:-/tmp/nm_dummy}"
mkdir -p "${DUMMY_ROOT}/hdf5"
echo "[INFO] Dummy image_path (empty hdf5/, synthetic data): ${DUMMY_ROOT}"

python project/main.py \
    --model fmamba \
    --dataset_name Dummy \
    --image_path "${DUMMY_ROOT}" \
    --use_hdf5 \
    --downstream_task sex \
    --downstream_task_type classification \
    --clf_head_version mamba \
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
    --strategy deepspeed_stage_1 \
    --loggername tensorboard \
    --project_name "${PROJECT_NAME}"

echo ""
echo "[INFO] === Smoke test finished ==="
echo "[INFO] TensorBoard logs at: output/${PROJECT_NAME}/"
echo "[INFO] View with:           tensorboard --logdir output/${PROJECT_NAME} --port 6006"
