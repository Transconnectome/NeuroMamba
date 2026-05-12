#!/bin/bash
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --ntasks-per-node=1
# Adjust the SLURM directives above for your cluster (partition, account,
# --nodelist, etc.). 32 CPUs recommended for parallel NIFTI -> per-TR conversion.

# Activate your Python environment (edit to match your install).
source "${CONDA_PREFIX:-$HOME/anaconda3}/etc/profile.d/conda.sh"
conda activate "${NEUROMAMBA_CONDA_ENV:-neuromamba_env}"

# Set input/output via env vars (see ADDING_YOUR_DATASET.md).
export NIFTI_INPUT_DIR="${NIFTI_INPUT_DIR:-/path/to/cleaned_nifti}"
export HDF5_OUTPUT_DIR="${HDF5_OUTPUT_DIR:-/path/to/output}"

python preprocessing.py
