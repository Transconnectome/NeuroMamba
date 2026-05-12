#!/bin/bash

start_time=$(date +"%s")

### Set notificiation
# trap 'pbs_end_notification $PBS_JOBID $PBS_JOBNAME' EXIT
# pbs_start_notification $PBS_JOBID $PBS_JOBNAME

######################################################################
####################### START setup environment ######################
EXP_NAME="NeuroMamba_E96_HCP_fMRI"

WORK_DIR=${PROJECT_ROOT}
cd $WORK_DIR # CHANGE here

### load modules and conda venv ###
source ~/.storage/env/neuromamba/bin/activate
export PYTHONPATH=${LAB_HOME}/env/neuromamba/local/lib/python3.12/dist-packages/causal_conv1d-1.5.0.post5-py3.12-linux-x86_64.egg/:${LAB_HOME}/env/neuromamba/local/lib/python3.12/dist-packages/mamba_ssm-2.2.4-py3.12-linux-x86_64.egg/:${PYTHONPATH}
export PATH=${LAB_HOME}/env/neuromamba/bin:$PATH
export OMP_NUM_THREADS=1

### setup environment variables (BackendAI) ### 
export NNODES=${BACKENDAI_CLUSTER_SIZE:-1}
CLUSTER_IDX=${BACKENDAI_CLUSTER_IDX:-1}
if ! [[ "$CLUSTER_IDX" =~ ^[0-9]+$ ]]; then
  CLUSTER_IDX=1
fi
NODE_RANK=$(( CLUSTER_IDX - 1 ))

NGPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 1)
export NRANKS_PER_NODE=$NGPUS
export WORLD_SIZE=$(( NNODES * NRANKS_PER_NODE ))
export NTOTRANKS=$WORLD_SIZE

export MASTER_ADDR=${BACKENDAI_CLUSTER_HOST:-localhost}
export MASTER_PORT=${MASTER_PORT:-29501}
echo "** NUM_OF_NODES= ${NNODES} TOTAL_NUM_RANKS= ${WORLD_SIZE} RANKS_PER_NODE= ${NRANKS_PER_NODE}"

export MPICH_GPU_SUPPORT_ENABLED=1 
export LIBRARY_PATH=$LD_LIBRARY_PATH

### NCCL settings ###
# Log only warnings unless debugging.
export NCCL_DEBUG=WARN

# --- Network & Protocol (TCP/IP Fallback) --------------------------
# **CRITICAL**: We explicitly tell NCCL which Ethernet interface to use.
# Based on your `ifconfig` output, `eth1` is a good first choice.
# If performance is poor, try changing this to `eth0`.
export NCCL_SOCKET_IFNAME=eth0

# **CRITICAL**: Disable the search for InfiniBand hardware, as none exists.
# This prevents potential hangs or timeouts during initialization.
export NCCL_IB_DISABLE=1

# Unset NCCL_NET to prevent it from trying to load special plugins
# like 'AWS Libfabric'. NCCL will default to its socket transport.
# unset NCCL_NET

# The 'Simple' protocol is the most robust and often best-performing
# protocol for standard TCP/IP-based communication.
# export NCCL_PROTO=Simple

# --- Intra-Node Communication (Within a single server) -------------
# These settings are still critical for performance *inside* each node.

# Enable shared memory (SHM) for fast communication between the 8 GPUs.
export NCCL_SHM_DISABLE=0

# Force NCCL to use the fastest Peer-to-Peer path available (NVLink)
# for direct GPU-to-GPU communication.
export NCCL_P2P_LEVEL=NVL
export NCCL_NET_GDR_LEVEL=PHB

### setup deepspeed env file ###
export TORCH_EXTENSIONS_DIR=$PWD/deepspeed
echo "PATH=$PATH" > .deepspeed_env
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >> .deepspeed_env
echo "CPATH=$CPATH" >> .deepspeed_env
echo "TORCH_EXTENSIONS_DIR=$PWD/deepspeed" >> .deepspeed_env
export TRITON_CACHE_DIR="/home/work/.triton"

### Set tmp dir and purge /dev/shm ###
echo "[INFO] Removing leftover /dev/shm/nccl-* locally..."
rm -f /dev/shm/nccl-* || true
df -h /dev/shm

### Logging setting ###
TIMESTAMP=$(TZ='Asia/Seoul' date +"%Y%m%d_%H%M%S")
LOG_FILE="${WORK_DIR}/logs/${EXP_NAME}_${TIMESTAMP}"

### PRINT INFO ###
cat <<INFO
=== Backend.AI INFO (MPI mode) ===
WORK_DIR:    $WORK_DIR
EXP_NAME:    $EXP_NAME
TIMESTAMP:   $TIMESTAMP
NNODES:      $NNODES (rank $NODE_RANK)
GPUs/node:   $NRANKS_PER_NODE
WORLD_SIZE:  $WORLD_SIZE
Log:         $LOG_FILE
===========================================
INFO
######################## END setup environment #######################
######################################################################

######################################################################
####################### START setup experiment #######################
### Set seed & dataset ###
SEED=1
DATASET_NAMES="S1200 S1200 "
IMAGE_HOME='${LAB_HOME}/swift' # fMRI HDF5 data path
IMAGE_PATHS="
    ${IMAGE_HOME}/HCP_filtered_run1_MNI_to_TRs/ 
    ${IMAGE_HOME}/HCP_filtered_run2_MNI_to_TRs/ 
"

### Set hyperparameters ###
strategy="deepspeed_stage_1"
precision=${precision_env:-"bf16"} # Default precision, can be overridden by precision_env
max_epochs=40 # For search, consider fewer epochs if possible
learning_rate=${lr_env:-1e-4} # Default LR, can be overridden by lr_env
weight_decay=1e-2
LOCAL_BATCH_SIZE=${local_batch_size_env:-8} # Default local batch size, can be overridden by local_batch_size_env
let GLOBAL_BATCH_SIZE=${LOCAL_BATCH_SIZE}*${NTOTRANKS}
echo "Global batch size: ${GLOBAL_BATCH_SIZE}"

### Set configurations from environment variables or use defaults ###
## model related
embed_dim=${embed_dim_env:-768} # This script is for 5M model, so embed_dim is fixed for this script.
depth=${depth_env:-12} # This script is for 5M model, so depth is fixed for this script.
# For patch_size and mask_patch_size, ensure the string format "X Y Z T" is maintained.
patch_size_val=${patch_size_env:-"6 6 6 2"}
input_scaling_method_val=${input_scaling_method_env:-znorm_zeroback}
sequence_length_val=${sequence_length_env:-20}
stride_between_seq_val=${stride_between_seq_env:-1}
stride_within_seq_val=${stride_within_seq_env:-1}

echo "Using Configurations:"
echo "  patch_size: ${patch_size_val}"
echo "  input_scaling_method: ${input_scaling_method_val}"
echo "  sequence_length: ${sequence_length_val}"
echo "  stride_between_seq: ${stride_between_seq_val}"
echo "  stride_within_seq: ${stride_within_seq_val}"
echo "  learning_rate: ${learning_rate}"

pretrain_args="--use_hdf5 --pretraining --model fmamba --use_autoregressive --calc_loss_without_background "

### Weights & Biases logger setting ###
# Get exp_tags from environment variable, default to "default_config_test"
current_exp_tags=${exp_tags_env:-"default_config_run"}
tags="AICA search_configuration fmamba ${current_exp_tags}"

# Get CUSTOM_RUN_ID from environment variable, default to a generic one
temp_name=AICA_L${depth}_E${embed_dim}_SL${sequence_length_val}_gbsz${GLOBAL_BATCH_SIZE}_L${learning_rate}
export CUSTOM_RUN_ID=${CUSTOM_RUN_ID_env:-$temp_name}
export WANDB_PROJECT_NAME="jubilant-choi/fmri-mamba"
export WANDB_API_KEY=eyJhcGlfYWRkcmVzcyI6Imh0dHBzOi8vYXBwLm5lcHR1bmUuYWkiLCJhcGlfdXJsIjoiaHR0cHM6Ly9hcHAubmVwdHVuZS5haSIsImFwaV9rZXkiOiI2M2JjNTE0MS1hOGRhLTQ4NTEtYWI3ZC1iNzEzZmM2YzIxMjcifQ==

echo "W&B Project: $WANDB_PROJECT_NAME"
echo "W&B Run ID: $CUSTOM_RUN_ID"
echo "W&B Tags: $tags"

## Check if wandb custom run_id is saved in wandb_id folder, and resume experiment
wandb_id_file=$(ls wandb_id/${CUSTOM_RUN_ID}_id.txt | head -n 1)
if [ ! -z $wandb_id_file ]; then
    resume_name=$(cat $wandb_id_file)
    echo "find resume_name: $resume_name"
fi

### Set other arguments ###
TRAINER_ARGS="--accelerator gpu --max_epochs $max_epochs --precision $precision --num_nodes $NNODES --devices $NRANKS_PER_NODE --strategy $strategy " # specify the number of gpus as '--devices'
MAIN_ARGS="--seed $SEED --downstream_task sex --downstream_task_type classification --classifier_module v6
 --loggername wandb --project_name $WANDB_PROJECT_NAME "
MODEL_ARGS="--grad_clip --use_scheduler --gamma 0.5 --cycle 1.0  --warmup 0.05 --learning_rate $learning_rate --weight_decay $weight_decay 
 $pretrain_args --augment_during_training --embed_dim $embed_dim --patch_size ${patch_size_val} --depth $depth "
DATA_ARGS="--dataset_split_num 1 --input_scaling_method ${input_scaling_method_val} --dataset_name $DATASET_NAMES --image_path $IMAGE_PATHS 
 --train_split 0.8 --val_split 0.1 --batch_size $LOCAL_BATCH_SIZE --eval_batch_size $LOCAL_BATCH_SIZE --img_size 96 96 96 ${sequence_length_val} --sequence_length ${sequence_length_val} 
 --stride_between_seq ${stride_between_seq_val} --stride_within_seq ${stride_within_seq_val} --num_workers 2 --pin_memory "
DEFAULT_ARGS=''
OPTIONAL_ARGS="--wandb_tags $tags embed:$embed_dim depth:$depth $precision N$NNODES lr:${learning_rate} wd:${weight_decay}  use_flashattn aurora lr_scaling:none
--use_subj_dict --lr_scaling none --use_flashattn --valid_only "

### Find and set resume wandb ckpt ###
if [ ! -z "${resume_name}" ]; then
    LAST_CKPTs=$(ls -dtr $PWD/output/$WANDB_PROJECT_NAME/$resume_name/last*.ckpt)
    length=${#LAST_CKPTs[@]}
    last_idx=$((length - 1))
    MODEL_PATH=${LAST_CKPTs[$last_idx]} # MODEL_PATH="$PWD/output/jubilant-choi/swiftv2-frontier/FRONTIER-82/last.ckpt"
    if [ ! -z $MODEL_PATH ]; then
        RESUME_ARGS="--resume_ckpt_path $MODEL_PATH " # model is loaded in the trainer.fit(ckpt_path=resume_ckpt_path). So don't need --load_model_path when training.
        echo "find resume model: $MODEL_PATH"
    fi
fi
# Or you can manually set RESUME_ARGS like below
# RESUME_ARGS="--resume_ckpt_path output/jubilant-choi/swiftv2-pretraining/PRETRAIN-193/last.ckpt "

######################## END setup experiment ########################
######################################################################

######################################################################
###################### START running experiment ######################
# -----------------
# MPI-based launch
# -----------------
# Add this before the mpiexec command in your script:
IFS=',' read -ra HOSTS <<< "$BACKENDAI_CLUSTER_HOSTS"
hostfile=""

# Ensure main1 is added first
for host in "${HOSTS[@]}"; do
  if [[ "$host" == "main1" ]]; then
    hostfile+="${host}:${NRANKS_PER_NODE},"
  fi
done

for host in "${HOSTS[@]}"; do
  if [[ "$host" != "main1" ]]; then
    hostfile+="${host}:${NRANKS_PER_NODE},"
  fi
done

# Remove the trailing comma
hostfile=${hostfile%,}
echo "Generated hostfile: $hostfile"

cpus=$(python -c "import os;print(os.cpu_count())" 2>/dev/null || echo 1)
pe=$((cpus / NGPUS))
# MPI_ARG="--map-by numa --host $hostfile "
# MPI_ARG="--map-by numa:PE=$pe --bind-to core --host $hostfile"

export OE_REDIRECT="ALL"

MPI_ARG="--map-by ppr:${NRANKS_PER_NODE}:node --host $hostfile 
-x PYTHONPATH
-x PATH
-x OMP_NUM_THREADS
-x MASTER_ADDR
-x MASTER_PORT
-x WORLD_SIZE
-x NNODES
-x NRANKS_PER_NODE
-x NTOTRANKS
-x MPICH_GPU_SUPPORT_ENABLED
-x LIBRARY_PATH
-x NCCL_SOCKET_IFNAME
-x NCCL_IB_DISABLE
-x NCCL_SHM_DISABLE
-x NCCL_P2P_LEVEL
-x NCCL_NET_GDR_LEVEL
-x TORCH_EXTENSIONS_DIR
-x TRITON_CACHE_DIR
-x OE_REDIRECT"

### run the experiment ###
set_env_rank=${WORK_DIR}/sample_scripts/AICA/oe_redirect.sh
python_command="python3 project/main.py $TRAINER_ARGS $MAIN_ARGS $MODEL_ARGS $DEFAULT_ARGS $DATA_ARGS $OPTIONAL_ARGS $RESUME_ARGS"
COMMAND="mpiexec ${MPI_ARG} $set_env_rank ${python_command}"

echo "COMMAND=${COMMAND}"
${COMMAND} 2>&1 | tee $LOG_FILE

end_time=$(date +"%s")
elapsed=$(( end_time - start_time ))

echo "** End time: $(date)" | tee -a "$LOG_FILE"
echo "** Total runtime: ${elapsed}s" | tee -a "$LOG_FILE"