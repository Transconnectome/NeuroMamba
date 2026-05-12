#!/bin/bash -l
#PBS -A NeuroX
#PBS -N Phase1_51M_default
#PBS -q debug-scaling
#PBS -l select=31
#PBS -l walltime=6:00:00
#PBS -l filesystems=home:flare
#PBS -k doe
#PBS -j oe
#PBS -o ${PROJECT_ROOT}/logs/pbs/1_search_configuration/51M_default_N31.txt

### Set notificiation
trap 'pbs_end_notification $PBS_JOBID $PBS_JOBNAME' EXIT
pbs_start_notification $PBS_JOBID $PBS_JOBNAME

######################################################################
####################### START setup environment ######################
cd ${PROJECT_ROOT} # CHANGE here

### load modules and conda venv ###
module use /soft/datascience/frameworks_optimized/
module load frameworks_optimized

module load copper
MY_VENV_PATH=${VENV_PATH}
MY_VENV_SITE_PACKAGES=${MY_VENV_PATH}/lib/python3.10/site-packages
COPPER_SITE_PACKAGES=/tmp/${USER}/copper/${MY_VENV_SITE_PACKAGES}
COPPER_PATH=/tmp/${USER}/copper/${MY_VENV_PATH}/bin:${PATH}
launch_copper.sh
source /tmp/${USER}/copper${VENV_PATH}/bin/activate


### setup environment variables (oneCCL) ### 
# https://docs.alcf.anl.gov/aurora/data-science/frameworks/oneCCL/e
export CCL_PROCESS_LAUNCHER=pmix  
export CCL_ATL_TRANSPORT=mpi
export CCL_ALLREDUCE_SCALEOUT="direct:0-1048576;rabenseifner:1048577-max"  # currently best allreduce algorithm at large scale
# export CCL_BCAST=double_tree # disabled

export CCL_KVS_MODE=mpi
export CCL_CONFIGURATION_PATH=""
export CCL_CONFIGURATION=cpu_gpu_dpcpp
export CCL_KVS_CONNECTION_TIMEOUT=600 

export CCL_ZE_CACHE_OPEN_IPC_HANDLES_THRESHOLD=1024
export CCL_KVS_USE_MPI_RANKS=1

export MPI_PROVIDER=$FI_PROVIDER
unset MPIR_CVAR_CH4_POSIX_COLL_SELECTION_TUNING_JSON_FILE
unset MPIR_CVAR_CH4_COLL_SELECTION_TUNING_JSON_FILE
unset MPIR_CVAR_COLL_SELECTION_TUNING_JSON_FILE

export FI_MR_CACHE_MONITOR=userfaultfd # newly added

### setup MPI ###
NNODES=`wc -l < $PBS_NODEFILE`
NRANKS_PER_NODE=12
NTOTRANKS=$(( NNODES * NRANKS_PER_NODE ))
echo "** NUM_OF_NODES= ${NNODES} TOTAL_NUM_RANKS= ${NTOTRANKS} RANKS_PER_NODE= ${NRANKS_PER_NODE}"
export CPU_BIND="verbose,list:4-7:8-11:12-15:16-19:20-23:24-27:56-59:60-63:64-67:68-71:72-75:76-79" # 12 ppn with each rank having 4 cores
MPI_ARG="-n ${NTOTRANKS} --ppn ${NRANKS_PER_NODE} --cpu-bind=${CPU_BIND} --genvall --genv=PYTHONPATH=${COPPER_SITE_PACKAGES} --genv=PATH=${COPPER_PATH}"
export MPICH_GPU_SUPPORT_ENABLED=1 
export LIBRARY_PATH=$LD_LIBRARY_PATH
export MASTER_ADDR=$(head -n 1 $PBS_NODEFILE)
export MASTER_PORT=29500
export WORLD_SIZE=$NTOTRANKS

### setup deepspeed env file ###
export TORCH_EXTENSIONS_DIR=$PWD/deepspeed
echo "PATH=$PATH" > .deepspeed_env
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >> .deepspeed_env
echo "CPATH=$CPATH" >> .deepspeed_env
echo "TORCH_EXTENSIONS_DIR=$PWD/deepspeed" >> .deepspeed_env
export TRITON_CACHE_DIR="$PWD/.triton"

### proxy settings ###
# https://docs.alcf.anl.gov/aurora/getting-started-on-aurora/?h=#proxy
export HTTP_PROXY="http://proxy.alcf.anl.gov:3128"
export HTTPS_PROXY="http://proxy.alcf.anl.gov:3128"
export http_proxy="http://proxy.alcf.anl.gov:3128"
export https_proxy="http://proxy.alcf.anl.gov:3128"
export ftp_proxy="http://proxy.alcf.anl.gov:3128"
######################## END setup environment #######################
######################################################################

######################################################################
####################### START setup experiment #######################
### Set seed & dataset ###
SEED=1
DATASET_NAMES="S1200 "
IMAGE_HOME='${IMAGE_HOME}/' # fMRI HDF5 data path
IMAGE_PATHS="
    ${IMAGE_HOME}/HCP_filtered_run1_MNI_to_TRs/ 
"

### Set hyperparameters ###
strategy="deepspeed_stage_1"
precision=${precision_env:-"32"} # Default precision, can be overridden by precision_env
max_epochs=5 # For search, consider fewer epochs if possible
learning_rate=${lr_env:-1e-4} # Default LR, can be overridden by lr_env
weight_decay=1e-2
LOCAL_BATCH_SIZE=${local_batch_size_env:-2} # Default local batch size, can be overridden by local_batch_size_env
let GLOBAL_BATCH_SIZE=${LOCAL_BATCH_SIZE}*${NTOTRANKS}
echo "Global batch size: ${GLOBAL_BATCH_SIZE}"

### Set configurations from environment variables or use defaults ###
## model related
embed_dim=256 # This script is for 5M model, so embed_dim is fixed for this script.
depth=12 # This script is for 5M model, so depth is fixed for this script.
# For patch_size and mask_patch_size, ensure the string format "X Y Z T" is maintained.
patch_size_val=${patch_size_env:-"6 6 6 2"}
input_scaling_method_val=${input_scaling_method_env:-znorm_minback}
sequence_length_val=${sequence_length_env:-20}
stride_between_seq_val=${stride_between_seq_env:-1}
stride_within_seq_val=${stride_within_seq_env:-1}
clf_head_env=${clf_head_env:-v1} # Default classifier head version, can be overridden by clf_head_env
echo "Using Configurations:"
echo "  patch_size: ${patch_size_val}"
echo "  input_scaling_method: ${input_scaling_method_val}"
echo "  sequence_length: ${sequence_length_val}"
echo "  stride_between_seq: ${stride_between_seq_val}"
echo "  stride_within_seq: ${stride_within_seq_val}"
echo "  learning_rate: ${learning_rate}"
echo "  clf_head: ${clf_head_env}"

### Weights & Biases logger setting ###
# Get exp_tags from environment variable, default to "default_config_test"
current_exp_tags=${exp_tags_env:-"default_config_run"}
tags="search_configuration fmamba ${current_exp_tags}"

# Get CUSTOM_RUN_ID from environment variable, default to a generic one
export CUSTOM_RUN_ID=${CUSTOM_RUN_ID_env:-"scratch_E${embed_dim}HCPsexS${SEED}"}
export WANDB_PROJECT_NAME="jubilant-choi/fmri-mamba"

echo "W&B Project: $WANDB_PROJECT_NAME"
echo "W&B Run ID: $CUSTOM_RUN_ID"
echo "W&B Tags: $tags"

## Check if wandb custom run_id is saved in wandb_id folder, and resume experiment
wandb_id_file=$(ls wandb_id/${CUSTOM_RUN_ID}_id.txt | head -n 1)
if [ ! -z $wandb_id_file ]; then
    resume_name=$(cat $wandb_id_file)
    echo "find resume_name: $resume_name"
fi

pretrained_wandb_id_file=$(ls wandb_id/${PRETRAIN_CUSTOM_RUN_ID_env}_id.txt | head -n 1)
if [ ! -z $pretrained_wandb_id_file ]; then
    pretrained_resume_name=$(cat $pretrained_wandb_id_file)
    MODEL_PATH="$PWD/output/$WANDB_PROJECT_NAME/$pretrained_resume_name/last.ckpt" # pre-trainining not finished yet
    pretrained_ckpt=$(ls -d $MODEL_PATH | head -n 1)
    if [ ! -z $pretrained_ckpt ]; then
        echo "find pretrained model: $pretrained_ckpt"
        finetune_ckpt_args="--load_model_path $pretrained_ckpt --load_ds_ckpt_manually"
        finetune_optional_args="--freeze_feature_extractor "
    fi
fi

finetune_base_args="$finetune_optional_args --use_hdf5 --model fmamba --clf_head_version $clf_head_env --downstream_task sex --downstream_task_type classification 
--limit_training_samples 96 --subject_sampling_method psm --balanced_training_samples  --balanced_validation_samples  --balanced_test_samples "


### Set other arguments ###
TRAINER_ARGS="--max_epochs $max_epochs --precision $precision --num_nodes $NNODES --devices $NRANKS_PER_NODE --strategy $strategy " # specify the number of gpus as '--devices'
MAIN_ARGS="--seed $SEED $finetune_base_args --classifier_module v6 --loggername tensorboard --project_name $WANDB_PROJECT_NAME "
MODEL_ARGS="--grad_clip --use_scheduler --gamma 0.5 --cycle 1.0  --warmup 0.05 --learning_rate $learning_rate --weight_decay $weight_decay 
 $pretrain_args --augment_during_training --embed_dim $embed_dim --patch_size ${patch_size_val} --depth $depth "
DATA_ARGS="--dataset_split_num 1 --input_scaling_method ${input_scaling_method_val} --dataset_name $DATASET_NAMES --image_path $IMAGE_PATHS 
 --train_split 0.8 --val_split 0.1 --batch_size $LOCAL_BATCH_SIZE --eval_batch_size $LOCAL_BATCH_SIZE --img_size 96 96 96 ${sequence_length_val} --sequence_length ${sequence_length_val} 
 --stride_between_seq ${stride_between_seq_val} --stride_within_seq ${stride_within_seq_val} --num_workers 2 --pin_memory --persistent_workers "
DEFAULT_ARGS=''
OPTIONAL_ARGS="--wandb_tags $tags embed:$embed_dim depth:$depth $precision N$NNODES lr:${learning_rate} wd:${weight_decay}  use_flashattn aurora lr_scaling:none
--use_subj_dict --lr_scaling none --use_flashattn --valid_only "

### Find and set resume wandb ckpt ###
if [ ! -z "${resume_name}" ]; then
    MODEL_PATH="$PWD/output/$WANDB_PROJECT_NAME/$resume_name/last.ckpt" # MODEL_PATH="$PWD/output/jubilant-choi/swiftv2-frontier/FRONTIER-82/last.ckpt"
    model_file=$(ls $MODEL_PATH | head -n 1)
    if [ ! -z $model_file ]; then
        RESUME_ARGS="--resume_ckpt_path $MODEL_PATH " # model is loaded in the trainer.fit(ckpt_path=resume_ckpt_path). So don't need --load_model_path when training.
        echo "find resume model: $model_file"
    else
        RESUME_ARGS="${finetune_ckpt_args}"
    fi
else
    RESUME_ARGS="${finetune_ckpt_args}"
fi

# Or you can manually set RESUME_ARGS like below
# RESUME_ARGS="--resume_ckpt_path output/jubilant-choi/swiftv2-pretraining/PRETRAIN-193/last.ckpt "

######################## END setup experiment ########################
######################################################################

######################################################################
###################### START running experiment ######################
### run the experiment ###
export LOGLEVEL=INFO
outerr_redirection="sample_scripts/oe_redirect_RANK0_output_error.sh"
python_command="python project/main.py $TRAINER_ARGS $MAIN_ARGS $MODEL_ARGS $DEFAULT_ARGS $DATA_ARGS $OPTIONAL_ARGS $RESUME_ARGS"
COMMAND="mpiexec ${MPI_ARG} ${outerr_redirection} ${python_command}"
echo "COMMAND=${COMMAND}"
${COMMAND} 