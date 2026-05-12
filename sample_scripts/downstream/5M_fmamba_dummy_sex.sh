#!/bin/bash
#SBATCH --job-name neuromamba_dummy
#SBATCH --nodes=1           # Highly recommend to use 1 node
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00         # Time for running job
#SBATCH --output=logs/dummy_%x-%j.o # '%j' means JOB ID
#SBATCH --error=logs/dummy_%x-%j.e

######################################################################
####################### START setup environment ######################
cd ${PROJECT_ROOT} # CHANGE here

# Actvate neuromamba environment
source ${CONDA_PREFIX:-$HOME/anaconda3}/etc/profile.d/conda.sh
conda activate ${NEUROMAMBA_VENV_PATH:-./neuromamba_env}

### Set seed & dataset ###
SEED=${seed_env:-1}
DATASET_NAMES="Dummy "
IMAGE_HOME='${HCP_HDF5_PATH:-/path/to/hcp_hdf5}/' # fMRI HDF5 data path
IMAGE_PATHS="
    ${IMAGE_HOME}/HCP_filtered_run1_MNI_to_TRs/ 
"

### Set hyperparameters ###
NRANKS_PER_NODE=${SLURM_TASKS_PER_NODE:-1}
NNODES=${SLURM_NNODES:-1}
let NTOTRANKS=${NRANKS_PER_NODE}*${NNODES}
strategy="deepspeed_stage_1"
precision=${precision_env:-"bf16"} # Default precision, can be overridden by precision_env
max_epochs=30 # For search, consider fewer epochs if possible
learning_rate=${lr_env:-1e-4} # Default LR, can be overridden by lr_env
weight_decay=1e-2
LOCAL_BATCH_SIZE=${local_batch_size_env:-4} # Default local batch size, can be overridden by local_batch_size_env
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
calc_loss_without_background_env=${calc_loss_without_background_env:-""}

echo "Using Configurations:"
echo "  patch_size: ${patch_size_val}"
echo "  input_scaling_method: ${input_scaling_method_val}"
echo "  sequence_length: ${sequence_length_val}"
echo "  stride_between_seq: ${stride_between_seq_val}"
echo "  stride_within_seq: ${stride_within_seq_val}"
echo "  learning_rate: ${learning_rate}"
echo "  clf_head: ${clf_head_env}"
echo "  calc_loss_without_background: ${calc_loss_without_background_env}"

### Weights & Biases logger setting ###
# Get exp_tags from environment variable, default to "default_config_test"
current_exp_tags=${exp_tags_env:-"default_config_run"}
tags="HCPsex limit_train_N96 fmamba ${current_exp_tags}"

# Get CUSTOM_RUN_ID from environment variable, default to a generic one
export CUSTOM_RUN_ID=${CUSTOM_RUN_ID_env:-"scratch_E${embed_dim}HCPsexS${SEED}"}
export WANDB_PROJECT_NAME="${WANDB_PROJECT_NAME:-neuromamba-debug}"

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

finetune_base_args="$finetune_optional_args --use_hdf5 --model fmamba --clf_head_version $clf_head_env --downstream_task sex --downstream_task_type classification --limit_training_samples 96 $calc_loss_without_background_env "


### Set other arguments ###
TRAINER_ARGS="--max_epochs $max_epochs --accelerator gpu --precision $precision --num_nodes $NNODES --devices $NRANKS_PER_NODE --strategy $strategy " # specify the number of gpus as '--devices'
MAIN_ARGS="--seed $SEED $finetune_base_args --classifier_module v6 --loggername wandb --project_name $WANDB_PROJECT_NAME "
MODEL_ARGS="--grad_clip --use_scheduler --gamma 0.5 --cycle 1.0  --warmup 0.05 --learning_rate $learning_rate --weight_decay $weight_decay 
 $pretrain_args --augment_during_training --embed_dim $embed_dim --patch_size ${patch_size_val} --depths $depth "
DATA_ARGS="--dataset_split_num 1 --input_scaling_method ${input_scaling_method_val} --dataset_name $DATASET_NAMES --image_path $IMAGE_PATHS 
 --train_split 0.8 --val_split 0.1 --batch_size $LOCAL_BATCH_SIZE --eval_batch_size $LOCAL_BATCH_SIZE --img_size 96 96 96 ${sequence_length_val} --sequence_length ${sequence_length_val} 
 --stride_between_seq ${stride_between_seq_val} --stride_within_seq ${stride_within_seq_val} --num_workers 2 --pin_memory --persistent_workers "
DEFAULT_ARGS=''
OPTIONAL_ARGS="--wandb_tags $tags head:$clf_head_env embed:$embed_dim depth:$depth $precision N$NNODES lr:${learning_rate} wd:${weight_decay}  use_flashattn lr_scaling:none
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
python_command="python project/main.py $TRAINER_ARGS $MAIN_ARGS $MODEL_ARGS $DEFAULT_ARGS $DATA_ARGS $OPTIONAL_ARGS $RESUME_ARGS"
echo ${python_command}
$python_command