#!/bin/bash -l
#$ -P vkolagrp
#$ -pe omp 32
#$ -l gpus=2
#$ -l gpu_memory=48G
#$ -l h_rt=12:00:00
#$ -m bea
#$ -N MAIN
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log

# Usage:
#   qsub scripts/MAIN.sh <experiment> <datasets> <folds>
#   qsub -N O1_BMC_f0 scripts/MAIN.sh O1_3CV BMC 0   # -N overrides the log name

cd /projectnb/vkolagrp/sbit/dynamic_route
EXPERIMENT="${1:-B1_3CV}"
read -r -a DATASETS <<< "${2:-BSH}"
read -r -a FOLDS    <<< "${3:-0}"

module load miniconda
module load cuda/12.8
module load gcc/12.2.0
module load openmpi
conda activate train
set -euo pipefail

export NLTK_DATA=/projectnb/vkolagrp/$USER/.cache/nltk_data
export HF_HOME=/projectnb/vkolagrp/$USER/huggingface
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache
export TORCHELASTIC_ERROR_FILE="$PWD/torchelastic_error.json"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=${MPI_DIR:-}/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/
DEEPSPEED_CONFIG=configs/deepspeed/ds_config.json

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NUM_GPUS=$(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | wc -l)
else
    NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
fi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>} | NUM_GPUS=$NUM_GPUS"

for fold in "${FOLDS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        echo "==== TR_${EXPERIMENT}_${ds}_fold${fold} ===="
        accelerate launch \
            --num_processes "$NUM_GPUS" \
            --num_machines 1 \
            --mixed_precision bf16 \
            --deepspeed_config_file "$DEEPSPEED_CONFIG" \
            main.py \
                --fold "$fold" \
                --dataset_name "$ds" \
                --experiment_name "$EXPERIMENT" || echo "FAILED: ${ds}_fold${fold}" >&2
    done
done
