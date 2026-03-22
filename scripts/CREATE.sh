#!/bin/bash -l
#-S /bin/bash
# Set SCC project
#$ -P vkolagrp

# Request 4 CPUs
#$ -pe omp 16

#$ -m bea

# Request 1 GPU 
#$ -l gpus=1
#$ -l gpu_type=H200
#$ -l mem_per_core=8G

#$ -l h_rt=72:00:00
#$ -o logs/$JOB_NAME.$JOB_ID.out
#$ -e logs/$JOB_NAME.$JOB_ID.err

# Activate the environment
module load miniconda
conda activate /projectnb/vkolagrp/brucejia/.conda/envs/inference
module load cuda

# Environment variables
export NLTK_DATA=/projectnb/vkolagrp/$USER/.cache/nltk_data # NLTK data
export HF_HOME=/projectnb/vkolagrp/$USER/huggingface # Hugging Face home
export TRANSFORMERS_CACHE=$HF_HOME/transformers # Transformers cache
export HF_DATASETS_CACHE=$HF_HOME/datasets # Hugging Face datasets cache
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/$USER/.cache/vllm_cache # vLLM cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton # Triton cache
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache # Torch compile cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL # Torch distributed debug
export TORCHELASTIC_ERROR_FILE="$PWD/torchelastic_error.json" # Torch elastic error file
export TOKENIZERS_PARALLELISM=false # Disable tokenizer parallelism

# Print GPU information
GPU_UUID=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader | head -n 1)
echo "Assigned index=$CUDA_VISIBLE_DEVICES uuid=$GPU_UUID"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# Create the dataset
python3 lib/data/review_QAs_batch.py \
    --input dataset/ghqa/GH_conversationsQAs_exploded_train.json \
    --output GHQA_conversationsQAs_expanded.json \
    --result_dir results/dataset/RUNNING_LOGS_QA_EXPANSION \
    --concurrency 64