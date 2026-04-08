#!/bin/bash -l
#-S /bin/bash
#$ -P vkolagrp
#$ -pe omp 16
#$ -m bea
#$ -l gpus=2
#$ -l gpu_memory=48G
#$ -N eval_experiment_A
#$ -l h_rt=12:00:00
#$ -o logs/experiment_A/$JOB_NAME.$JOB_ID.out
#$ -e logs/experiment_A/$JOB_NAME.$JOB_ID.err

# Access the current working directory
cd /projectnb/vkolagrp/sbit/dynamic_route

# Job script logs
mkdir -p logs/experiment_A

# Activate the environment
module load cuda/12.8
module load java/21.0.4
module load miniconda
conda activate infer

# Use the conda env's own libstdc++ (GCC 14, has CXXABI_1.3.15) instead of
# any system/module gcc that is too old.
export LD_LIBRARY_PATH=/projectnb/vkolagrp/sbit/.conda/envs/infer/lib:${LD_LIBRARY_PATH:-}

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
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route 

# Print GPU information
GPU_UUID=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader | head -n 1)
echo "Assigned index=$CUDA_VISIBLE_DEVICES uuid=$GPU_UUID"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# Evaluate the model
python3 eval/evaluate.py \
    --ablation_samples 0