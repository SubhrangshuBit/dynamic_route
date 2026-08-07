#!/bin/bash -l
#-S /bin/bash
# Set SCC project
#$ -P vkolagrp

# Request CPUs (typically # GPUs * 2)
#$ -pe omp 16

#$ -m bea

# Request GPU 
#$ -l gpus=4
#$ -l gpu_memory=48G

#$ -l h_rt=12:00:00
#$ -o logs/ablation/ALL/$JOB_NAME.$JOB_ID.out
#$ -e logs/ablation/ALL/$JOB_NAME.$JOB_ID.err

# Access the current working directory
cd /projectnb/vkolagrp/sbit/dynamic_route

# Job script logs
mkdir -p logs/ablation/ALL

# Activate the environment
module load miniconda
conda activate neurolab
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

# Hemorrhage
python3 eval/eval_naccqa.py \
    --dataset_name Hemorrhage \
    --dataset_path dataset/naccqa/Hemorrhage/NACC_conversationsQAs_exploded_test.json \
    --logs_save_dir save_folder/logs/ablation/Hemorrhage/ \
    --result_dir results/ablation/Hemorrhage/ \
    --video_folder vllm_cache/Hemorrhage/

# Temporal Atrophy
python3 eval/eval_naccqa.py \
    --dataset_name TemporalAtrophy \
    --dataset_path dataset/naccqa/TemporalAtrophy/NACC_conversationsQAs_exploded_test.json \
    --logs_save_dir save_folder/logs/ablation/TemporalAtrophy/ \
    --result_dir results/ablation/TemporalAtrophy/ \
    --video_folder vllm_cache/TemporalAtrophy/

# Frontal Atrophy
python3 eval/eval_naccqa.py \
    --dataset_name FrontalAtrophy \
    --dataset_path dataset/naccqa/FrontalAtrophy/NACC_conversationsQAs_exploded_test.json \
    --logs_save_dir save_folder/logs/ablation/FrontalAtrophy/ \
    --result_dir results/ablation/FrontalAtrophy/ \
    --video_folder vllm_cache/FrontalAtrophy/

# White Matter Hyperintensity
python3 eval/eval_naccqa.py \
    --dataset_name WhiteMatterHyperintensity \
    --dataset_path dataset/naccqa/WhiteMatterHyperintensity/NACC_conversationsQAs_exploded_test.json \
    --logs_save_dir save_folder/logs/ablation/WhiteMatterHyperintensity/ \
    --result_dir results/ablation/WhiteMatterHyperintensity/ \
    --video_folder vllm_cache/WhiteMatterHyperintensity/