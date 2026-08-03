#!/bin/bash -l
#-S /bin/bash
#$ -P vkolagrp
#$ -pe omp 16
#$ -m bea
#$ -l gpus=2
#$ -l gpu_memory=48G
#$ -N CKA_ALL_LORA
#$ -l h_rt=2:00:00
#$ -o logs/CKA_ALL_LORA/$JOB_NAME.$JOB_ID.out
#$ -e logs/CKA_ALL_LORA/$JOB_NAME.$JOB_ID.err

# Access the current working directory
cd /projectnb/vkolagrp/sbit/dynamic_route

# Job script logs
mkdir -p logs/CKA_ALL_LORA

# Activate the environment
module load cuda/12.8
module load gcc/12.2.0
module load python3/3.12.4
module load openmpi
module load uv
source dymerge/bin/activate

# Environment variables  (mirrors EVAL.sh)
export NLTK_DATA=/projectnb/vkolagrp/$USER/.cache/nltk_data           # NLTK data
export HF_HOME=/projectnb/vkolagrp/$USER/huggingface                  # Hugging Face home
export TRANSFORMERS_CACHE=$HF_HOME/transformers                       # Transformers cache
export HF_DATASETS_CACHE=$HF_HOME/datasets                            # HF datasets cache
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/$USER/.cache/vllm_cache    # vLLM cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton      # Triton cache
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache       # Torch compile cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL                                 # Torch distributed debug
export TORCHELASTIC_ERROR_FILE="$PWD/torchelastic_error.json"         # Torch elastic error file
export TOKENIZERS_PARALLELISM=false                                   # Disable tokenizer parallelism
export PYTORCH_ALLOC_CONF=expandable_segments:True                    # Reduce memory fragmentation
export CUBLAS_WORKSPACE_CONFIG=:4096:8                                # Deterministic cuBLAS ops
export LD_LIBRARY_PATH=$MPI_DIR/lib:$LD_LIBRARY_PATH                  # MPI shared libraries for DeepSpeed
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route

# Print GPU information
NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "Assigned index=$CUDA_VISIBLE_DEVICES"
echo "Using $NUM_GPUS GPUs"

# Pairwise CKA across all disease checkpoints.
# Samples are drawn from the single attribution JSON (n-samples disease records per task + equal normals).
# Produces results/cka/ALL_LORA_pairwise.png with an N×N heatmap per block type.
python attribution/compute_cka.py \
    --checkpoints \
        save_folder/checkpoints/ALL_LORA_PGD_N/Hemorrhage/checkpoint-520 \
        save_folder/checkpoints/ALL_LORA_PGD_N/TemporalAtrophy/checkpoint-720 \
        save_folder/checkpoints/ALL_LORA_PGD_N/FrontalAtrophy/checkpoint-300 \
    --attr-json dataset/naccqa/NACC_ATTR_DATA.json \
    --n-samples 25 \
    --epochs 1 \
    --device cuda:0 \
    --device2 cuda:1 \
    --output results/cka/