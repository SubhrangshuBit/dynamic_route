#!/bin/bash -l

cd /projectnb/vkolagrp/sbit/dynamic_route
module load miniconda
module load cuda/12.8
module load gcc/12.2.0
module load openmpi
conda activate train


export NLTK_DATA=/projectnb/vkolagrp/$USER/.cache/nltk_data             # NLTK data
export HF_HOME=/projectnb/vkolagrp/$USER/huggingface                    # Hugging Face home
export TRANSFORMERS_CACHE=$HF_HOME/transformers                         # Transformers cache
export HF_DATASETS_CACHE=$HF_HOME/datasets                              # Hugging Face datasets cache
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/$USER/.cache/vllm_cache      # vLLM cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton        # Triton cache
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache         # Torch compile cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL                                   # Torch distributed debug
export TORCHELASTIC_ERROR_FILE="$PWD/torchelastic_error.json"           # Torch elastic error file
export TOKENIZERS_PARALLELISM=false                                     # Disable tokenizer parallelism
export PYTORCH_ALLOC_CONF=expandable_segments:True                      # Reduce memory fragmentation
export LD_LIBRARY_PATH=$MPI_DIR/lib:$LD_LIBRARY_PATH                    # MPI shared libraries for DeepSpeed
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/

NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES | NUM_GPUS=$NUM_GPUS"

accelerate launch \
  --num_processes $NUM_GPUS \
  --num_machines 1 \
  --mixed_precision bf16 \
  --deepspeed_config_file configs/deepspeed/ds_config.json \
  eval/evaluate.py \
    --dataset_name  LHMC \
    --dataset_path  dataset/clinicalqa/LHMC/LHMC_DATA_test.json \
    --video_folder  vllm_cache/LHMC/ \
    --seed          42 \
    --use_lora True \
    --lora_path save_folder/checkpoints/B1_3CV/LHMC/fold0/checkpoint-souped