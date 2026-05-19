#!/bin/bash -l
cd /projectnb/vkolagrp/sbit/dynamic_route
module load cuda/12.8
module load gcc/12.2.0
module load python3/3.12.4
module load openmpi
module load uv
source dymerge/bin/activate

export NLTK_DATA=/projectnb/vkolagrp/$USER/.cache/nltk_data
export HF_HOME=/projectnb/vkolagrp/$USER/huggingface
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/$USER/.cache/vllm_cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCHELASTIC_ERROR_FILE="$PWD/torchelastic_error.json"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=$MPI_DIR/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/dymerge

NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES | NUM_GPUS=$NUM_GPUS"

python -m talos.score_weights talos/talos_config.yml \
    dataset/naccqa/NACC_ATTR_DATA.json \
    FrontalAtrophy \
    dataset/talos_masks/FrontalAtrophy_weight_masks.pt \
    0.7 64