# Activate the environment
module load miniconda
conda activate /projectnb/vkolagrp/brucejia/.conda/envs/testing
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

# Serve the model
VLLM_RPC_TIMEOUT=100000 vllm serve Qwen/Qwen3-Next-80B-A3B-Instruct \
    --distributed-executor-backend mp \
    --tensor_parallel_size 4 \
    --gpu-memory-utilization 0.90 \
    --api-key token-abc123 \
    --max-model-len 32768 \
    --enforce-eager