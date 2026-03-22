# Singularity image (pull once with: singularity pull docker://vllm/vllm-openai:v0.11.2)
SIF=/projectnb/vkolagrp/sbit/.singularity/vllm-openai_v0.11.2.sif

# Environment variables (passed into container via --env)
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

# Serve the model via Singularity container (bypasses GLIBC 2.28 limitation)
VLLM_RPC_TIMEOUT=100000 singularity exec --nv \
    --bind /projectnb/vkolagrp \
    --env HF_HOME=$HF_HOME \
    --env TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE \
    --env HF_DATASETS_CACHE=$HF_DATASETS_CACHE \
    --env VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT \
    --env TRITON_CACHE_DIR=$TRITON_CACHE_DIR \
    --env TORCH_COMPILE_CACHE_DIR=$TORCH_COMPILE_CACHE_DIR \
    --env TORCH_DISTRIBUTED_DEBUG=$TORCH_DISTRIBUTED_DEBUG \
    --env TORCHELASTIC_ERROR_FILE=$TORCHELASTIC_ERROR_FILE \
    --env TOKENIZERS_PARALLELISM=$TOKENIZERS_PARALLELISM \
    $SIF \
    vllm serve Qwen/Qwen3-Next-80B-A3B-Instruct \
        --distributed-executor-backend mp \
        --tensor_parallel_size 4 \
        --gpu-memory-utilization 0.90 \
        --api-key token-abc123 \
        --max-model-len 32768 \
        --enforce-eager