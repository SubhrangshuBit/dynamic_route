#!/bin/bash -l
#-S /bin/bash
#$ -P vkolagrp
#$ -pe omp 16
#$ -m bea
#$ -l gpus=2
#$ -l gpu_memory=48G
#$ -N eval_experiment_B_vllm
#$ -l h_rt=12:00:00
#$ -o logs/experiment_B/$JOB_NAME.$JOB_ID.out
#$ -e logs/experiment_B/$JOB_NAME.$JOB_ID.err

# Access the current working directory
cd /projectnb/vkolagrp/sbit/dynamic_route

# Job script logs
mkdir -p logs/experiment_B

# =============================================================================
# Step 1: Merge LoRA adapters to disk  (dymerge / PEFT env)
# =============================================================================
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
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=$MPI_DIR/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route

echo "=== Step 1: Merging LoRA adapters to disk ==="
MERGED_PATH=$(python3 eval/merge_adapters.py --dry_run 2>/dev/null \
    | grep "^Target merged path:" | awk '{print $NF}')
python3 eval/merge_adapters.py
echo "Merged model path: $MERGED_PATH"

deactivate

# =============================================================================
# Step 2: vLLM inference on the merged checkpoint  (infer env)
# =============================================================================
module unload gcc/12.2.0
module unload python3/3.12.4
module unload openmpi
module unload uv
module load java/21.0.4
module load miniconda
conda activate infer

# Use the conda env's own libstdc++ (GCC 14, has CXXABI_1.3.15) instead of
# any system/module gcc that is too old.
export LD_LIBRARY_PATH=/projectnb/vkolagrp/sbit/.conda/envs/infer/lib:${LD_LIBRARY_PATH:-}

export VLLM_CACHE_ROOT=/projectnb/vkolagrp/$USER/.cache/vllm_cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCHELASTIC_ERROR_FILE="$PWD/torchelastic_error.json"
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route

GPU_UUID=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader | head -n 1)
echo "Assigned index=$CUDA_VISIBLE_DEVICES uuid=$GPU_UUID"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

echo "=== Step 2: vLLM inference on merged model ==="
# The merged model is fully merged (no LoRA); pass it directly as --model_name.
# --use_lora is intentionally omitted (defaults to False).
python3 eval/evaluate_vllm.py \
    --model_name "$MERGED_PATH"
