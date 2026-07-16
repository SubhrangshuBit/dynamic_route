#!/bin/bash -l
#-S /bin/bash
#$ -P vkolagrp
#$ -pe omp 8
#$ -m bea
#$ -l gpus=2
#$ -l gpu_memory=48G
#$ -N eval_hf_experiment
#$ -l h_rt=12:00:00
#$ -o logs/experiment_B/$JOB_NAME.$JOB_ID.out
#$ -e logs/experiment_B/$JOB_NAME.$JOB_ID.err

# Access the current working directory
cd /projectnb/vkolagrp/sbit/dynamic_route

# Job script logs
mkdir -p logs/experiment_A

# Activate the environment  (infer conda env, same as EVAL.sh)
module load cuda/12.8
module load gcc/12.2.0
module load python3/3.12.4
module load openmpi
module load uv
source dymerge/bin/activate

# Environment variables  (mirrors MAIN.sh)
export NLTK_DATA=/projectnb/vkolagrp/$USER/.cache/nltk_data          # NLTK data
export HF_HOME=/projectnb/vkolagrp/$USER/huggingface                  # Hugging Face home
export TRANSFORMERS_CACHE=$HF_HOME/transformers                        # Transformers cache
export HF_DATASETS_CACHE=$HF_HOME/datasets                            # HF datasets cache
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/$USER/.cache/vllm_cache    # vLLM cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton       # Triton cache
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache       # Torch compile cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL                                  # Torch distributed debug
export TORCHELASTIC_ERROR_FILE="$PWD/torchelastic_error.json"          # Torch elastic error file
export TOKENIZERS_PARALLELISM=false                                    # Disable tokenizer parallelism
export PYTORCH_ALLOC_CONF=expandable_segments:True                     # Reduce memory fragmentation
export CUBLAS_WORKSPACE_CONFIG=:4096:8                                  # Deterministic cuBLAS ops
export LD_LIBRARY_PATH=$MPI_DIR/lib:$LD_LIBRARY_PATH                  # MPI shared libraries for DeepSpeed
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/dymerge

# Print GPU information  (mirrors MAIN.sh)
FIRST_GPU=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d',' -f1)
GPU_UUID=$(nvidia-smi -i "$FIRST_GPU" --query-gpu=uuid --format=csv,noheader | head -n 1)
NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "Assigned index=$CUDA_VISIBLE_DEVICES uuid=$GPU_UUID"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Using $NUM_GPUS GPUs"

# Evaluate with accelerate + DeepSpeed  (matches MAIN.sh accelerate launch pattern;
# uses ds_config_inference.json — ZeRO-0 + bf16 with no training-specific settings)
# accelerate launch \
#   --num_processes $NUM_GPUS \
#   --num_machines 1 \
#   --gpu_ids "$CUDA_VISIBLE_DEVICES" \
#   --mixed_precision bf16 \
#   --deepspeed_config_file configs/deepspeed/ds_config_inference.json \
#   eval/evaluate.py

# Evaluate TaLoS
# ds="Hemorrhage"
# exp="talos_baseline"
# ckpt="checkpoint-40"
# result_dir="results/${exp}/${ds}/"
# logs_save_dir="save_folder/logs/${exp}/${ds}/"
# model_path="save_folder/checkpoints/${exp}/${ds}/${ckpt}"

# accelerate launch \
#   --num_processes $NUM_GPUS \
#   --num_machines 1 \
#   --gpu_ids "$CUDA_VISIBLE_DEVICES" \
#   --mixed_precision bf16 \
#   --deepspeed_config_file configs/deepspeed/ds_config_inference.json \
#   talos/evaluate_talos.py \
#     --model_path    ${model_path} \
#     --config        talos/talos_config.yml \
#     --dataset_name  ${ds} \
#     --dataset_path  dataset/naccqa/${ds}/NACC_DATA_test.json \
#     --result_dir    ${result_dir} \
#     --logs_save_dir ${logs_save_dir} \
#     --video_folder  vllm_cache/${ds}