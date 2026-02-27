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

source ~/.bashrc
MASTER_PORT=$(( (RANDOM % 20000) + 10000 ))

GPU_UUID=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader | head -n 1)
echo "Assigned index=$CUDA_VISIBLE_DEVICES uuid=$GPU_UUID"

set -euo pipefail

NUMSLICES=224
IMGSIZE=128

export NLTK_DATA=/projectnb/vkolagrp/sbit/.cache/nltk_data
export HF_HOME=/projectnb/vkolagrp/sbit/huggingface
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache
export NCCL_IB_DISABLE=1
export HYDRA_FULL_ERROR=1
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCHELASTIC_ERROR_FILE="$PWD/torchelastic_error.json"

echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
python - <<'PY'
import os
print("CVD in python:", os.environ.get("CUDA_VISIBLE_DEVICES"))
PY
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTORCH_NVML_BASED_CUDA_CHECK=1

accelerate launch \
  --num_processes 1 \
  --num_machines 1 \
  --gpu_ids $CUDA_VISIBLE_DEVICES \
  --mixed_precision bf16 \
  main.py -cn cfg_instructiontuningQA \
  logging=no \
  eval=gen_metrics \
  test=True \
  ++train.debug=False \
  ++train.logdir="results/Qwen3-VL-8B-Instruct-bf16_QAinstructionTuningSFT_video_maxframes${NUMSLICES}_imgsize${IMGSIZE}/baseline/" \
  ++pipeline.cfg.max_frames=${NUMSLICES} \
  ++pipeline.cfg.as_video=True \
  ++pipeline.cfg.visionmodel.cfg.img_size=${IMGSIZE} \
  dataset=nacc \
  ++dataset.cfg.img_size=${IMGSIZE} \
  ++train.resume_train=False \
#   ++train.resume_model="checkpoints/checkpoint-25000" \
  ++trainer.args.max_steps=100000 \
  ++trainer.args.save_steps=5000 \
  ++trainer.args.per_device_eval_batch_size=1 \
  ++eval.predict_chunk_size=200
