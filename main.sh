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

mkdir -p logs
source ~/.bashrc
MASTER_PORT=$(( (RANDOM % 20000) + 10000 ))

GPU_UUID=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader | head -n 1)
echo "Assigned index=$CUDA_VISIBLE_DEVICES uuid=$GPU_UUID"

PYTHONNOUSERSITE=1 singularity exec --nv \
    --overlay overlay.img:ro \
    -B /projectnb:/projectnb \
    -B /scratch:/scratch \
    # /projectnb/ivc-ml/dlteif/neurovlm/vlm_latest.sif \
    bash -lc 'bash -s' << 'INCONTAINER'
set -euo pipefail

NUMSLICES=128
IMGSIZE=128

export HF_HOME=/projectnb/vkolagrp/sbit/huggingface
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export NCCL_IB_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export HYDRA_FULL_ERROR=1
export PYTHONFAULTHANDLER=1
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

accelerate launch --num_processes 1 --num_machines 1 --gpu_ids 1 --mixed_precision bf16 main.py -cn cfg_instructiontuningQA \
test=False ++train.debug=False ++pipeline.cfg.max_frames=${NUMSLICES} ++pipeline.cfg.as_video=True ++pipeline.cfg.visionmodel.cfg.img_size=${IMGSIZE} \
dataset=nacc ++dataset.cfg.img_size=${IMGSIZE} ++dataset.cfg.subset_name="Hemorrhage"
INCONTAINER