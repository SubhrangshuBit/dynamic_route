#!/bin/bash -l
#$ -P vkolagrp
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l h_rt=08:00:00
#$ -N attribution_pipeline
#$ -j y
#$ -o logs/attribution_pipeline.log

# Brain region attribution pipeline for Qwen3.5-4B radiology VLM
# Submitting: qsub scripts/ATTRIBUTION.sh
#
# To run CPU steps only (no GPU allocation needed), use:
# qsub -l gpus=0 -l h_rt=04:00:00 -N attribution_cpu scripts/ATTRIBUTION.sh --steps 1,2,3

set -e

PROJECT_DIR="/projectnb/vkolagrp/sbit/dynamic_route"
cd "${PROJECT_DIR}"

# ----------------------------------------------------------------
# Environment setup
# ----------------------------------------------------------------
module load cuda/12.8
module load gcc/12.2.0
module load python3/3.12.4
module load openmpi
module load uv
module load freesurfer/7.4.1       # provides mri_synthseg
source "${PROJECT_DIR}/dymerge/bin/activate"

export HF_HOME="/projectnb/vkolagrp/sbit/huggingface"
export PYTHONPATH="${PROJECT_DIR}"
export PYTHONUNBUFFERED=1

# Disable tokenizer parallelism warnings
export TOKENIZERS_PARALLELISM=false

# ----------------------------------------------------------------
# Step selection (override with: qsub -v STEPS=1,2,3 scripts/ATTRIBUTION.sh)
# ----------------------------------------------------------------
STEPS="${STEPS:-1,2,6,7,8}"

echo "========================================"
echo "Attribution pipeline: steps=${STEPS}"
echo "Project dir: ${PROJECT_DIR}"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-not set}"
echo "Date: $(date)"
echo "========================================"

# Create required output directories
mkdir -p logs
mkdir -p dataset/parcellations
mkdir -p dataset/roi_masks
mkdir -p dataset/roi_videos
mkdir -p results/attribution/gradmaps
mkdir -p results/attribution/scores_raw

# ----------------------------------------------------------------
# Run pipeline
# ----------------------------------------------------------------
python3 analysis/attribution_pipeline.py \
    --config analysis/attribution_config.yml \
    --steps "${STEPS}"

echo "========================================"
echo "Pipeline finished: $(date)"
echo "========================================"
