#!/bin/bash -l
#$ -P vkolagrp
#$ -pe omp 16
#$ -l gpus=4
#$ -l gpu_memory=48G
#$ -l h_rt=12:00:00
#$ -m bea
#$ -o logs/parse_reports_GH/$JOB_NAME.$JOB_ID.out
#$ -e logs/parse_reports_GH/$JOB_NAME.$JOB_ID.err

cd /projectnb/vkolagrp/sbit/dynamic_route

# --- Serve ---
source scripts/SERVE.sh &
SERVE_PID=$!
echo "vllm server started (PID=$SERVE_PID)"

# Wait for server to be ready
echo "Waiting for vllm server..."
until curl -sf http://localhost:8000/health > /dev/null 2>&1; do sleep 10; done
echo "vllm server is ready."

# --- Create ---
module load miniconda
conda activate /projectnb/vkolagrp/brucejia/.conda/envs/inference

echo "Loading parsing function..."
python3 lib/data/parse_reports.py \
    --input /projectnb/vkolagrp/projects/neurovlm/data/GradientHealth_parsed_reports_with_QC_with_retry_full.csv \
    --output dataset/ghqa/GH_assignments.json \
    --concurrency 64

# Shut down server
kill $SERVE_PID