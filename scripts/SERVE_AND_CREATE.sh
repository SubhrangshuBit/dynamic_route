#!/bin/bash -l
#$ -P vkolagrp
#$ -pe omp 16
#$ -l gpus=4
#$ -l gpu_memory=48G
#$ -l h_rt=12:00:00
#$ -m bea
#$ -o logs/dataset/$JOB_NAME.$JOB_ID.out
#$ -e logs/dataset/$JOB_NAME.$JOB_ID.err

cd /projectnb/vkolagrp/sbit/dynamic_route
mkdir -p logs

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

python3 lib/data/review_QAs_batch.py \
    --input dataset/ghqa/GH_conversationsQAs_exploded_train.json \
    --output GHQA_conversationsQAs_expanded.json \
    --result_dir results/dataset/RUNNING_LOGS_QA_EXPANSION \
    --concurrency 64

# Shut down server
kill $SERVE_PID