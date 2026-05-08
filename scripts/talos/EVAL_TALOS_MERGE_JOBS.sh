#!/bin/bash -l
# scripts/talos/EVAL_TALOS_MERGE_JOBS.sh — Submit merge + evaluation jobs for TALOS.
#
# Each job:
#   1. Runs talos/merge_talos.py (CPU) to compose task vectors from per-disease
#      checkpoints into a single merged HF model checkpoint.
#   2. Evaluates the merged checkpoint on one test dataset via talos/evaluate_talos.py.
#
# Usage:
#   bash scripts/talos/EVAL_TALOS_MERGE_JOBS.sh

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

# ── Checkpoint paths (one per disease) ───────────────────────────────────────
# Edit checkpoint numbers to match your saved checkpoints.
TALOS_H_CKPT="save_folder/checkpoints/talos_baseline/Hemorrhage/checkpoint-300"
TALOS_T_CKPT="save_folder/checkpoints/talos_baseline/TemporalAtrophy/checkpoint-300"
TALOS_F_CKPT="save_folder/checkpoints/talos_baseline/FrontalAtrophy/checkpoint-300"

# Scaling coefficient applied to each task vector at merge time.
SCALING_COEF=0.3

# Merged output path (shared across all eval jobs for this set of checkpoints).
MERGED_PATH="save_folder/checkpoints/talos_baseline/merged/linear_H300_T300_F300_coef0p30"

# ── Submission helper ─────────────────────────────────────────────────────────
# submit_merge <eval_dataset>
#   eval_dataset : Hemorrhage | TemporalAtrophy | FrontalAtrophy
submit_merge() {
    local eval_ds="$1"
    local exp="talos_baseline"

    local job_name="talos_merge_eval_${eval_ds}"
    local log_dir="logs/${exp}/merged/${eval_ds}"
    local result_dir="results/${exp}/merged/"
    local logs_save_dir="save_folder/logs/${exp}/merged/"
    mkdir -p "$log_dir"

    qsub \
        -N  "$job_name" \
        -o  "${log_dir}/${job_name}.\$JOB_ID.out" \
        -e  "${log_dir}/${job_name}.\$JOB_ID.err" \
        -P  vkolagrp \
        -pe omp 8 \
        -m  bea \
        -l  gpus=1 \
        -l  gpu_memory=48G \
        -l  h_rt=6:00:00 \
        << EOF
#!/bin/bash -l
cd /projectnb/vkolagrp/sbit/dynamic_route

module load cuda/12.8
module load gcc/12.2.0
module load python3/3.12.4
module load openmpi
module load uv
source dymerge/bin/activate

export NLTK_DATA=/projectnb/vkolagrp/\$USER/.cache/nltk_data
export HF_HOME=/projectnb/vkolagrp/\$USER/huggingface
export TRANSFORMERS_CACHE=\$HF_HOME/transformers
export HF_DATASETS_CACHE=\$HF_HOME/datasets
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/\$USER/.cache/vllm_cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/\$USER/triton/.triton
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/\$USER/.cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCHELASTIC_ERROR_FILE="\$PWD/torchelastic_error.json"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=\$MPI_DIR/lib:\$LD_LIBRARY_PATH
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route

NUM_GPUS=\$(echo "\$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES | NUM_GPUS=\$NUM_GPUS"

# ── Step 1: Merge task vectors (CPU, idempotent) ──────────────────────────────
echo "Merging task vectors → ${MERGED_PATH}"
python talos/merge_talos.py \\
    --config          talos/talos_config.yml \\
    --finetuned_paths ${TALOS_H_CKPT} ${TALOS_T_CKPT} ${TALOS_F_CKPT} \\
    --scaling_coef    ${SCALING_COEF} \\
    --out_path        ${MERGED_PATH}

# ── Step 2: Evaluate merged model (GPU) ──────────────────────────────────────
echo "Evaluating merged model on ${eval_ds}"
accelerate launch \\
  --num_processes \$NUM_GPUS \\
  --num_machines 1 \\
  --gpu_ids "\$CUDA_VISIBLE_DEVICES" \\
  --mixed_precision bf16 \\
  --deepspeed_config_file configs/ds_config_inference.json \\
  talos/evaluate_talos.py \\
    --model_path    ${MERGED_PATH} \\
    --config        talos/talos_config.yml \\
    --dataset_name  ${eval_ds} \\
    --dataset_path  dataset/naccqa/${eval_ds}/NACC_DATA_test.json \\
    --result_dir    ${result_dir} \\
    --logs_save_dir ${logs_save_dir} \\
    --video_folder  vllm_cache/${eval_ds}/
EOF

    echo "Submitted: $job_name"
}

# == Submit jobs ================================================================
for ds in Hemorrhage TemporalAtrophy FrontalAtrophy; do
    submit_merge "$ds"
done
