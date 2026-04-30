#!/bin/bash
# scripts/EVAL_MERGE_JOBS.sh — Submit merge-evaluation jobs for all
# experiment × merge-algorithm × dataset combinations.
#
# Usage: bash scripts/EVAL_MERGE_JOBS.sh
#
# Each job merges the per-experiment LoRA adapters inline (via evaluate_merged.py)
# using the specified combination algorithm, then evaluates on one test dataset.
# Adapters and checkpoints are defined per-experiment in the arrays below.
#
# Merge algorithms: linear | dare_ties | ties

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

# ── Per-experiment adapter paths ──────────────────────────────────────────────
# Edit checkpoint numbers to match your saved checkpoints.
# EXP_A_LORA_PATHS=(
#     "save_folder/checkpoints/experiment_A/Hemorrhage/checkpoint-300"
#     "save_folder/checkpoints/experiment_A/TemporalAtrophy/checkpoint-400"
#     "save_folder/checkpoints/experiment_A/FrontalAtrophy/checkpoint-300"
# )

EXP_B_LORA_PATHS=(
    "save_folder/checkpoints/experiment_B/Hemorrhage/checkpoint-300"
    "save_folder/checkpoints/experiment_B/TemporalAtrophy/checkpoint-200"
    "save_folder/checkpoints/experiment_B/FrontalAtrophy/checkpoint-200"
)

EXP_D_LORA_PATHS=(
    "save_folder/checkpoints/experiment_D/Hemorrhage/checkpoint-300"
    "save_folder/checkpoints/experiment_D/TemporalAtrophy/checkpoint-800"
    "save_folder/checkpoints/experiment_D/FrontalAtrophy/checkpoint-300"
)

EXP_D1_LORA_PATHS=(
    "save_folder/checkpoints/experiment_D1/Hemorrhage/checkpoint-600"
    "save_folder/checkpoints/experiment_D1/TemporalAtrophy/checkpoint-500"
    "save_folder/checkpoints/experiment_D1/FrontalAtrophy/checkpoint-300"
)

# ── Submission helper ─────────────────────────────────────────────────────────
# submit_merge <experiment> <combination_type> <eval_dataset> <lora_path...>
#   experiment       : experiment_A | experiment_B
#   combination_type : linear | dare_ties | ties
#   eval_dataset     : Hemorrhage | TemporalAtrophy | FrontalAtrophy
#   lora_path...     : one or more adapter paths to merge (remaining args)
submit_merge() {
    local exp="$1" algo="$2" eval_ds="$3"
    shift 3
    local lora_paths_str="$*"   # space-separated; baked into the job script

    local job_name="eval_merge_${exp}_${algo}_${eval_ds}"
    local log_dir="logs/${exp}/merged/${eval_ds}/"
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
        -l  h_rt=2:00:00 \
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
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH=\$MPI_DIR/lib:\$LD_LIBRARY_PATH
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route

NUM_GPUS=\$(echo "\$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
FIRST_GPU=\$(echo "\$CUDA_VISIBLE_DEVICES" | cut -d',' -f1)
GPU_UUID=\$(nvidia-smi -i "\$FIRST_GPU" --query-gpu=uuid --format=csv,noheader | head -n 1)
echo "CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES | NUM_GPUS=\$NUM_GPUS | uuid=\$GPU_UUID"

accelerate launch \\
  --num_processes \$NUM_GPUS \\
  --num_machines 1 \\
  --gpu_ids "\$CUDA_VISIBLE_DEVICES" \\
  --mixed_precision bf16 \\
  --deepspeed_config_file configs/ds_config_inference.json \\
  eval/evaluate_merged.py \\
    --combination_type  ${algo} \\
    --dataset_name      ${eval_ds} \\
    --dataset_path      dataset/naccqa/${eval_ds}/NACC_DATA_test.json \\
    --result_dir        ${result_dir} \\
    --logs_save_dir     ${logs_save_dir} \\
    --lora_path         ${lora_paths_str}
EOF

    echo "Submitted: $job_name"
}

# ── Submit jobs ───────────────────────────────────────────────────────────────
DATASETS=(Hemorrhage TemporalAtrophy FrontalAtrophy)
ALGORITHMS=(linear)

for algo in "${ALGORITHMS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        # submit_merge "experiment_A" "$algo" "$ds" "${EXP_A_LORA_PATHS[@]}"
        submit_merge "experiment_B" "$algo" "$ds" "${EXP_D1_LORA_PATHS[@]}"
        # submit_merge "experiment_C" "$algo" "$ds" "${EXP_C_LORA_PATHS[@]}"
        # submit_merge "experiment_D" "$algo" "$ds" "${EXP_D_LORA_PATHS[@]}"
    done
done
