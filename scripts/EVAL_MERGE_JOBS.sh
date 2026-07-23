#!/bin/bash
# Usage: bash scripts/EVAL_MERGE_JOBS.sh
# Submits merge-evaluation jobs for all (experiment x slot x algorithm x dataset)
# on the fixed held-out test set (NACC_DATA_test.json). A "slot" is a K-fold slot:
#   fold0 .. fold{K-1}  -> per-fold merged models  (variance across folds)
#   fold_ensemble       -> the bagged fold-ensemble adapters
#
# Prereq: run the per-fold soup AND the cross-fold ensemble soup first, so every
#   save_folder/checkpoints/<exp>/<task>/<slot>/checkpoint-souped exists:
#     python scripts/aggregate/average_checkpoints.py --experiments <EXP> --datasets Hemorrhage TemporalAtrophy FrontalAtrophy
#     python scripts/aggregate/average_checkpoints.py --experiments <EXP> --datasets Hemorrhage TemporalAtrophy FrontalAtrophy --across_folds

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

EVAL_SEED=42   # fixed eval RNG; the repeat axis here is the data fold, not the seed

submit_merge() {
    local exp="$1" algo="$2" eval_ds="$3" slot="$4"
    shift 4
    local lora_paths_str="$*"
    local job_name="EM_${exp}_${algo}_${eval_ds}_${slot}"
    local log_dir="logs/${exp}/merged_norm=False/${eval_ds}"
    local result_dir="results/${exp}/merged_norm=False/${slot}/"
    local logs_save_dir="save_folder/logs/${exp}/merged_norm=False/${slot}/"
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
  --deepspeed_config_file configs/deepspeed/ds_config_inference.json \\
  eval/evaluate_merged.py \\
    --combination_type  ${algo} \\
    --dataset_name      ${eval_ds} \\
    --dataset_path      dataset/naccqa/${eval_ds}/NACC_DATA_test.json \\
    --video_folder      vllm_cache/${eval_ds}/ \\
    --result_dir        ${result_dir} \\
    --logs_save_dir     ${logs_save_dir} \\
    --seed              ${EVAL_SEED} \\
    --lora_path         ${lora_paths_str}
EOF

    echo "Submitted: $job_name"
}

# Build the three per-task souped adapter paths for a given experiment + slot.
lora_paths_for() {
    local exp="$1" slot="$2" task
    for task in "${TASKS[@]}"; do
        printf '%s ' "save_folder/checkpoints/${exp}/${task}/${slot}/checkpoint-souped"
    done
}

# ==== Sweep configuration ==== #
TASKS=(Hemorrhage TemporalAtrophy FrontalAtrophy)     # adapters that get merged
DATASETS=(Hemorrhage TemporalAtrophy FrontalAtrophy)  # eval datasets (fixed test split)
ALGORITHMS=(cat)
# Per-fold merges give the variance; fold_ensemble is the ensemble.
SLOTS=(fold0 fold1 fold2 fold_ensemble)
# Add baselines (GRAM_K5 ALL_LORA Linear_LoRA) here once they have fold checkpoints.
EXPERIMENTS=(ALL_LAYERS_SOFT_BAND_COL)

for exp in "${EXPERIMENTS[@]}"; do
    for algo in "${ALGORITHMS[@]}"; do
        for ds in "${DATASETS[@]}"; do
            for slot in "${SLOTS[@]}"; do
                submit_merge "$exp" "$algo" "$ds" "$slot" $(lora_paths_for "$exp" "$slot")
            done
        done
    done
done
