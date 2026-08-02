#!/bin/bash
# Usage: bash scripts/XTASK_EVAL_JOBS.sh
#
# Cross-task evaluation matrix: every per-task souped adapter evaluated on EVERY
# task's held-out test set, plus a zero-shot (no-LoRA) reference row.
#
# Purpose: measure *functional* separation between task vectors. Weight
# disentanglement (Ortiz-Jimenez et al., NeurIPS'23) says adapter i should alter
# the model's function only in task i's region -- so adapter i on task j (j != i)
# should reproduce the base model. Weight-space orthogonality does NOT imply this;
# this matrix measures it directly instead of inferring it from cos(dW_i, dW_j).
#
# The zero-shot row is mandatory, not optional: off-diagonal cells are only
# interpretable as a *deviation from base*, so without it the matrix says nothing.
# Prereq: per-fold soups exist, i.e. every
#   save_folder/checkpoints/<exp>/<task>/<slot>/checkpoint-souped
# (scripts/aggregate/average_checkpoints.py).


set -euo pipefail

EVAL_SEED=42   # fixed eval RNG

# submit_cell <exp> <slot> <src_task|base> <eval_ds>
#
# src_task == "base" submits the zero-shot reference (no adapter).
# result_dir and video_folder both encode (slot, src, eval):
#   - result_dir: evaluate.py derives save_dir from the adapter *directory name*,
#     which is "checkpoint-souped" for all tasks -- every cell would otherwise
#     collide in one directory.
#   - video_folder: evaluate.py keys the temp frame dir on the adapter name too,
#     and cleanup_video_dirs() rmtree's it on completion. Concurrent cells sharing
#     an eval dataset would delete frames out from under each other mid-run.
submit_cell() {
    local exp="$1" slot="$2" src="$3" eval_ds="$4"

    local cell lora_args
    if [ "$src" = "base" ]; then
        cell="base/eval_${eval_ds}"
        lora_args="--use_lora False"
    else
        cell="${slot}/src_${src}/eval_${eval_ds}"
        lora_args="--use_lora True --lora_path save_folder/checkpoints/${exp}/${src}/${slot}/checkpoint-souped"
    fi

    local job_name="XT_${exp}_${slot}_${src}_on_${eval_ds}"
    local log_dir="logs/${exp}/xtask/${eval_ds}"
    local result_dir="results/${exp}/xtask/${cell}/"
    local logs_save_dir="save_folder/logs/${exp}/xtask/${cell}/"
    local video_folder="vllm_cache/xtask/${exp}_${slot}_${src}_on_${eval_ds}/"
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
        -l  h_rt=1:00:00 \
        << EOF
#!/bin/bash -l
cd /projectnb/vkolagrp/sbit/dynamic_route
mkdir -p logs/${exp}

module load miniconda
module load cuda/12.8
module load gcc/12.2.0
module load openmpi
conda activate train

export NLTK_DATA=/projectnb/vkolagrp/\$USER/.cache/nltk_data            # NLTK data
export HF_HOME=/projectnb/vkolagrp/\$USER/huggingface                   # Hugging Face home
export TRANSFORMERS_CACHE=\$HF_HOME/transformers                        # Transformers cache
export HF_DATASETS_CACHE=\$HF_HOME/datasets                             # Hugging Face datasets cache
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/\$USER/.cache/vllm_cache     # vLLM cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/\$USER/triton/.triton       # Triton cache
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/\$USER/.cache        # Torch compile cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL                                   # Torch distributed debug
export TORCHELASTIC_ERROR_FILE="\$PWD/torchelastic_error.json"          # Torch elastic error file
export TOKENIZERS_PARALLELISM=false                                     # Disable tokenizer parallelism
export PYTORCH_ALLOC_CONF=expandable_segments:True                      # Reduce memory fragmentation
export LD_LIBRARY_PATH=\$MPI_DIR/lib:\$LD_LIBRARY_PATH                  # MPI shared libraries for DeepSpeed
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/

NUM_GPUS=\$(echo "\$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES | NUM_GPUS=\$NUM_GPUS"

accelerate launch \\
  --num_processes \$NUM_GPUS \\
  --num_machines 1 \\
  --gpu_ids "\$CUDA_VISIBLE_DEVICES" \\
  --mixed_precision bf16 \\
  --deepspeed_config_file configs/deepspeed/ds_config_inference.json \\
  eval/evaluate.py \\
    --dataset_name  ${eval_ds} \\
    --dataset_path  dataset/naccqa/${eval_ds}/NACC_DATA_test.json \\
    --video_folder  ${video_folder} \\
    --result_dir    ${result_dir} \\
    --logs_save_dir ${logs_save_dir} \\
    --seed          ${EVAL_SEED} \\
    ${lora_args}
EOF

    echo "Submitted: $job_name"
}

# ==== Sweep configuration ==== #
SRC_TASKS=(Hemorrhage TemporalAtrophy Infarcts)   # adapter source tasks (matrix rows)
EVAL_DATASETS=(Hemorrhage TemporalAtrophy Infarcts)  # eval test sets (matrix columns)
SLOTS=(fold1)          # fold0 fold1 fold2 -- start with one fold, expand for variance
EXPERIMENTS=(B1_3CV)

# Zero-shot reference row. Fold-independent, so submitted once per eval dataset.
# Set to false only if results/<exp>/xtask/base/ is already populated.
RUN_ZERO_SHOT=false

# Diagonal cells (src == eval) are the on-task reference the off-diagonals are
# measured against, and must come from this same harness -- do not skip them.
for exp in "${EXPERIMENTS[@]}"; do
    if [ "$RUN_ZERO_SHOT" = true ]; then
        for eval_ds in "${EVAL_DATASETS[@]}"; do
            submit_cell "$exp" "base" "base" "$eval_ds"
        done
    fi

    for slot in "${SLOTS[@]}"; do
        for src in "${SRC_TASKS[@]}"; do
            for eval_ds in "${EVAL_DATASETS[@]}"; do
                submit_cell "$exp" "$slot" "$src" "$eval_ds"
            done
        done
    done
done
