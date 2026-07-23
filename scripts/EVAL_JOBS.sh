#!/bin/bash
# Usage: bash scripts/EVAL_JOBS.sh
# Single-task (per-adapter) evaluation on the fixed test set (NACC_DATA_test.json),
# across (experiment × dataset × slot). Each combination is an independent qsub job.
# A "slot" is a K-fold slot:
#   fold0 .. fold{K-1}  -> per-fold single-task models (variance across folds, goal d)
#   fold_ensemble       -> the bagged per-task adapter (headline, goals a-c)
#
# Prereq: run the per-fold soup AND the cross-fold ensemble soup first, so every
#   save_folder/checkpoints/<exp>/<ds>/<slot>/checkpoint-souped exists
#   (scripts/aggregate/average_checkpoints.py, with and without --across_folds).

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

EVAL_SEED=42   # fixed eval RNG; the repeat axis here is the data fold, not the seed

submit() {
    local exp="$1" ds="$2" slot="$3" ckpt="${4:-}"
    local job_name="EV_${exp}_${ds}_${slot}${ckpt:+_${ckpt}}"
    local log_dir="logs/${exp}/${ds}/${slot}/"
    local result_dir="results/${exp}/${ds}/${slot}/"
    local logs_save_dir="save_folder/logs/${exp}/${ds}/${slot}/"
    mkdir -p "$log_dir"

    local lora_args="--use_lora False"
    if [ -n "$ckpt" ]; then
        lora_args="--use_lora True --lora_path save_folder/checkpoints/${exp}/${ds}/${slot}/${ckpt}"
    fi

    qsub \
        -N  "$job_name" \
        -o  "${log_dir}/${job_name}.\$JOB_ID.out" \
        -e  "${log_dir}/${job_name}.\$JOB_ID.err" \
        -P  vkolagrp \
        -pe omp 8 \
        -m  bea \
        -l  gpus=1 \
        -l  gpu_memory=48G \
        -l  h_rt=3:00:00 \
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

accelerate launch \\
  --num_processes \$NUM_GPUS \\
  --num_machines 1 \\
  --gpu_ids "\$CUDA_VISIBLE_DEVICES" \\
  --mixed_precision bf16 \\
  --deepspeed_config_file configs/deepspeed/ds_config_inference.json \\
  eval/evaluate.py \\
    --dataset_name  ${ds} \\
    --dataset_path  dataset/naccqa/${ds}/NACC_DATA_test.json \\
    --video_folder  vllm_cache/${ds}/ \\
    --result_dir    ${result_dir} \\
    --logs_save_dir ${logs_save_dir} \\
    --seed          ${EVAL_SEED} \\
    ${lora_args}
EOF

    echo "Submitted: $job_name"
}

# ==== Sweep configuration ==== #
# submit <experiment> <dataset> <slot> [<checkpoint>]   (omit checkpoint for zero-shot)
DATASETS=(Hemorrhage TemporalAtrophy FrontalAtrophy)
# Per-fold single-task evals give the variance (goal d); fold_ensemble is the headline.
SLOTS=(fold0 fold1 fold2 fold_ensemble)
EXPERIMENTS=(ALL_LAYERS_SOFT_BAND_COL)
CKPT="checkpoint-souped"

# ==== Zero-shot (no LoRA) ==== #
# for ds in "${DATASETS[@]}"; do
#     submit "zero_shot" "$ds" "zero_shot"
# done

# ==== Per-fold + ensemble single-task evals ==== #
for exp in "${EXPERIMENTS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        for slot in "${SLOTS[@]}"; do
            submit "$exp" "$ds" "$slot" "$CKPT"
        done
    done
done
