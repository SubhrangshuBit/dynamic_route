#!/bin/bash
# Usage: bash scripts/JOB.sh
# Each combination is submitted as an independent qsub job.
# scripts/JOB.sh — Submit evaluation jobs for all experiment × dataset × checkpoint combinations.

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

submit() {
    local exp="$1" ds="$2" ckpt="${3:-}" seed="${4:-42}"
    local job_name="EV_${exp}_${ds}${ckpt:+_${ckpt}}_seed${seed}"
    local log_dir="logs/${exp}/${ds}/seed${seed}/"
    local result_dir="results/${exp}/${ds}/seed${seed}/"
    local logs_save_dir="save_folder/logs/${exp}/${ds}/seed${seed}/"
    mkdir -p "$log_dir"

    local lora_args="--use_lora False"
    if [ -n "$ckpt" ]; then
        # Task specific
        # lora_args="--use_lora True --lora_path save_folder/checkpoints/${exp}/${ds}/${ckpt}"
        lora_args="--use_lora True --lora_path save_folder/checkpoints/${exp}/${ds}/seed${seed}/${ckpt}"
        # Multi-task
        # lora_args="--use_lora True --lora_path save_folder/checkpoints/${exp}/multitask/seed${seed}/${ckpt}"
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
    --seed          ${seed} \\
    ${lora_args}
EOF

    echo "Submitted: $job_name"
}

# ==== Zero-shot (no LoRA) ==== #
# for ds in Hemorrhage TemporalAtrophy FrontalAtrophy; do
    # submit "zero_shot" "$ds"
# done

# ==== Checkpoint JOBS ==== #
# submit <experiment> <dataset> [<checkpoint>]
#   experiment : "zero_shot" | "experiment_A" | "experiment_B"
#   dataset    : Hemorrhage | TemporalAtrophy | FrontalAtrophy
#   checkpoint : checkpoint-100 | checkpoint-200 | checkpoint-300  (omit for zero-shot)
experiment_name="ALL_LAYERS_SOFT_BAND_COL"
# submit "${experiment_name}" "FrontalAtrophy" "checkpoint-souped" 0
submit "${experiment_name}" "FrontalAtrophy" "checkpoint-souped" 1
submit "${experiment_name}" "TemporalAtrophy" "checkpoint-souped" 1
submit "${experiment_name}" "FrontalAtrophy" "checkpoint-souped" 7
submit "${experiment_name}" "TemporalAtrophy" "checkpoint-souped" 7
submit "${experiment_name}" "FrontalAtrophy" "checkpoint-souped" 42
submit "${experiment_name}" "TemporalAtrophy" "checkpoint-souped" 42
submit "${experiment_name}" "FrontalAtrophy" "checkpoint-souped" 123
submit "${experiment_name}" "TemporalAtrophy" "checkpoint-souped" 123


