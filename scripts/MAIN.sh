#!/bin/bash -l
# scripts/MAIN.sh — Submit evaluation jobs for all experiment × dataset × checkpoint combinations.
# Usage: bash scripts/MAIN.sh
# Each combination is submitted as an independent qsub job.

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

# ── Submission helper ─────────────────────────────────────────────────────────
# submit <experiment> <dataset> [<checkpoint>]
#   experiment : "zero_shot" | "experiment_A" | "experiment_B"
#   dataset    : Hemorrhage | TemporalAtrophy | FrontalAtrophy

submit() {
    local exp="$1" ds="$2" ckpt="${3:-}"

    local job_name="train_${exp}_${ds}"
    local log_dir="logs/${exp}/${ds}"
    local result_dir="results/${exp}/${ds}/"
    local logs_save_dir="save_folder/logs/${exp}/${ds}/"
    mkdir -p "$log_dir"

    local lora_args="--use_lora True"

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

export NLTK_DATA=/projectnb/vkolagrp/$\USER/.cache/nltk_data # NLTK data
export HF_HOME=/projectnb/vkolagrp/\$USER/huggingface # Hugging Face home
export TRANSFORMERS_CACHE=\$HF_HOME/transformers # Transformers cache
export HF_DATASETS_CACHE=\$HF_HOME/datasets # Hugging Face datasets cache
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/\$USER/.cache/vllm_cache # vLLM cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/\$USER/triton/.triton # Triton cache
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/\$USER/.cache # Torch compile cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL # Torch distributed debug
export TORCHELASTIC_ERROR_FILE="\$PWD/torchelastic_error.json" # Torch elastic error file
export TOKENIZERS_PARALLELISM=false # Disable tokenizer parallelism
export PYTORCH_ALLOC_CONF=expandable_segments:True # Reduce memory fragmentation
export LD_LIBRARY_PATH=\$MPI_DIR/lib:\$LD_LIBRARY_PATH # MPI shared libraries for DeepSpeed
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/dymerge

NUM_GPUS=\$(echo "\$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES | NUM_GPUS=\$NUM_GPUS"

accelerate launch \\
  --num_processes \$NUM_GPUS \\
  --num_machines 1 \\
  --gpu_ids "\$CUDA_VISIBLE_DEVICES" \\
  --mixed_precision bf16 \
  --deepspeed_config_file configs/ds_config.json \\
  main.py
EOF

    echo "Submitted: $job_name"
}

# == CUSTOM submit JOBS ========================================================
submit "experiment_D1" "TemporalAtrophy"