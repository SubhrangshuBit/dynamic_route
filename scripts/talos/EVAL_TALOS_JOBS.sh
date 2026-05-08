#!/bin/bash -l
# scripts/talos/EVAL_JOBS.sh — Submit evaluation jobs for individual TALOS checkpoints.
#
# Each job loads a single full fine-tuned checkpoint (full HF model, no LoRA)
# and evaluates it on one test dataset via talos/evaluate_talos.py.
#
# Usage:
#   bash scripts/talos/EVAL_JOBS.sh

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

# submit <dataset> <checkpoint>
#   dataset    : Hemorrhage | TemporalAtrophy | FrontalAtrophy
#   checkpoint : checkpoint-100 | checkpoint-200 | ...
submit() {
    local ds="$1" ckpt="$2"
    local exp="talos_baseline"

    local job_name="talos_eval_${ds}_${ckpt}"
    local log_dir="logs/${exp}/${ds}"
    local result_dir="results/${exp}/${ds}/"
    local logs_save_dir="save_folder/logs/${exp}/${ds}/"
    local model_path="save_folder/checkpoints/${exp}/${ds}/${ckpt}"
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
  --deepspeed_config_file configs/ds_config_inference.json \\
  talos/evaluate_talos.py \\
    --model_path    ${model_path} \\
    --config        talos/talos_config.yml \\
    --dataset_name  ${ds} \\
    --dataset_path  dataset/naccqa/${ds}/NACC_DATA_test.json \\
    --result_dir    ${result_dir} \\
    --logs_save_dir ${logs_save_dir} \\
    --video_folder  vllm_cache/${ds}/
EOF

    echo "Submitted: $job_name"
}

# == Submit jobs ================================================================
submit "Hemorrhage"     "checkpoint-40"
submit "Hemorrhage"     "checkpoint-120"
submit "Hemorrhage"     "checkpoint-140"
# submit "TemporalAtrophy" "checkpoint-300"
# submit "FrontalAtrophy"  "checkpoint-300"
