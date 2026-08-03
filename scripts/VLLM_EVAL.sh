#!/bin/bash -l
EVAL_SEED=42
set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route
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
        -pe omp 16 \
        -m  bea \
        -l  gpus=1 \
        -l  gpu_memory=48G \
        -l  h_rt=6:00:00 \
        << EOF
#!/bin/bash -l
module load miniconda
conda activate infer
module load cuda/12.8
module load gcc/12.2.0

export NLTK_DATA=/projectnb/vkolagrp/\$USER/.cache/nltk_data            # NLTK data
export HF_HOME=/projectnb/vkolagrp/\$USER/huggingface                   # Hugging Face home
export TRANSFORMERS_CACHE=\$HF_HOME/transformers                        # Transformers cache
export HF_DATASETS_CACHE=\$HF_HOME/datasets                             # Hugging Face datasets cache
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/\$USER/.cache/vllm_cache     # vLLM cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/\$USER/triton/.triton       # Triton cache
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/\$USER/.cache        # Torch compile cache
export TOKENIZERS_PARALLELISM=false                                     # Disable tokenizer parallelism
export PYTORCH_ALLOC_CONF=expandable_segments:True                      # Reduce memory fragmentation
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/
export LD_LIBRARY_PATH=/projectnb/vkolagrp/sbit/.conda/envs/infer/lib:\${LD_LIBRARY_PATH:-}

NUM_GPUS=\$(echo "\$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES | NUM_GPUS=\$NUM_GPUS"

CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES python eval/evaluate_vllm.py \\
    --dataset_name  ${ds} \\
    --dataset_path  dataset/clinicalqa/${ds}/${ds}_DATA_test.json \\
    --video_folder  vllm_cache/${ds}/ \\
    --result_dir    ${result_dir} \\
    --logs_save_dir ${logs_save_dir} \\
    --seed          ${EVAL_SEED} \\
    --batch_size    128 \\
    --num_workers   8 \\
    --prefetch      4 \\
    --resume        True \\
    ${lora_args}
EOF

    echo "Submitted: $job_name"
    echo "--------------------"
}

# ==== JOBs ==== #
SLOTS=(fold0)       # options: fold1 fold2 fold_ensemble
EXPERIMENTS=(B1_3CV)
DATASETS=(BMC LHMC)
CKPT="checkpoint-souped"

# for ds in "${DATASETS[@]}"; do
#     submit "zero_shot" "$ds" "$slot" "zero_shot"
# done
for exp in "${EXPERIMENTS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        for slot in "${SLOTS[@]}"; do
            submit "$exp" "$ds" "$slot" "$CKPT"
        done
    done
done
