#!/bin/bash -l
EVAL_SEED=42
set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

# ==== Sweep configuration ==== #
EXPERIMENTS=(B1_3CV)
ALGORITHMS=(linear)                 # linear | ties | dare_ties | cat | svd
DATASETS=(BMC BSH LHMC)                 # eval datasets (fixed test split)
SLOTS=(fold0)                       # fold0 fold1 fold2 fold_ensemble
TASKS=(BMC BSH LHMC)                # adapters that get merged (order fixes the merged path)
declare -A CKPTS=(                  # checkpoint per task, under <exp>/<task>/<slot>/
    [BMC]=checkpoint-souped
    [BSH]=checkpoint-souped
    [LHMC]=checkpoint-souped
)

# Merge CLI shared by the merge job and the eval jobs' path lookup.
merge_args_for() {
    local exp="$1" algo="$2" slot="$3" task paths=""
    for task in "${TASKS[@]}"; do
        paths+="save_folder/checkpoints/${exp}/${task}/${slot}/${CKPTS[$task]} "
    done
    echo "--experiment_name ${exp} --combination_type ${algo} --lora_path ${paths}"
}

submit_merge() {
    local exp="$1" algo="$2" slot="$3" merge_args="$4"
    local job_name="MRG_${exp}_${algo}_${slot}"
    local log_dir="logs/${exp}/merged/${algo}"
    mkdir -p "$log_dir"

    qsub \
        -N  "$job_name" \
        -o  "${log_dir}/${job_name}.\$JOB_ID.out" \
        -e  "${log_dir}/${job_name}.\$JOB_ID.err" \
        -P  vkolagrp \
        -pe omp 8 \
        -m  bea \
        -l  h_rt=1:00:00 \
        << EOF
#!/bin/bash -l
cd /projectnb/vkolagrp/sbit/dynamic_route

module load miniconda
conda activate train

export HF_HOME=/projectnb/vkolagrp/\$USER/huggingface
export TRANSFORMERS_CACHE=\$HF_HOME/transformers
export HF_DATASETS_CACHE=\$HF_HOME/datasets
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route

python3 eval/merge_adapters.py ${merge_args}
EOF

    echo "Submitted: $job_name"
}

submit_eval() {
    local exp="$1" algo="$2" slot="$3" ds="$4" hold="$5" merge_args="$6"
    local job_name="EM_${exp}_${algo}_${slot}_${ds}"
    local log_dir="logs/${exp}/merged/${algo}/${ds}"
    local result_dir="results/${exp}/merged_${algo}/${slot}/${ds}/"
    local logs_save_dir="save_folder/logs/${exp}/merged_${algo}/${slot}/${ds}/"
    mkdir -p "$log_dir"

    qsub \
        -N  "$job_name" \
        -o  "${log_dir}/${job_name}.\$JOB_ID.out" \
        -e  "${log_dir}/${job_name}.\$JOB_ID.err" \
        -hold_jid "$hold" \
        -P  vkolagrp \
        -pe omp 16 \
        -m  bea \
        -l  gpus=1 \
        -l  gpu_memory=48G \
        -l  h_rt=6:00:00 \
        << EOF
#!/bin/bash -l
cd /projectnb/vkolagrp/sbit/dynamic_route

module load miniconda
module load cuda/12.8
module load gcc/12.2.0

export NLTK_DATA=/projectnb/vkolagrp/\$USER/.cache/nltk_data
export HF_HOME=/projectnb/vkolagrp/\$USER/huggingface
export TRANSFORMERS_CACHE=\$HF_HOME/transformers
export HF_DATASETS_CACHE=\$HF_HOME/datasets
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/\$USER/.cache/vllm_cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/\$USER/triton/.triton
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/\$USER/.cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route


conda activate train
MERGED_PATH=\$(python3 eval/merge_adapters.py ${merge_args} --dry_run 2>/dev/null \\
    | grep "^Target merged path:" | awk '{print \$NF}')
conda deactivate
if [ -z "\$MERGED_PATH" ] || [ ! -f "\$MERGED_PATH/config.json" ]; then
    echo "ERROR: merged checkpoint not found: \$MERGED_PATH"
    exit 1
fi
echo "Merged model path: \$MERGED_PATH"

conda activate infer
export LD_LIBRARY_PATH=/projectnb/vkolagrp/sbit/.conda/envs/infer/lib:\${LD_LIBRARY_PATH:-}

NUM_GPUS=\$(echo "\$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES | NUM_GPUS=\$NUM_GPUS"

python3 eval/evaluate_vllm.py \\
    --model_name    "\$MERGED_PATH" \\
    --use_lora      False \\
    --dataset_name  ${ds} \\
    --dataset_path  dataset/clinicalqa/${ds}/${ds}_DATA_test.json \\
    --video_folder  vllm_cache/merged/${ds}/ \\
    --result_dir    ${result_dir} \\
    --logs_save_dir ${logs_save_dir} \\
    --save_dir      ${logs_save_dir} \\
    --seed          ${EVAL_SEED} \\
    --batch_size    128 \\
    --num_workers   8 \\
    --prefetch      4 \\
    --resume        True
EOF

    echo "Submitted: $job_name"
}

for exp in "${EXPERIMENTS[@]}"; do
    for algo in "${ALGORITHMS[@]}"; do
        for slot in "${SLOTS[@]}"; do
            merge_args="$(merge_args_for "$exp" "$algo" "$slot")"
            submit_merge "$exp" "$algo" "$slot" "$merge_args"
            for ds in "${DATASETS[@]}"; do
                submit_eval "$exp" "$algo" "$slot" "$ds" "MRG_${exp}_${algo}_${slot}" "$merge_args"
            done
        done
    done
done
