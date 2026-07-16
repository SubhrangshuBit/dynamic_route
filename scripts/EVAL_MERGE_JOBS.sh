#!/bin/bash
# Usage: bash scripts/EVAL_MERGE_JOBS.sh
# Submits merge-evaluation jobs for all (experiment × seed × algorithm × dataset).

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

submit_merge() {
    local exp="$1" algo="$2" eval_ds="$3" seed="$4"
    shift 4
    local lora_paths_str="$*"
    local job_name="EM_${exp}_${algo}_${eval_ds}_seed${seed}"
    local log_dir="logs/${exp}/merged_norm=False/${eval_ds}"
    local result_dir="results/${exp}/merged_norm=False/seed${seed}/"
    local logs_save_dir="save_folder/logs/${exp}/merged_norm=False/seed${seed}/"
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
    --seed              ${seed} \\
    --lora_path         ${lora_paths_str}
EOF

    echo "Submitted: $job_name"
}

# ==== Adapter paths per experiment × seed ==== #
# Ours-I
EXP_E="ALL_LAYERS_SOFT_BAND_COL"
EXP_E_seed0=(
    "save_folder/checkpoints/${EXP_E}/Hemorrhage/seed0/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E}/TemporalAtrophy/seed0/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E}/FrontalAtrophy/seed0/checkpoint-souped"
)
EXP_E_seed1=(
    "save_folder/checkpoints/${EXP_E}/Hemorrhage/seed1/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E}/TemporalAtrophy/seed1/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E}/FrontalAtrophy/seed1/checkpoint-souped"
)
EXP_E_seed7=(
    "save_folder/checkpoints/${EXP_E}/Hemorrhage/seed7/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E}/TemporalAtrophy/seed7/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E}/FrontalAtrophy/seed7/checkpoint-souped"
)
# EXP_E_seed42=(
#     "save_folder/checkpoints/${EXP_E}/Hemorrhage/seed42/checkpoint-180"
#     "save_folder/checkpoints/${EXP_E}/TemporalAtrophy/seed42/checkpoint-340"
#     "save_folder/checkpoints/${EXP_E}/FrontalAtrophy/seed42/checkpoint-300"
# )
# EXP_E_seed123=(
#     "save_folder/checkpoints/${EXP_E}/Hemorrhage/seed123/checkpoint-200"
#     "save_folder/checkpoints/${EXP_E}/TemporalAtrophy/seed123/checkpoint-220"
#     "save_folder/checkpoints/${EXP_E}/FrontalAtrophy/seed123/checkpoint-360"
# )

# Ours-II
EXP_E1="GRAM_K5"
EXP_E1_seed0=(
    "save_folder/checkpoints/${EXP_E1}/Hemorrhage/seed0/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E1}/TemporalAtrophy/seed0/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E1}/FrontalAtrophy/seed0/checkpoint-souped"
)
EXP_E1_seed1=(
    "save_folder/checkpoints/${EXP_E1}/Hemorrhage/seed1/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E1}/TemporalAtrophy/seed1/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E1}/FrontalAtrophy/seed1/checkpoint-souped"
)
EXP_E1_seed7=(
    "save_folder/checkpoints/${EXP_E1}/Hemorrhage/seed7/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E1}/TemporalAtrophy/seed7/checkpoint-souped"
    "save_folder/checkpoints/${EXP_E1}/FrontalAtrophy/seed7/checkpoint-souped"
)
# EXP_E_seed42=(
#     "save_folder/checkpoints/${EXP_E}/Hemorrhage/seed42/checkpoint-180"
#     "save_folder/checkpoints/${EXP_E}/TemporalAtrophy/seed42/checkpoint-340"
#     "save_folder/checkpoints/${EXP_E}/FrontalAtrophy/seed42/checkpoint-300"
# )
# EXP_E_seed123=(
#     "save_folder/checkpoints/${EXP_E}/Hemorrhage/seed123/checkpoint-200"
#     "save_folder/checkpoints/${EXP_E}/TemporalAtrophy/seed123/checkpoint-220"
#     "save_folder/checkpoints/${EXP_E}/FrontalAtrophy/seed123/checkpoint-360"
# )


# Baseline-I
ALL="ALL_LORA"
ALL_seed0=(
    "save_folder/checkpoints/${ALL}/Hemorrhage/seed0/checkpoint-souped"
    "save_folder/checkpoints/${ALL}/TemporalAtrophy/seed0/checkpoint-souped"
    "save_folder/checkpoints/${ALL}/FrontalAtrophy/seed0/checkpoint-souped"
)
ALL_seed1=(
    "save_folder/checkpoints/${ALL}/Hemorrhage/seed1/checkpoint-souped"
    "save_folder/checkpoints/${ALL}/TemporalAtrophy/seed1/checkpoint-souped"
    "save_folder/checkpoints/${ALL}/FrontalAtrophy/seed1/checkpoint-souped"
)
ALL_seed7=(
    "save_folder/checkpoints/${ALL}/Hemorrhage/seed7/checkpoint-souped"
    "save_folder/checkpoints/${ALL}/TemporalAtrophy/seed7/checkpoint-souped"
    "save_folder/checkpoints/${ALL}/FrontalAtrophy/seed7/checkpoint-souped"
)
# ALL_seed42=(
#     "save_folder/checkpoints/${ALL}/Hemorrhage/seed42/checkpoint-280"
#     "save_folder/checkpoints/${ALL}/TemporalAtrophy/seed42/checkpoint-180"
#     "save_folder/checkpoints/${ALL}/FrontalAtrophy/seed42/checkpoint-300"
# )
# ALL_seed123=(
#     "save_folder/checkpoints/${ALL}/Hemorrhage/seed123/checkpoint-220"
#     "save_folder/checkpoints/${ALL}/TemporalAtrophy/seed123/checkpoint-560"
#     "save_folder/checkpoints/${ALL}/FrontalAtrophy/seed123/checkpoint-360"
# )

# Baseline-II
LLORA="Linear_LoRA"
LLORA_seed0=(
    "save_folder/checkpoints/${LLORA}/Hemorrhage/seed0/checkpoint-souped"
    "save_folder/checkpoints/${LLORA}/TemporalAtrophy/seed0/checkpoint-souped"
    "save_folder/checkpoints/${LLORA}/FrontalAtrophy/seed0/checkpoint-souped"
)
LLORA_seed1=(
    "save_folder/checkpoints/${LLORA}/Hemorrhage/seed1/checkpoint-souped"
    "save_folder/checkpoints/${LLORA}/TemporalAtrophy/seed1/checkpoint-souped"
    "save_folder/checkpoints/${LLORA}/FrontalAtrophy/seed1/checkpoint-souped"
)
LLORA_seed7=(
    "save_folder/checkpoints/${LLORA}/Hemorrhage/seed7/checkpoint-souped"
    "save_folder/checkpoints/${LLORA}/TemporalAtrophy/seed7/checkpoint-souped"
    "save_folder/checkpoints/${LLORA}/FrontalAtrophy/seed7/checkpoint-souped"
)
# LLORA_seed42=(
#     "save_folder/checkpoints/${LLORA}/Hemorrhage/seed42/checkpoint-240"
#     "save_folder/checkpoints/${LLORA}/TemporalAtrophy/seed42/checkpoint-340"
#     "save_folder/checkpoints/${LLORA}/FrontalAtrophy/seed42/checkpoint-100"
# )
# LLORA_seed123=(
#     "save_folder/checkpoints/${LLORA}/Hemorrhage/seed123/checkpoint-340"
#     "save_folder/checkpoints/${LLORA}/TemporalAtrophy/seed123/checkpoint-440"
#     "save_folder/checkpoints/${LLORA}/FrontalAtrophy/seed123/checkpoint-180"
# )

# ==== Submission helper ==== #
# submit_merge <exp> <algo> <eval_ds> <seed> <lora_path1> <lora_path2> <lora_path3>
DATASETS=(Hemorrhage TemporalAtrophy FrontalAtrophy) # WhiteMatterHyperintensity
ALGORITHMS=(cat)

# Ours-I
for algo in "${ALGORITHMS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        submit_merge "${EXP_E}" "$algo" "$ds" 0   "${EXP_E_seed0[@]}"
        submit_merge "${EXP_E}" "$algo" "$ds" 1   "${EXP_E_seed1[@]}"
        submit_merge "${EXP_E}" "$algo" "$ds" 7   "${EXP_E_seed7[@]}"
        # submit_merge "${EXP_E}" "$algo" "$ds" 42  "${EXP_E_seed42[@]}"
        # submit_merge "${EXP_E}" "$algo" "$ds" 123 "${EXP_E_seed123[@]}"
    done
done

# Ours-II
for algo in "${ALGORITHMS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        submit_merge "${EXP_E1}" "$algo" "$ds" 0   "${EXP_E1_seed0[@]}"
        submit_merge "${EXP_E1}" "$algo" "$ds" 1   "${EXP_E1_seed1[@]}"
        submit_merge "${EXP_E1}" "$algo" "$ds" 7   "${EXP_E1_seed7[@]}"
        # submit_merge "${EXP_E1}" "$algo" "$ds" 42  "${EXP_E1_seed42[@]}"
        # submit_merge "${EXP_E1}" "$algo" "$ds" 123 "${EXP_E1_seed123[@]}"
    done
done

# Baseline-I: All layers LoRA
for algo in "${ALGORITHMS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        submit_merge "${ALL}" "$algo" "$ds" 0   "${ALL_seed0[@]}"
        submit_merge "${ALL}" "$algo" "$ds" 1   "${ALL_seed1[@]}"
        submit_merge "${ALL}" "$algo" "$ds" 7   "${ALL_seed7[@]}"
        # submit_merge "${ALL}" "$algo" "$ds" 42  "${ALL_seed42[@]}"
        # submit_merge "${ALL}" "$algo" "$ds" 123 "${ALL_seed123[@]}"
    done
done

# Baseline-II: All layers linearized LoRA
for algo in "${ALGORITHMS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        submit_merge "${LLORA}" "$algo" "$ds" 0   "${LLORA_seed0[@]}"
        submit_merge "${LLORA}" "$algo" "$ds" 1   "${LLORA_seed1[@]}"
        submit_merge "${LLORA}" "$algo" "$ds" 7   "${LLORA_seed7[@]}"
        # submit_merge "${LLORA}" "$algo" "$ds" 42  "${LLORA_seed42[@]}"
        # submit_merge "${LLORA}" "$algo" "$ds" 123 "${LLORA_seed123[@]}"
    done
done
