#!/bin/bash
# Usage: bash scripts/SWEEP_TIES_JOBS.sh <experiment_name>
#
# Submits TIES merge-evaluation jobs for every combination of:
#   lora_merge_weights : [0.1, 0.2, ..., 0.9, 1.0]  (uniform across adapters)
#   lora_merge_density : [0.1, 0.3, 0.5, 0.7, 0.9]
#   dataset            : Hemorrhage | TemporalAtrophy | FrontalAtrophy
#
# Results land in:  results/<experiment>/sweep/ties/w<W>_d<D>/
# After all jobs finish, run:
#   python scripts/aggregate_sweep_results.py <experiment_name>
# to collect every qa_metrics.json into a single sweep_results.csv.

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

# ── Argument ──────────────────────────────────────────────────────────────────
EXPERIMENT="${1:?Usage: $0 <experiment_name>}"

# ── Per-experiment adapter paths ──────────────────────────────────────────────
# Add a new block here when you add a new experiment.
declare -A EXPERIMENT_PATHS
EXPERIMENT_PATHS["experiment_B"]="save_folder/checkpoints/experiment_B/Hemorrhage/checkpoint-300 save_folder/checkpoints/experiment_B/TemporalAtrophy/checkpoint-200 save_folder/checkpoints/experiment_B/FrontalAtrophy/checkpoint-200"

EXPERIMENT_PATHS["ALL_LORA"]="save_folder/checkpoints/ALL_LORA/Hemorrhage/checkpoint-300 save_folder/checkpoints/ALL_LORA/TemporalAtrophy/checkpoint-260 save_folder/checkpoints/ALL_LORA/FrontalAtrophy/checkpoint-300"

EXPERIMENT_PATHS["ALL_LORA_PGD"]="save_folder/checkpoints/ALL_LORA_PGD/Hemorrhage/checkpoint-500 save_folder/checkpoints/ALL_LORA_PGD/TemporalAtrophy/checkpoint-540 save_folder/checkpoints/ALL_LORA_PGD/FrontalAtrophy/checkpoint-160"

EXPERIMENT_PATHS["top5_layers_pg"]="save_folder/checkpoints/top5_layers_pg/Hemorrhage/checkpoint-340 save_folder/checkpoints/top5_layers_pg/TemporalAtrophy/checkpoint-520 save_folder/checkpoints/top5_layers_pg/FrontalAtrophy/checkpoint-460"

EXPERIMENT_PATHS["experiment_E_PGDSteps"]="save_folder/checkpoints/experiment_E_PGDSteps/Hemorrhage/checkpoint-140 save_folder/checkpoints/experiment_E_PGDSteps/TemporalAtrophy/checkpoint-400 save_folder/checkpoints/experiment_E_PGDSteps/FrontalAtrophy/checkpoint-300"

EXPERIMENT_PATHS["ALL_LORA_PGD_N"]="save_folder/checkpoints/ALL_LORA_PGD_N/Hemorrhage/checkpoint-520 save_folder/checkpoints/ALL_LORA_PGD_N/TemporalAtrophy/checkpoint-720 save_folder/checkpoints/ALL_LORA_PGD_N/FrontalAtrophy/checkpoint-300"

EXPERIMENT_PATHS["PGD_N"]="save_folder/checkpoints/PGD_N/Hemorrhage/checkpoint-520 save_folder/checkpoints/PGD_N/TemporalAtrophy/checkpoint-500 save_folder/checkpoints/PGD_N/FrontalAtrophy/checkpoint-320"

if [[ -z "${EXPERIMENT_PATHS[$EXPERIMENT]+_}" ]]; then
    echo "ERROR: Unknown experiment '${EXPERIMENT}'. Add its adapter paths to EXPERIMENT_PATHS in this script." >&2
    exit 1
fi

read -ra LORA_PATHS <<< "${EXPERIMENT_PATHS[$EXPERIMENT]}"
NUM_ADAPTERS="${#LORA_PATHS[@]}"

# ── Sweep grid ────────────────────────────────────────────────────────────────
WEIGHTS=(0.1 0.3 0.5 0.7 0.9 1.0)
DENSITIES=(0.3 0.5 0.7 0.9)
DATASETS=(Hemorrhage TemporalAtrophy FrontalAtrophy)

# ── Submission helper ─────────────────────────────────────────────────────────
# submit_sweep <experiment> <weight> <density> <eval_dataset>
submit_sweep() {
    local exp="$1" weight="$2" density="$3" eval_ds="$4"

    # Format weight/density as tag-safe strings (replace '.' with 'p')
    local w_tag="${weight/./p}"
    local d_tag="${density/./p}"

    local job_name="ties_sweep_${exp}_w${w_tag}_d${d_tag}_${eval_ds}"
    local log_dir="logs/${exp}/sweep/ties/w${w_tag}_d${d_tag}/${eval_ds}"
    local result_dir="results/${exp}/sweep/ties/w${w_tag}_d${d_tag}/"
    local logs_save_dir="save_folder/logs/${exp}/sweep/ties/w${w_tag}_d${d_tag}/${eval_ds}/"
    local video_folder="save_folder/videos/${exp}/sweep/ties/w${w_tag}_d${d_tag}/${eval_ds}/"
    mkdir -p "$log_dir"

    # Build repeated-weight string: e.g. "0.3 0.3 0.3" for 3 adapters
    local weights_str
    weights_str="$(printf '%s ' $(yes "$weight" | head -n "$NUM_ADAPTERS"))"

    # Build lora_path string for the heredoc
    local lora_paths_str="${LORA_PATHS[*]}"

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
    --combination_type  ties \\
    --lora_merge_density   ${density} \\
    --lora_merge_weights   ${weights_str} \\
    --dataset_name      ${eval_ds} \\
    --dataset_path      dataset/naccqa/${eval_ds}/NACC_DATA_test.json \\
    --result_dir        ${result_dir} \\
    --logs_save_dir     ${logs_save_dir} \\
    --video_folder      ${video_folder} \\
    --lora_path         ${lora_paths_str}
EOF

    echo "Submitted: $job_name"
}

# ── Submit all combinations ───────────────────────────────────────────────────
total=0
for weight in "${WEIGHTS[@]}"; do
    for density in "${DENSITIES[@]}"; do
        for ds in "${DATASETS[@]}"; do
            submit_sweep "$EXPERIMENT" "$weight" "$density" "$ds"
            total=$(( total + 1 ))
        done
    done
done

echo ""
echo "Submitted ${total} jobs for experiment '${EXPERIMENT}'."
echo "When all jobs finish, aggregate results with:"
echo "  python scripts/aggregate_sweep_results.py ${EXPERIMENT}"
