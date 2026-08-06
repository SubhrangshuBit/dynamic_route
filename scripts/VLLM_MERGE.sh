#!/bin/bash -l
#$ -P vkolagrp
#$ -pe omp 16
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l h_rt=12:00:00
#$ -m bea
#$ -o logs/$JOB_NAME.$JOB_ID.out
#$ -e logs/$JOB_NAME.$JOB_ID.err

# Merge the per-task adapters, then evaluate the merged model.
# qsub scripts/VLLM_MERGE.sh B1_3CV cat fold0 "Infarcts BMC"
cd /projectnb/vkolagrp/sbit/dynamic_route
EXPERIMENT="${1:-B1_3CV}"
ALGO="${2:-cat}"
SLOT="${3:-fold0}"
read -r -a DATASETS <<< "${4:-Infarcts Hemorrhage TemporalAtrophy}"
TASKS=(BMC BSH LHMC)
CKPT=checkpoint-souped
EVAL_SEED=42

module load miniconda
module load cuda/12.8
module load gcc/12.2.0
conda activate train
set -euo pipefail

export HF_HOME=/projectnb/vkolagrp/$USER/huggingface
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export NLTK_DATA=/projectnb/vkolagrp/$USER/.cache/nltk_data
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/$USER/.cache/vllm_cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/

# ==== Merge (train env) ====
LORA=""
for task in "${TASKS[@]}"; do
    LORA+="save_folder/checkpoints/${EXPERIMENT}/${task}/${SLOT}/${CKPT} "
done

MERGED=$(python3 eval/merge_adapters.py \
    --experiment_name "$EXPERIMENT" --combination_type "$ALGO" --lora_path $LORA \
    | tee /dev/stderr | sed -n 's/^Target merged path: //p')
if [ -z "$MERGED" ] || [ ! -f "$MERGED/config.json" ]; then
    echo "ERROR: merge produced no checkpoint: ${MERGED:-<unresolved>}" >&2
    exit 1
fi

# ==== Evaluate (infer env) ====
set +u; conda deactivate; conda activate infer; set -u
export LD_LIBRARY_PATH=/projectnb/vkolagrp/sbit/.conda/envs/infer/lib:${LD_LIBRARY_PATH:-}

for ds in "${DATASETS[@]}"; do
    # NACC tasks share one filename; the clinical sites are named per dataset.
    case " Hemorrhage TemporalAtrophy Infarcts FrontalAtrophy " in
        *" $ds "*) data="dataset/naccqa/${ds}/NACC_DATA_test.json" ;;
        *)         data="dataset/clinicalqa/${ds}/${ds}_DATA_test.json" ;;
    esac
    out="save_folder/logs/${EXPERIMENT}/merged_${ALGO}/${SLOT}/${ds}/"

    echo "==== EM_${EXPERIMENT}_${ALGO}_${SLOT}_${ds} ===="
    python3 eval/evaluate_vllm.py \
        --model_name    "$MERGED" \
        --use_lora      False \
        --dataset_name  "$ds" \
        --dataset_path  "$data" \
        --video_folder  "vllm_cache/merged/${ds}/" \
        --result_dir    "results/${EXPERIMENT}/merged_${ALGO}/${SLOT}/${ds}/" \
        --logs_save_dir "$out" \
        --save_dir      "$out" \
        --seed          "$EVAL_SEED" \
        --batch_size    128 \
        --num_workers   8 \
        --prefetch      4 \
        --resume        True || echo "FAILED: $ds" >&2
done
