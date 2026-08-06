#!/bin/bash -l
#$ -P vkolagrp
#$ -pe omp 16
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l h_rt=12:00:00
#$ -m bea
#$ -o logs/qsub/$JOB_NAME.$JOB_ID.out
#$ -e logs/qsub/$JOB_NAME.$JOB_ID.err

# qsub scripts/VLLM_EVAL.sh O1_3CV "BMC BSH" fold0
cd /projectnb/vkolagrp/sbit/dynamic_route
EXPERIMENT="${1:-O1_3CV}"
read -r -a DATASETS <<< "${2:-BSH}"
SLOT="${3:-fold0}"
CKPT="${4-checkpoint-souped}"
EVAL_SEED=42

module load miniconda
module load cuda/12.8
module load gcc/12.2.0
conda activate infer
set -euo pipefail

export NLTK_DATA=/projectnb/vkolagrp/$USER/.cache/nltk_data
export HF_HOME=/projectnb/vkolagrp/$USER/huggingface
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/$USER/.cache/vllm_cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/$USER/triton/.triton
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/$USER/.cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/
export LD_LIBRARY_PATH=/projectnb/vkolagrp/sbit/.conda/envs/infer/lib:${LD_LIBRARY_PATH:-}

for ds in "${DATASETS[@]}"; do
    # NACC tasks share one filename; the clinical sites are named per dataset.
    case " Hemorrhage TemporalAtrophy Infarcts FrontalAtrophy " in
        *" $ds "*) data="dataset/naccqa/${ds}/NACC_DATA_test.json" ;;
        *)         data="dataset/clinicalqa/${ds}/${ds}_DATA_test.json" ;;
    esac

    lora="--use_lora False"
    if [ -n "$CKPT" ]; then
        lora="--use_lora True --lora_path save_folder/checkpoints/${EXPERIMENT}/${ds}/${SLOT}/${CKPT}"
    fi

    echo "==== EV_${EXPERIMENT}_${ds}_${SLOT} ===="
    python3 eval/evaluate_vllm.py \
        --dataset_name  "$ds" \
        --dataset_path  "$data" \
        --video_folder  "vllm_cache/${ds}/" \
        --result_dir    "results/${EXPERIMENT}/${ds}/${SLOT}/" \
        --logs_save_dir "save_folder/logs/${EXPERIMENT}/${ds}/${SLOT}/" \
        --seed          "$EVAL_SEED" \
        --batch_size    128 \
        --num_workers   8 \
        --prefetch      4 \
        --resume        True \
        $lora || echo "FAILED: $ds" >&2
done
