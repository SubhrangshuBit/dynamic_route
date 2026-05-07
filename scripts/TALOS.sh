#!/bin/bash -l
# scripts/TALOS.sh — Submit TALOS full fine-tuning jobs via qsub.
#
# Set dataset_name in talos/talos_config.yml before submitting,
# or uncomment the sed line below to override it per submission.
#
# Usage:
#   bash scripts/TALOS.sh                     # submit Hemorrhage (default)
#   bash scripts/TALOS.sh TemporalAtrophy     # submit one disease
#   bash scripts/TALOS.sh --all               # submit all three diseases

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route

submit() {
    local ds="$1"
    local exp="talos_baseline"
    local job_name="talos_${ds}"
    local log_dir="logs/${exp}/${ds}"
    mkdir -p "$log_dir"

    qsub \
        -N  "$job_name" \
        -o  "${log_dir}/${job_name}.\$JOB_ID.out" \
        -e  "${log_dir}/${job_name}.\$JOB_ID.err" \
        -P  vkolagrp \
        -pe omp 16 \
        -m  bea \
        -l  gpus=1 \
        -l  gpu_memory=80G \
        -l  h_rt=24:00:00 \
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
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/dymerge

NUM_GPUS=\$(echo "\$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES | NUM_GPUS=\$NUM_GPUS"

# Override dataset_name for this job.
sed -i "s/^dataset_name:.*/dataset_name: \"${ds}\"/" talos/talos_config.yml

accelerate launch \\
  --num_processes \$NUM_GPUS \\
  --num_machines 1 \\
  --mixed_precision bf16 \\
  --deepspeed_config_file configs/ds_config.json \\
  talos/train_talos.py talos/talos_config.yml
EOF

    echo "Submitted: $job_name"
}

# == Parse arguments and submit ================================================
case "${1:-Hemorrhage}" in
    --all)
        submit "Hemorrhage"
        submit "TemporalAtrophy"
        submit "FrontalAtrophy"
        ;;
    *)
        submit "${1:-Hemorrhage}"
        ;;
esac
