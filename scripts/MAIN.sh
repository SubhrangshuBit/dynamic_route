#!/bin/bash -l
# scripts/MAIN.sh — Submit K-fold training jobs.
# Each fold x dataset combination is an independent qsub job with its own

set -euo pipefail

submit() {
    local exp="$1" ds="$2" fold="$3"
    local job_name="TR_${exp}_${ds}_fold${fold}"
    local log_dir="logs/${exp}/${ds}/fold${fold}"
    mkdir -p "$log_dir"

    qsub \
        -N  "$job_name" \
        -o  "${log_dir}/${job_name}.\$JOB_ID.out" \
        -e  "${log_dir}/${job_name}.\$JOB_ID.err" \
        -P  vkolagrp \
        -pe omp 16 \
        -m  bea \
        -l  gpus=1 \
        -l  gpu_memory=96G \
        -l  h_rt=12:00:00 \
        << EOF
#!/bin/bash -l
cd /projectnb/vkolagrp/sbit/dynamic_route
mkdir -p logs/${exp}

module load miniconda
module load cuda/12.8
module load gcc/12.2.0
module load openmpi
conda activate train

export NLTK_DATA=/projectnb/vkolagrp/\$USER/.cache/nltk_data            # NLTK data
export HF_HOME=/projectnb/vkolagrp/\$USER/huggingface                   # Hugging Face home
export TRANSFORMERS_CACHE=\$HF_HOME/transformers                        # Transformers cache
export HF_DATASETS_CACHE=\$HF_HOME/datasets                             # Hugging Face datasets cache
export VLLM_CACHE_ROOT=/projectnb/vkolagrp/\$USER/.cache/vllm_cache     # vLLM cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/\$USER/triton/.triton       # Triton cache
export TORCH_COMPILE_CACHE_DIR=/projectnb/vkolagrp/\$USER/.cache        # Torch compile cache
export TORCH_DISTRIBUTED_DEBUG=DETAIL                                   # Torch distributed debug
export TORCHELASTIC_ERROR_FILE="\$PWD/torchelastic_error.json"          # Torch elastic error file
export TOKENIZERS_PARALLELISM=false                                     # Disable tokenizer parallelism
export PYTORCH_ALLOC_CONF=expandable_segments:True                      # Reduce memory fragmentation
export LD_LIBRARY_PATH=\$MPI_DIR/lib:\$LD_LIBRARY_PATH                  # MPI shared libraries for DeepSpeed
export PYTHONPATH=/projectnb/vkolagrp/sbit/dynamic_route/dymerge

NUM_GPUS=\$(echo "\$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
echo "CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES | NUM_GPUS=\$NUM_GPUS"

accelerate launch \\
  --num_processes \$NUM_GPUS \\
  --num_machines 1 \\
  --mixed_precision bf16 \\
  --deepspeed_config_file configs/deepspeed/ds_config.json \\
  main.py \\
    --fold ${fold} \\
    --dataset_name ${ds} \\
    --experiment_name ${exp}
EOF
    echo "Submitted: $job_name (fold=${fold})"
}

# ==== Submit K-fold jobs (folds replace seeds) ==== #
# submit <experiment_base> <dataset> <fold>
#   experiment_base : base experiment name
#   dataset         : Hemorrhage | TemporalAtrophy | FrontalAtrophy | BMC | BSH | LHMC
#   fold            : k-fold index (0..K-1); RNG seed stays fixed at the config `seed`
# Run lib/data/make_kfolds.py once beforehand to materialise the fold splits
# (--dataset naccqa for the NACC tasks, --dataset clinicalqa for BMC/BSH/LHMC).
for fold in 0 1 2; do
    for ds in BMC; do
        submit "B1_3CV" "$ds" "$fold"
    done
done
