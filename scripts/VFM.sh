#!/bin/bash -l
#$ -P vkolagrp
#$ -pe omp 32
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l gpu_c=8.0
#$ -l h_rt=1:00:00
#$ -m bea
#$ -N VFM_fullB
#$ -j y
#$ -o logs/vfm/$JOB_NAME.$JOB_ID.log

# Usage (see vfm/README.md):
#   qsub scripts/VFM.sh data num_workers=16                             # label tables + token cache
#   qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" head            # stage 1: frozen ViT + head
#   qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" full            # stage 2: backbone fine-tuning
#   qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" full sam_rho=0.5
#   qsub scripts/VFM.sh merge full                                      # merge task vectors + evaluate

cd /projectnb/vkolagrp/sbit/dynamic_route
module load miniconda
module load cuda/12.8
conda activate train
set -euo pipefail
export PYTHONPATH=$PWD
export OUTLINES_CACHE_DIR=${TMPDIR:-/tmp}/outlines.${JOB_ID:-$$}   # per-job: concurrent jobs corrupt the shared sqlite cache

STAGE=$1; shift
case $STAGE in
    data)  python -m vfm.data "$@" ;;
    train) read -r -a DATASETS <<< "$1"; MODE=$2; shift 2
           for ds in "${DATASETS[@]}"; do
               echo "==== $MODE $ds $* ===="
               python -m vfm.train dataset="$ds" ft_mode="$MODE" "$@" || echo "FAILED: $ds" >&2
           done ;;
    merge) RUN=$1; shift
           python -m vfm.evaluate merge_runs="$RUN" "$@" ;;
esac
