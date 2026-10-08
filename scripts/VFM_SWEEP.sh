#!/bin/bash
# Stage-1 head sweep: one VFM.sh job per (head_lr, epochs), each training all DATASETS.
# Runs land in save_folder/vfm/runs/head_lr{LR}_ep{EP}/ (see `tag` in configs/vfm.yml).
# Usage: bash scripts/VFM_SWEEP.sh [extra key=value overrides passed to every job]

cd /projectnb/vkolagrp/sbit/dynamic_route

DATASETS="ARC BRATS MSLESSEG NACC"
LRS=(3e-4 1e-3)
EPOCHS=(50 100)
WARMUP=0.1
H_RT=2:00:00

submit() {  # lr epochs warmup
    local tag=lr$1_ep$2
    qsub -N VFM_head_$tag -l h_rt=$H_RT scripts/VFM.sh train "$DATASETS" head \
        head_lr=$1 epochs=$2 warmup=$3 tag=$tag "${@:4}"
}

submit 1e-4 20 0.05 "$@"   # old settings, isolates the new selection + cut-off tuning
for lr in "${LRS[@]}"; do
    for ep in "${EPOCHS[@]}"; do
        submit "$lr" "$ep" "$WARMUP" "$@"
    done
done
