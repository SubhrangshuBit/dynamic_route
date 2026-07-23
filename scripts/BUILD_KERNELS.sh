#!/bin/bash -l
# scripts/BUILD_KERNELS.sh — Compile the CUDA kernel packages that ship no
# prebuilt wheel for our stack (cp311 + torch 2.11 + cu128): causal-conv1d and
# flash-attn.  Submit from the repo root with:
#
#     mkdir -p logs/build && qsub scripts/BUILD_KERNELS.sh
#
# The mkdir is not optional and cannot move into the script body: the scheduler
# opens the -o/-e files below before the body ever runs, so a missing log dir
# fails the submission with `error: can't open output file ...`.
#
# CPU budget — the reason a plain `MAX_JOBS=$(nproc)` build gets killed:
#   * Total load is MAX_JOBS * (nvcc --threads), not MAX_JOBS.  flash-attn's
#     setup.py appends `--threads $NVCC_THREADS` and defaults it to 4, so
#     MAX_JOBS=8 asks the scheduler for ~32 cores.
#   * causal-conv1d hardcodes `--threads 4` — NVCC_THREADS is ignored there, so
#     it needs a correspondingly smaller MAX_JOBS.
#   * $(nproc) reports the node's cores, not the slots allocated to the job.
#     $NSLOTS is the allocation; budget against that.
#
# No GPU is requested: TORCH_CUDA_ARCH_LIST drives codegen, so nothing here
# needs to query a device.

set -euo pipefail
cd /projectnb/vkolagrp/sbit/dynamic_route
mkdir -p logs/build

module load miniconda
module load cuda/12.8
module load gcc/12.2.0

conda activate train

# Keep BLAS/OpenMP in the build tooling single-threaded; they add load the
# scheduler counts but that no compile step benefits from.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# L40S / Ada. Use "9.0" for H100, "8.0" for A100. A single arch keeps both the
# build time and the per-job memory well down.
export TORCH_CUDA_ARCH_LIST="8.9"

SLOTS="${NSLOTS:-8}"

echo "=== allocated slots: ${SLOTS} (nproc reports $(nproc), node has $(grep -c ^processor /proc/cpuinfo)) ==="
nvcc --version | tail -2
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# --- causal-conv1d: --threads is hardcoded to 4 upstream ---
export NVCC_THREADS=1                       # ignored by this package, set for clarity
export MAX_JOBS=$(( (SLOTS - 2) / 4 ))      # -2 leaves headroom for ninja + linker
(( MAX_JOBS < 1 )) && MAX_JOBS=1
echo "=== causal-conv1d: MAX_JOBS=${MAX_JOBS} x 4 hardcoded nvcc threads = $(( MAX_JOBS * 4 )) ==="
pip install --no-build-isolation --no-cache-dir causal-conv1d==1.6.2.post1

# --- flash-attn: NVCC_THREADS is honoured, so split the budget explicitly ---
export NVCC_THREADS=2
export MAX_JOBS=$(( SLOTS / NVCC_THREADS - 1 ))   # -1 leaves headroom for ninja + linker
(( MAX_JOBS < 1 )) && MAX_JOBS=1
echo "=== flash-attn: MAX_JOBS=${MAX_JOBS} x NVCC_THREADS=${NVCC_THREADS} = $(( MAX_JOBS * NVCC_THREADS )) of ${SLOTS} slots ==="
pip install --no-build-isolation --no-cache-dir flash-attn==2.8.3.post1

echo "=== verifying ==="
python -c "import causal_conv1d, flash_attn; print('causal_conv1d', causal_conv1d.__version__); print('flash_attn', flash_attn.__version__)"