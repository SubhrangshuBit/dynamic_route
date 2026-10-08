module load miniconda
module load cuda/12.8
module load gcc/12.2.0
conda activate infer
set -euo pipefail

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

MODEL="${1:-Qwen/Qwen3.6-35B-A3B}"
TP="${2:-1}"

vllm serve "$MODEL" \
  --served-model-name local-llm \
  --port 8000 \
  --tensor-parallel-size "$TP" \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90

# Sanity check from another shell:
#   curl -s localhost:8000/v1/models | python -m json.tool