#!/usr/bin/env python
# coding=utf-8
"""
Compose TALOS task vectors into a merged full HuggingFace model checkpoint.

Each disease-specific fine-tuned checkpoint contributes a task vector:
    ΔW_i = W_finetuned_i − W_pretrained

These are composed via scaled linear addition:
    W_merged = W_pretrained + scaling_coef × Σ_i ΔW_i

The merged checkpoint is a standard HF model directory (no PEFT) and can be
evaluated directly with talos/evaluate_talos.py.

Reuses an existing merged checkpoint if one is already present at the target path.

Usage:
    python talos/merge_talos.py \\
        --config talos/talos_config.yml \\
        --finetuned_paths path/to/Hemorrhage/checkpoint-N \\
                          path/to/TemporalAtrophy/checkpoint-N \\
                          path/to/FrontalAtrophy/checkpoint-N \\
        --scaling_coef 0.3
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from talos.task_vectors import apply_task_vectors, create_task_vector
from utils.io import load_config


def _merge_tag(finetuned_paths: list[str], scaling_coef: float) -> str:
    """Build a human-readable directory tag for the merged checkpoint."""
    tags = []
    for p in finetuned_paths:
        parts = os.path.normpath(os.path.abspath(p)).split(os.sep)
        for i, part in enumerate(parts):
            if part.startswith("checkpoint-"):
                dataset = parts[i - 1] if i > 0 else "unknown"
                tags.append(f"{dataset}@{part[len('checkpoint-'):]}")
                break
        else:
            tags.append(os.path.basename(p.rstrip(os.sep)))
    coef_str = f"coef{scaling_coef:.2f}".replace(".", "p")
    return "linear_" + "_".join(tags) + "_" + coef_str


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge TALOS task vectors.")
    parser.add_argument("--config", default="talos/talos_config.yml",
                        help="Path to talos_config.yml.")
    parser.add_argument("--finetuned_paths", nargs="+", required=True,
                        help="Paths to fine-tuned HF checkpoints (one per disease).")
    parser.add_argument("--scaling_coef", type=float, default=None,
                        help="Uniform scaling coefficient for each task vector.")
    parser.add_argument("--out_path", type=str, default=None,
                        help="Output directory for merged checkpoint (auto-generated if omitted).")
    args = parser.parse_args()

    config = load_config(args.config) if os.path.isfile(args.config) else {}

    pretrained_id = config.get("model_id", "Qwen/Qwen3.5-4B")
    scaling_coef  = args.scaling_coef
    if scaling_coef is None:
        scaling_coef = float(config.get("talos_scaling_coef", 0.3))

    finetuned_paths = [os.path.abspath(p) for p in args.finetuned_paths]

    out_path = args.out_path
    if out_path is None:
        exp = config.get("experiment_name", "talos_baseline")
        tag = _merge_tag(finetuned_paths, scaling_coef)
        out_path = os.path.join("save_folder", "checkpoints", exp, "merged", tag)
    out_path = os.path.abspath(out_path)

    if os.path.isdir(out_path) and os.path.isfile(os.path.join(out_path, "config.json")):
        print(f"[merge_talos] Reusing existing checkpoint: {out_path}")
        return

    print(
        f"[merge_talos] Merging {len(finetuned_paths)} checkpoint(s)\n"
        f"              pretrained : {pretrained_id}\n"
        f"              scaling_coef: {scaling_coef}\n"
        f"              output      : {out_path}"
    )

    task_vectors  = [create_task_vector(pretrained_id, p) for p in finetuned_paths]
    scaling_coefs = [scaling_coef] * len(task_vectors)

    apply_task_vectors(pretrained_id, task_vectors, scaling_coefs, out_path)
    print(f"[merge_talos] Done → {out_path}")


if __name__ == "__main__":
    main()
