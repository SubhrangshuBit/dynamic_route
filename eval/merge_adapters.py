#!/usr/bin/env python
# coding=utf-8
"""
Merge LoRA adapter(s) into a single HuggingFace checkpoint.

Run this script in the PEFT/transformers environment (no vLLM required).
The merged model is saved to:
    save_folder/checkpoints/{experiment_name}/merged_{dataset}@{ckpt}[_...]
"""

import os
import sys
import argparse

from utils.io import load_config
from utils.lora import get_merged_path, resolve_lora_to_merged_path


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter(s) into a base model checkpoint.")
    parser.add_argument(
        "--config", type=str, default="merge_config.yml", help="Path to YAML config (default: eval_config.yml)"
    )
    parser.add_argument(
        "--lora_path", type=str, nargs="+", default=None, help="One or more LoRA adapter paths (overrides config)"
    )
    parser.add_argument("--experiment_name", type=str, default=None, help="Experiment name (overrides config)")
    parser.add_argument(
        "--combination_type", type=str, default=None, help="Merge algorithm: linear/ties/dare_ties/cat/svd"
    )
    parser.add_argument("--weights", type=float, nargs="+", default=None, help="Per-adapter merge weights")
    parser.add_argument("--dry_run", action="store_true", help="Print the target merged path without merging")
    args = parser.parse_args()

    config = load_config(args.config) if os.path.isfile(args.config) else {}
    if args.experiment_name:
        config["experiment_name"] = args.experiment_name
    if args.combination_type:
        config["lora_merge_combination_type"] = args.combination_type
    if args.weights:
        config["lora_merge_weights"] = args.weights

    # Resolve lora_path list from CLI or config
    if args.lora_path:
        lora_paths = args.lora_path
    else:
        lora_cfg = config.get("lora_path")
        if not lora_cfg:
            print("ERROR: No lora_path provided via --lora_path or config.", file=sys.stderr)
            sys.exit(1)
        dataset_name = config.get("dataset_name", "")
        lora_paths = (
            [p.format(dataset_name=dataset_name) for p in lora_cfg]
            if isinstance(lora_cfg, (list, tuple))
            else [lora_cfg.format(dataset_name=dataset_name)]
        )

    # Stale config weights (wrong adapter count) fall back to uniform 1.0
    weights = config.get("lora_merge_weights")
    if weights and len(weights) != len(lora_paths):
        config["lora_merge_weights"] = None

    merged_dir = get_merged_path(lora_paths, config)
    print(f"Target merged path: {merged_dir}")

    if args.dry_run:
        return

    if os.path.isdir(merged_dir) and os.path.isfile(os.path.join(merged_dir, "config.json")):
        print("Merged model already exists — skipping merge. Delete the directory to re-merge.")
        return

    resolve_lora_to_merged_path(lora_paths, config)
    print(f"\nDone. Merged model saved to:\n  {merged_dir}")
    print("\nNext step (vLLM environment):")
    print(f"  python eval/evaluate_merged.py --merged_model_path {merged_dir}")


if __name__ == "__main__":
    main()
