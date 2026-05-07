#!/usr/bin/env python
# coding=utf-8
"""
TALOS training — full fine-tuning with element-level sparse gradient masking.

Pipeline:
  1. Score base model target parameters on calibration data → binary masks.
     (Skipped if talos_mask_path already exists on disk.)
  2. Reload model for training; unfreeze target parameter weights.
  3. Attach gradient masks: hooks zero updates at high-sensitivity positions.
  4. Train with the existing lib/trainer.py pipeline.

Usage:
    # Full training run:
    accelerate launch \\
        --num_processes $NUM_GPUS --mixed_precision bf16 \\
        --deepspeed_config_file configs/ds_config.json \\
        talos/train_talos.py [config_path]

    # Mask generation only (verify before committing GPU hours):
    python talos/train_talos.py [config_path] --score-only
"""

import argparse
import gc
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.dataset import RadiologyDataset
from lib.model import _expand_lora_targets, load_model
from lib.trainer import MRIVideoDataset, trainer_loader
from talos.masked_trainer import apply_gradient_masks
from talos.score_weights import compute_weight_masks
from utils.io import CustomStream, load_config, load_dataset, seed_everything


def _load_calibration_subset(calib_path: str, disease: str, config: dict, processor):
    """
    Load the unified calibration JSON (NACC_ATTR_DATA.json), filter to records
    whose "disease" field matches the current disease, and return a Subset of
    MRIVideoDataset.  Mirrors the per-disease filtering in compute_fim_scores.py.
    """
    with open(calib_path) as f:
        raw_records: list[dict] = json.load(f)

    id_to_disease = {
        r.get("ID", r.get("NACCID", "")): r.get("disease", "unknown")
        for r in raw_records
    }

    raw_ds   = RadiologyDataset(calib_path)
    video_ds = MRIVideoDataset(raw_ds, config, processor)

    disease_indices: list[int] = []
    for i, record in enumerate(raw_ds.data):
        sid = record.get("ID", record.get("NACCID", ""))
        if id_to_disease.get(sid, "unknown") == disease:
            disease_indices.append(i)

    if not disease_indices:
        raise RuntimeError(
            f"[talos] No calibration samples found for disease='{disease}' "
            f"in {calib_path}. Check that the file was built with create_calibration.py."
        )

    print(f"[talos] Calibration subset: {len(disease_indices)} samples for '{disease}'")
    return Subset(video_ds, disease_indices)


def _unfreeze_target_modules(model, target_modules: list[str]) -> int:
    """Enable requires_grad on .weight of each resolved target module."""
    target_set = set(target_modules)
    n = 0
    for name, module in model.named_modules():
        if name in target_set and hasattr(module, "weight") and module.weight is not None:
            module.weight.requires_grad_(True)
            n += 1
    return n


def main(config: dict, score_only: bool = False) -> None:
    dataset_name = config["dataset_name"]
    train_dataset_path = config["train_dataset_path"].format(dataset_name=dataset_name)
    val_dataset_path = config["val_dataset_path"].format(dataset_name=dataset_name)
    num_training_epoch = config["num_training_epoch"]
    task = config.get("task", "QA")

    sparsity   = float(config.get("talos_sparsity", 0.9))
    n_samples  = int(config.get("talos_n_samples", 64))
    calib_path = config.get("talos_calibration_path", "dataset/naccqa/NACC_ATTR_DATA.json")
    mask_tmpl  = config.get(
        "talos_mask_path",
        "dataset/talos_masks/{dataset_name}_weight_masks.pt",
    )
    mask_path  = mask_tmpl.format(dataset_name=dataset_name)

    # ── Step 1: Compute or load masks ─────────────────────────────────────────
    # Only rank 0 computes and writes masks; other ranks wait, then load.
    _is_main = not dist.is_initialized() or dist.get_rank() == 0
    _device = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")

    # Always need target_modules (for unfreezing later); resolve on rank 0
    # from the score model config, then broadcast via the saved mask file.
    score_cfg = {**config, "use_lora": False, "attn_implementation": "eager"}

    if _is_main and not os.path.isfile(mask_path):
        print("[talos] Rank 0: computing weight masks on calibration data ...")
        score_model, processor = load_model(score_cfg)
        score_model = score_model.to(_device)
        score_model.eval()

        patterns = config.get("talos_target_modules", config.get("lora_target_modules", []))
        target_modules = _expand_lora_targets(score_model, patterns)
        print(f"[talos] Resolved {len(target_modules)} target modules")

        calib_ds = _load_calibration_subset(calib_path, dataset_name, config, processor)
        masks = compute_weight_masks(
            score_model,
            target_modules,
            calib_ds,
            config,
            processor,
            sparsity=sparsity,
            n_samples=n_samples,
        )

        os.makedirs(os.path.dirname(os.path.abspath(mask_path)), exist_ok=True)
        torch.save(masks, mask_path)
        print(f"[talos] Masks saved → {mask_path}")

        del score_model, calib_ds
        gc.collect()
        torch.cuda.empty_cache()

    # All ranks sync here, then load masks and resolve target_modules.
    if dist.is_initialized():
        dist.barrier()

    print(f"[talos] Loading masks from {mask_path}")
    masks = torch.load(mask_path, map_location="cpu", weights_only=True)

    # Resolve target_modules for unfreezing (cheap CPU-only load).
    _tmp, processor = load_model(score_cfg)
    patterns = config.get("talos_target_modules", config.get("lora_target_modules", []))
    target_modules = _expand_lora_targets(_tmp, patterns)
    del _tmp
    gc.collect()
    torch.cuda.empty_cache()

    if score_only:
        print("[talos] --score-only: done.")
        return

    # ── Step 2: Load model for training ──────────────────────────────────────
    print("[talos] Loading model for full fine-tuning ...")
    train_cfg = {**config, "use_lora": False}
    model, _ = load_model(train_cfg)

    # load_model freezes all params when use_lora=False; unfreeze target weights.
    n_unfrozen = _unfreeze_target_modules(model, target_modules)
    print(f"[talos] Unfroze {n_unfrozen} target weight parameters.")

    # ── Step 3: Register gradient masks ──────────────────────────────────────
    handles = apply_gradient_masks(model, masks)

    # ── Step 4: Train ─────────────────────────────────────────────────────────
    print("[talos] Starting training ...")
    train_dataset = load_dataset(train_dataset_path, config, processor)
    eval_dataset = load_dataset(val_dataset_path, config, processor)

    trainer = trainer_loader(
        config,
        model=model,
        processor=processor,
        dataset=train_dataset,
        labels=getattr(train_dataset, "path_labels", None),
        task=task,
        eval_dataset=eval_dataset,
        num_training_epoch=num_training_epoch,
    )

    resume = config.get("resume_from_checkpoint", False)
    trainer.train(resume_from_checkpoint=resume if resume else None)

    del handles  # hooks removed when handles are released


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="talos/talos_config.yml", help="Path to TALOS YAML config.")
    parser.add_argument("--dataset_name", type=str, default=None,
                        help="Override dataset_name from config (avoids shared-file races in qsub).")
    parser.add_argument("--score-only", action="store_true", help="Only compute masks; skip training.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.dataset_name:
        config["dataset_name"] = args.dataset_name
    seed_everything(config.get("seed", 42))
    dataset_name = config["dataset_name"]

    if not args.score_only:
        import wandb

        wandb.init(
            project=config.get("wandb_project", "dynamic_route"),
            name=config.get("wandb_run_name", f"{dataset_name}_talos"),
            config=config,
        )

    logs_dir = config.get(
        "logs_save_dir",
        f"save_folder/logs/talos_baseline/{dataset_name}/",
    ).format(dataset_name=dataset_name)

    cwd = os.getcwd()
    print(f"\nWorking directory: {cwd}\n")
    n_gpu = torch.cuda.device_count()
    print(f"GPUs available: {n_gpu} ({os.getenv('CUDA_VISIBLE_DEVICES')})\n")

    now = datetime.now()
    log_dir = os.path.join(logs_dir + "train", now.strftime("%Y-%m-%d"))
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, now.strftime("%H-%M-%S.log"))

    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sys.stdout = CustomStream(log_path, sys.stdout)
    print(yaml.dump(config, default_flow_style=False), "\n")

    main(config=config, score_only=args.score_only)
    sys.stdout = sys.__stdout__
