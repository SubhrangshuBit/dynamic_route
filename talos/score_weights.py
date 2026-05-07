# coding=utf-8
"""
Compute element-level gradient-squared sensitivity for target model parameters
on a calibration dataset, producing binary masks for TALOS sparse fine-tuning.

Masks are computed on the BASE model (use_lora=False, attn_implementation="eager").
Each target weight parameter W is scored by accumulated squared gradients:
    score[i,j] += (dL / dW[i,j])^2
A single global threshold at the sparsity-th quantile freezes high-sensitivity
elements; only the low-sensitivity bottom (1-sparsity) fraction is updated.

Output mask convention:
    True  = low sensitivity  = ALLOWED to update during training
    False = high sensitivity = gradient zeroed (effectively frozen)

Usage (standalone):
    python talos/score_weights.py talos/talos_config.yml \\
        dataset/naccqa/NACC_ATTR_DATA.json \\
        Hemorrhage \\
        dataset/talos_masks/Hemorrhage_weight_masks.pt \\
        0.9 64
"""

import gc
import json
import os
import sys
import tempfile
from collections import defaultdict

import numpy as np
import torch
import yaml
from torch.utils.data import Subset

from attr.compute_attr import _build_batch, _run_sample  # noqa: E402
from lib.dataset import RadiologyDataset
from lib.model import _expand_lora_targets, load_model
from lib.trainer import MRIVideoDataset


def _get_target_weight_params(model, target_modules: list[str]) -> dict[str, torch.nn.Parameter]:
    """Map fully-resolved module name → weight Parameter for each target module."""
    result = {}
    target_set = set(target_modules)
    for name, module in model.named_modules():
        if name in target_set and hasattr(module, "weight") and module.weight is not None:
            result[name] = module.weight
    return result


def compute_weight_masks(
    model,
    target_modules: list[str],
    dataset,
    config: dict,
    processor,
    sparsity: float = 0.9,
    n_samples: int = 64,
) -> dict[str, torch.Tensor]:
    """
    Compute TALOS element-level binary masks for target weight parameters.

    Scores each element of every target weight matrix by accumulated squared
    gradient over calibration samples. Applies a single global threshold at
    the sparsity-th quantile: elements above it are frozen (False in mask).

    Args:
        model:          Base model (use_lora=False, attn_implementation="eager").
        target_modules: Fully resolved module names from _expand_lora_targets.
        dataset:        MRIVideoDataset for calibration (training split).
        config:         Training config dict.
        processor:      Processor for the model.
        sparsity:       Fraction of elements to FREEZE (0.9 → 90% frozen).
        n_samples:      Total calibration backward passes.

    Returns:
        {module_name: bool Tensor (same shape as module.weight)}
        True  = low sensitivity  = allowed to update
        False = high sensitivity = gradient zeroed
    """
    model.eval()

    param_map = _get_target_weight_params(model, target_modules)
    if not param_map:
        raise RuntimeError(
            "[score_weights] No target parameters found. " "Verify talos_target_modules match model named_modules."
        )
    print(f"[score_weights] Scoring {len(param_map)} target weight parameters")

    # Enable grad only on target params.
    for p in model.parameters():
        p.requires_grad_(False)
    for param in param_map.values():
        param.requires_grad_(True)

    scores = {name: torch.zeros_like(param, dtype=torch.float32) for name, param in param_map.items()}
    storage: dict = {}  # required by _run_sample signature

    n_ok = 0
    for idx in range(len(dataset)):
        if n_ok >= n_samples:
            break
        example = dataset[idx]
        if example is None:
            continue

        with tempfile.TemporaryDirectory() as tmpdir:
            batch = _build_batch(example, config, processor, tmpdir)
            if batch is None:
                continue
            ok = _run_sample(model, batch, storage)

        if not ok:
            continue

        for name, param in param_map.items():
            if param.grad is not None:
                scores[name].add_(param.grad.detach().float().pow(2))

        n_ok += 1
        if n_ok % 8 == 0 or n_ok == n_samples:
            print(f"[score_weights] {n_ok}/{n_samples} calibration samples done")

    if n_ok == 0:
        raise RuntimeError("[score_weights] No calibration samples succeeded — check dataset and model.")
    print(f"[score_weights] Calibration complete: {n_ok} samples")

    # Restore no-grad state.
    for param in param_map.values():
        param.requires_grad_(False)

    # Global threshold: mask = True for elements in bottom (1-sparsity) fraction.
    # torch.quantile is limited to 2^24 elements; use numpy which has no such cap.
    all_np = np.concatenate([s.flatten().float().cpu().numpy() for s in scores.values()])
    threshold = float(np.quantile(all_np, sparsity))
    print(
        f"[score_weights] Global threshold at {sparsity:.0%} quantile: "
        f"{threshold:.4e}  (over {all_np.size:,} elements)"
    )

    masks: dict[str, torch.Tensor] = {}
    n_active = n_total = 0
    for name, score in scores.items():
        mask = score <= threshold  # True = low sensitivity = update allowed
        masks[name] = mask.cpu()
        n_active += int(mask.sum().item())
        n_total += mask.numel()

    pct = 100.0 * n_active / max(n_total, 1)
    print(f"[score_weights] Active (updatable) elements: " f"{n_active:,} / {n_total:,} ({pct:.1f}%)")
    return masks


def main(config_path, calib_path, disease, out_path, sparsity, n_samples):
    """
    Standalone entry point.

    Args:
        config_path:  Path to talos_config.yml.
        calib_path:   Path to unified calibration JSON (NACC_ATTR_DATA.json).
        disease:      Disease name to filter from the calibration set.
        out_path:     Where to save the mask .pt file.
        sparsity:     Fraction of elements to freeze.
        n_samples:    Calibration backward passes.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    score_config = {**config, "use_lora": False, "attn_implementation": "eager"}

    print(f"[score_weights] Loading base model: {config['model_id']}")
    model, processor = load_model(score_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    patterns = config.get("talos_target_modules", config.get("lora_target_modules", []))
    target_modules = _expand_lora_targets(model, patterns)
    print(f"[score_weights] Resolved {len(target_modules)} target modules")

    # Filter calibration JSON to the requested disease (mirrors compute_fim_scores.py).
    with open(calib_path) as f:
        raw_records: list[dict] = json.load(f)
    id_to_disease = {
        r.get("ID", r.get("NACCID", "")): r.get("disease", "unknown")
        for r in raw_records
    }
    raw_ds   = RadiologyDataset(calib_path)
    video_ds = MRIVideoDataset(raw_ds, config, processor)
    disease_indices = [
        i for i, r in enumerate(raw_ds.data)
        if id_to_disease.get(r.get("ID", r.get("NACCID", "")), "unknown") == disease
    ]
    if not disease_indices:
        raise RuntimeError(
            f"[score_weights] No calibration samples for disease='{disease}' in {calib_path}"
        )
    dataset = Subset(video_ds, disease_indices)
    print(f"[score_weights] Calibration subset: {len(dataset)} samples for '{disease}'")

    masks = compute_weight_masks(
        model, target_modules, dataset, config, processor,
        sparsity=sparsity, n_samples=n_samples,
    )

    del model, dataset
    gc.collect()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(masks, out_path)
    print(f"[score_weights] Saved {len(masks)} masks → {out_path}")


if __name__ == "__main__":
    _config  = sys.argv[1] if len(sys.argv) > 1 else "talos/talos_config.yml"
    _calib   = sys.argv[2] if len(sys.argv) > 2 else "dataset/naccqa/NACC_ATTR_DATA.json"
    _disease = sys.argv[3] if len(sys.argv) > 3 else "Hemorrhage"
    _out     = sys.argv[4] if len(sys.argv) > 4 else "dataset/talos_masks/Hemorrhage_weight_masks.pt"
    _sp      = float(sys.argv[5]) if len(sys.argv) > 5 else 0.9
    _ns      = int(sys.argv[6])   if len(sys.argv) > 6 else 64

    main(_config, _calib, _disease, _out, _sp, _ns)
