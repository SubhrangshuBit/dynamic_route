# coding=utf-8
"""
Compute element-level Fisher-diagonal sensitivity for target model parameters
on a calibration dataset, producing binary masks for TALOS sparse fine-tuning.

Scoring follows the original TaLoS paper (iurada et al., arXiv 2504.02620):
each weight element W[i,j] is scored by the diagonal of the Fisher Information
Matrix, approximated via Categorical label sampling from the model's OWN
predictive distribution (not the true supervised labels):

    ỹ ~ p(· | x, θ)          # sample from model's distribution
    score[i,j] += (∂ log p(ỹ|x,θ) / ∂W[i,j])²

Sampling from p(·|x,θ) rather than backpropping through the true-label loss
is the defining feature of FIM-diagonal estimation; it removes dependence on
label noise and measures intrinsic parameter sensitivity.

For the autoregressive VLM setting, sampling is restricted to the answer-token
positions (labels != -100) so the score reflects sensitivity on the output the
model is trained to produce, not on the full context prefix.

A single global threshold at the (1-sparsity) quantile freezes high-sensitivity
elements; only the low-sensitivity bottom sparsity-fraction is updated.

Output mask convention:
    True  = low sensitivity  = ALLOWED to update during training
    False = high sensitivity = gradient scaled by 0.1 (soft-frozen, matching
                               the original TaLoS 0.1-mask convention)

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

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import Subset

from attr.compute_attr import _build_batch  # noqa: E402
from lib.dataset import RadiologyDataset
from lib.model import _expand_lora_targets, load_model
from lib.trainer import MRIVideoDataset


def _fim_backward(model, batch: dict) -> bool:
    """
    One FIM-diagonal backward pass using Categorical label sampling.

    Matches the original TaLoS TaLoS.score() logic (vision/pruners.py):
      logits = model(input)
      ỹ = Categorical(logits).sample()          # sample from model's distribution
      backward(log p(ỹ | x, θ))                # gradient of log-prob of sample

    Adapted for autoregressive VLMs: sampling and gradient accumulation are
    restricted to answer-token positions (labels != -100) so that the FIM
    estimate reflects answer-generation sensitivity rather than context.

    Args:
        model: Model in eval mode with target params requiring grad.
        batch: Output of _build_batch — must contain 'labels' for position mask.

    Returns:
        True on success, False on OOM or other error.
    """
    _extra_keys = {"raw_texts", "answer_label", "path_label", "question_type", "question_type_id", "_temp_dir"}
    device = next(model.parameters()).device

    # Build model inputs WITHOUT labels so the model returns raw logits.
    model_inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
        if k not in _extra_keys and k != "labels"
    }
    labels = batch.get("labels")  # (B, T) — used only for position mask

    try:
        model.zero_grad()
        outputs = model(**model_inputs)
        logits = outputs.logits  # (B, T, V)
        B, T, V = logits.shape

        # Shift: predict positions 1..T from logits at 0..T-1.
        shift_logits = logits[..., :-1, :].contiguous().reshape(-1, V)  # (B*(T-1), V)

        # Restrict to answer-token positions using the labels mask.
        if labels is not None:
            shift_labels = labels[..., 1:].contiguous().reshape(-1)  # (B*(T-1),)
            valid = shift_labels != -100
            if not valid.any():
                return False
            answer_logits = shift_logits[valid]  # (n_ans, V)  — grad flows through index
        else:
            answer_logits = shift_logits

        # Sample pseudo-labels from the model's predictive distribution (detached).
        with torch.no_grad():
            sampled = torch.distributions.Categorical(logits=answer_logits).sample()  # (n_ans,)

        # Compute log p(ỹ | x, θ) and backprop — this is the FIM-diagonal estimator.
        log_probs = F.log_softmax(answer_logits, dim=-1)  # (n_ans, V)
        nll = -log_probs.gather(1, sampled.unsqueeze(1)).squeeze(1).sum()  # scalar
        nll.backward()

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("[score_weights] OOM during FIM backward — skipping sample")
        return False
    except Exception as e:
        print(f"[score_weights] ERROR during FIM backward: {e}")
        return False
    finally:
        torch.cuda.empty_cache()

    return True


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

    Each weight element is scored by the FIM diagonal approximated via
    Categorical label sampling (_fim_backward).  A single global threshold
    at the sparsity-th quantile separates updatable (low-sensitivity) from
    frozen (high-sensitivity) elements, matching the original TaLoS
    _global_copy masking logic.

    Args:
        model:          Base model (use_lora=False, attn_implementation="eager").
        target_modules: Fully resolved module names from _expand_lora_targets.
        dataset:        MRIVideoDataset for calibration (training split).
        config:         Training config dict.
        processor:      Processor for the model.
        sparsity:       Fraction of elements KEPT UPDATABLE (low-sensitivity
                        bottom quantile).  Top (1-sparsity) fraction is frozen.
                        E.g. sparsity=0.7 → 70 % updatable, 30 % frozen.
        n_samples:      Number of calibration FIM backward passes.

    Returns:
        {module_name: bool Tensor (same shape as module.weight)}
        True  = low sensitivity  = allowed to update (full gradient)
        False = high sensitivity = gradient scaled by 0.1 (soft-frozen)
    """
    model.eval()

    param_map = _get_target_weight_params(model, target_modules)
    if not param_map:
        raise RuntimeError(
            "[score_weights] No target parameters found. " "Verify talos_target_modules match model named_modules."
        )
    print(
        f"[score_weights] Scoring {len(param_map)} target weight parameters "
        f"(FIM diagonal via Categorical sampling)"
    )

    # Enable grad only on target params.
    for p in model.parameters():
        p.requires_grad_(False)
    for param in param_map.values():
        param.requires_grad_(True)

    scores = {name: torch.zeros_like(param, dtype=torch.float32) for name, param in param_map.items()}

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
            ok = _fim_backward(model, batch)

        if not ok:
            continue

        for name, param in param_map.items():
            if param.grad is not None:
                scores[name].add_(param.grad.detach().float().pow(2))

        n_ok += 1
        if n_ok % 8 == 0 or n_ok == n_samples:
            print(f"[score_weights] {n_ok}/{n_samples} FIM samples done")

    if n_ok == 0:
        raise RuntimeError("[score_weights] No calibration samples succeeded — check dataset and model.")
    print(f"[score_weights] FIM calibration complete: {n_ok} samples")

    # Restore no-grad state.
    for param in param_map.values():
        param.requires_grad_(False)

    # Global threshold matching _global_copy in original TaLoS:
    # elements at or below the sparsity-th quantile are updatable (mask=True);
    # elements above it are soft-frozen (mask=False → gradient scaled by 0.1).
    # torch.quantile is limited to 2^24 elements; use numpy which has no such cap.
    all_np = np.concatenate([s.flatten().cpu().numpy() for s in scores.values()])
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
        sparsity:     Fraction of elements kept updatable (bottom quantile).
        n_samples:    FIM calibration backward passes.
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
    id_to_disease = {r.get("ID", r.get("NACCID", "")): r.get("disease", "unknown") for r in raw_records}
    raw_ds = RadiologyDataset(calib_path)
    video_ds = MRIVideoDataset(raw_ds, config, processor)
    disease_indices = [
        i
        for i, r in enumerate(raw_ds.data)
        if id_to_disease.get(r.get("ID", r.get("NACCID", "")), "unknown") == disease
    ]
    if not disease_indices:
        raise RuntimeError(f"[score_weights] No calibration samples for disease='{disease}' in {calib_path}")
    dataset = Subset(video_ds, disease_indices)
    print(f"[score_weights] Calibration subset: {len(dataset)} samples for '{disease}'")

    masks = compute_weight_masks(
        model,
        target_modules,
        dataset,
        config,
        processor,
        sparsity=sparsity,
        n_samples=n_samples,
    )

    del model, dataset
    gc.collect()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(masks, out_path)
    print(f"[score_weights] Saved {len(masks)} masks → {out_path}")


if __name__ == "__main__":
    _config = sys.argv[1] if len(sys.argv) > 1 else "talos/talos_config.yml"
    _calib = sys.argv[2] if len(sys.argv) > 2 else "dataset/naccqa/NACC_ATTR_DATA.json"
    _disease = sys.argv[3] if len(sys.argv) > 3 else "Hemorrhage"
    _out = sys.argv[4] if len(sys.argv) > 4 else "dataset/talos_masks/Hemorrhage_weight_masks.pt"
    _sp = float(sys.argv[5]) if len(sys.argv) > 5 else 0.9
    _ns = int(sys.argv[6]) if len(sys.argv) > 6 else 64

    main(_config, _calib, _disease, _out, _sp, _ns)
