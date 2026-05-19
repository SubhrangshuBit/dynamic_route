# coding=utf-8
"""
Task vector creation and linear composition for TALOS full fine-tuning.

Task vector:  ΔW = W_finetuned − W_pretrained  (per parameter).
Composition:  W_merged = W_pretrained + scaling_coef × Σ_i ΔW_i

This implements the linear task arithmetic from the TALOS paper for
combining multiple disease-specific full fine-tuned models into one
merged checkpoint suitable for multi-task inference.
"""

import gc
import os

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_hf_state_dict(path: str) -> dict[str, torch.Tensor]:
    """
    Load a HuggingFace checkpoint state dict from a directory.
    Prefers safetensors shards; falls back to pytorch_model .bin files.
    All tensors returned on CPU as float32.
    """
    shards = sorted(f for f in os.listdir(path) if f.endswith(".safetensors") and f.startswith("model"))
    if shards:
        sd: dict[str, torch.Tensor] = {}
        for fn in shards:
            sd.update(load_file(os.path.join(path, fn), device="cpu"))
        return {k: v.float() for k, v in sd.items()}

    bins = sorted(f for f in os.listdir(path) if f.endswith(".bin") and f.startswith("pytorch_model"))
    if bins:
        sd = {}
        for fn in bins:
            sd.update(torch.load(os.path.join(path, fn), map_location="cpu", weights_only=True))
        return {k: v.float() for k, v in sd.items()}

    raise FileNotFoundError(f"No model weight files found in {path}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_task_vector(
    pretrained_id: str,
    finetuned_path: str,
) -> dict[str, torch.Tensor]:
    """
    Compute task vector ΔW = W_finetuned − W_pretrained for all shared keys.

    Parameters not updated during TALOS training (frozen via gradient masking)
    will have near-zero delta — their contribution to the merged model is
    negligible, which is the desired behaviour for low-interference composition.

    Args:
        pretrained_id:   HuggingFace model ID or local checkpoint directory.
        finetuned_path:  Path to the full fine-tuned HF checkpoint directory.

    Returns:
        {param_name: delta_tensor (float32, CPU)}
    """
    print(f"[task_vectors] Loading pretrained weights: {pretrained_id}")
    pre_model = AutoModelForImageTextToText.from_pretrained(
        pretrained_id,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    pre_sd = {k: v.cpu().clone() for k, v in pre_model.state_dict().items()}
    del pre_model
    gc.collect()

    print(f"[task_vectors] Loading finetuned weights: {finetuned_path}")
    ft_sd = _load_hf_state_dict(finetuned_path)

    # Non-floating-point buffers (position IDs, token-type IDs, causal masks)
    # must be skipped — converting int64/uint8 to float32 produces garbage deltas.
    # Matches the original TaLoS task_vectors.py dtype guards.
    _skip_dtypes = {torch.int64, torch.uint8, torch.int32, torch.int16, torch.bool}

    task_vector: dict[str, torch.Tensor] = {}
    n_nonzero = 0
    for key in pre_sd:
        if key not in ft_sd:
            continue
        if pre_sd[key].dtype in _skip_dtypes:
            continue
        delta = ft_sd[key].float() - pre_sd[key].float()
        task_vector[key] = delta
        if delta.abs().max().item() > 1e-9:
            n_nonzero += 1

    del ft_sd, pre_sd
    gc.collect()

    print(f"[task_vectors] Task vector built: {len(task_vector)} params, " f"{n_nonzero} with non-zero delta.")
    return task_vector


def apply_task_vectors(
    pretrained_id: str,
    task_vectors: list[dict[str, torch.Tensor]],
    scaling_coefs: list[float],
    out_path: str,
) -> str:
    """
    Compose task vectors via linear addition and save the merged model.

        W_merged[k] = W_pretrained[k] + Σ_i (scaling_coefs[i] × task_vectors[i][k])

    Accumulation is done in float32; the merged model is saved in bfloat16.

    Args:
        pretrained_id:  HuggingFace model ID or local checkpoint directory.
        task_vectors:   List of task vector dicts from create_task_vector().
        scaling_coefs:  Per-task-vector scaling factors (same length).
        out_path:       Directory to save the merged HF checkpoint.

    Returns:
        out_path (absolute)
    """
    if len(task_vectors) != len(scaling_coefs):
        raise ValueError(
            f"task_vectors ({len(task_vectors)}) and scaling_coefs "
            f"({len(scaling_coefs)}) must have the same length."
        )

    print(f"[task_vectors] Loading pretrained for merge: {pretrained_id}")
    merged_model = AutoModelForImageTextToText.from_pretrained(
        pretrained_id,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    merged_sd = merged_model.state_dict()

    print(f"[task_vectors] Composing {len(task_vectors)} task vector(s) ...")
    with torch.no_grad():
        for key in merged_sd:
            for tv, coef in zip(task_vectors, scaling_coefs):
                if key in tv:
                    merged_sd[key] = merged_sd[key].float() + coef * tv[key].float()
            merged_sd[key] = merged_sd[key].to(torch.bfloat16)

    merged_model.load_state_dict(merged_sd)
    del merged_sd

    out_path = os.path.abspath(out_path)
    os.makedirs(out_path, exist_ok=True)
    print(f"[task_vectors] Saving merged model → {out_path}")
    merged_model.save_pretrained(out_path, safe_serialization=True)

    processor = AutoProcessor.from_pretrained(pretrained_id, trust_remote_code=True)
    processor.save_pretrained(out_path)

    del merged_model
    gc.collect()
    torch.cuda.empty_cache()

    print("[task_vectors] Merge complete.")
    return out_path
