# coding=utf-8
"""LoRA adapter helpers for merging (PEFT) and vLLM native LoRA inference."""

import os
import json
import torch
import numpy as np
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor

# ---------------------------------------------------------------------------
# vLLM checkpoint key remapping
# ---------------------------------------------------------------------------
# HF Trainer saves Qwen3.5 weights with key prefixes that don't match what
# vLLM's weight mapper expects. Order matters: most specific prefixes first.
_PREFIX_RULES = [
    ("model.language_model.visual.", "model.visual."),
    ("model.language_model.language_model.language_model.", "model.language_model."),
    ("model.language_model.language_model.", "model.language_model."),
    ("model.language_model.model.", "model.language_model."),
    ("language_model.language_model.", "model.language_model."),
    ("language_model.model.", "model.language_model."),
    ("model.language_model.lm_head.", "lm_head."),
    ("language_model.lm_head.", "lm_head."),
]


def _remap_vllm_key(key):
    for old, new in _PREFIX_RULES:
        if key.startswith(old):
            return new + key[len(old) :]
    if key.startswith("language_model.") and not key.startswith("language_model.lm_head."):
        return "model." + key
    if key.startswith("visual.") and not key.startswith("model.visual."):
        return "model." + key
    return key


def _remap_checkpoint_keys(merged_dir):
    """
    Rewrite model.safetensors in-place with vLLM-compatible key names.
    Handles both single-file and multi-shard safetensors checkpoints.
    """
    candidates = sorted(f for f in os.listdir(merged_dir) if f.endswith(".safetensors") and f.startswith("model"))
    if not candidates:
        return

    sd = {}
    for fn in candidates:
        sd.update(load_file(os.path.join(merged_dir, fn)))

    new_sd = {}
    n_remapped = 0
    for k, v in sd.items():
        nk = _remap_vllm_key(k)
        if nk != k:
            n_remapped += 1
        if nk in new_sd:
            raise ValueError(f"Key collision after remapping: '{k}' -> '{nk}'")
        new_sd[nk] = v

    if n_remapped == 0:
        return

    # Remove old shards and write a single remapped file
    for fn in candidates:
        os.remove(os.path.join(merged_dir, fn))
    save_file(new_sd, os.path.join(merged_dir, "model.safetensors"))
    print(f"Remapped {n_remapped}/{len(new_sd)} checkpoint keys for vLLM compatibility")


def _get_model_limits(model_name):
    """Return (max_model_len, max_tokens) for known model families."""
    if "medgemma" in model_name:
        return 131072, 8192
    if "Qwen" in model_name:
        return 32768, 1024
    return 32768, 1024


def _extract_lora_tag(adapter_path):
    """
    Extract a '{dataset_name}@{checkpoint_num}' tag from an adapter path.

    Expects paths of the form .../checkpoints/{experiment}/{dataset}/seed{N}/checkpoint-{K}
    or the K-fold layout .../{dataset}/fold{i}/checkpoint-souped (and .../fold_ensemble/...).
    Falls back to the last path component if the checkpoint pattern is not found.
    """
    parts = os.path.normpath(os.path.abspath(adapter_path)).split(os.sep)
    for i, part in enumerate(parts):
        if part.startswith("checkpoint-"):
            ckpt_num = part[len("checkpoint-") :]
            parent = parts[i - 1] if i > 0 else "unknown"
            # Immediate parent is seed{N} — step up to the dataset directory.
            if parent.startswith("seed") and parent[4:].isdigit() and i >= 2:
                dataset_name = parts[i - 2]
            # Immediate parent is a K-fold slot (fold0../fold_ensemble) — step up to the
            # dataset dir and keep the slot in the ckpt tag so each fold merges to its own
            # dir.  get_merged_path caches by tag; a slot-less tag would make later folds
            # reuse the first fold's merged model and collapse the per-fold variance.
            elif parent.startswith("fold") and i >= 2:
                dataset_name = parts[i - 2]
                ckpt_num = f"{parent}-{ckpt_num}"
            else:
                dataset_name = parent
            return f"{dataset_name}@{ckpt_num}"
    return os.path.basename(adapter_path.rstrip(os.sep))


def get_merged_path(lora_paths, config):
    """
    Compute (without merging) the directory where merged adapter(s) will be saved.

    Path scheme:
        save_folder/checkpoints/{experiment_name}/merged_{dataset1}@{ckpt1}_{dataset2}@{ckpt2}

    Args:
        lora_paths: Single adapter path (str) or list of adapter paths.
        config: Dict with at least 'experiment_name'.

    Returns:
        Absolute path (str) of the expected merged checkpoint directory.
    """
    if isinstance(lora_paths, str):
        lora_paths = [lora_paths]
    adapter_paths = [os.path.abspath(os.path.expanduser(p)) for p in lora_paths]

    experiment_name = config.get("experiment_name", "experiment")
    base_dir = os.path.abspath(os.path.join("save_folder", "checkpoints", experiment_name))
    tags = "_".join(_extract_lora_tag(p) for p in adapter_paths)
    tags = config.get("lora_merge_combination_type", "avg") + "_" + tags
    return os.path.join(base_dir, f"merged/{tags}")


def _normalize_task_vectors(peft_model, adapter_names):
    """
    Normalize each adapter's task vector ΔW = B @ A to a common per-layer
    Frobenius norm before merging.

    Motivation: two adapters can be perfectly orthogonal in direction yet have
    wildly different L2 norms.  When τ₁ + τ₂ + τ₃ is computed additively, the
    largest-norm adapter dominates; the others are effectively drowned out.
    Normalising to a shared per-layer target (the mean ‖ΔW‖_F across adapters)
    gives each expert an equal vote at every layer before the merge algorithm
    (TIES / DARE-TIES) runs its own sparsification.

    Only B is rescaled in-place (B_new = scale · B), so the rank-r structure
    is preserved and the merge algorithm can still sparsify A and B separately.

    Args:
        peft_model:    A PeftModel with all adapters already loaded.
        adapter_names: Ordered list of adapter name strings to normalise.
    """
    n_scaled = 0
    with torch.no_grad():
        for _, module in peft_model.named_modules():
            if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
                continue
            if not all(n in module.lora_A and n in module.lora_B for n in adapter_names):
                continue

            # ‖ΔW‖_F = ‖B @ A‖_F  for each adapter at this layer
            norms = {}
            for aname in adapter_names:
                A = module.lora_A[aname].weight  # (r, d_in)
                B = module.lora_B[aname].weight  # (d_out, r)
                norms[aname] = float((B @ A).norm().item())

            target = float(np.mean(list(norms.values())))
            if target < 1e-12:
                continue

            for aname in adapter_names:
                n = norms[aname]
                if n < 1e-12:
                    continue
                module.lora_B[aname].weight.mul_(target / n)
                n_scaled += 1

    print(
        f"[normalize_task_vectors] Rescaled B matrices in {n_scaled} "
        f"(module, adapter) pairs → all adapters share the same per-layer "
        f"‖ΔW‖_F before merging."
    )


def _apply_scope_lambda(peft_model, adapter_name, scope_lambda):
    """
    Scale the merged adapter's LoRA B matrices by a per-scope coefficient λ
    after add_weighted_adapter has created the combined adapter.

    Motivation: orthogonality analysis shows vision encoder blocks have
    cosine similarities < 0.005 (very safe to merge at full strength), while
    LM self-attention layers reach up to 0.027 (more directional interference).
    Applying λ_lm < 1.0 to LM layers damps the merged delta for those modules,
    reducing interference without removing the expert signal entirely.

    Scope is inferred from the module name:
        "visual" in name  →  "vis" scope  (vision encoder blocks)
        everything else   →  "lm"  scope  (language-model layers)

    Args:
        peft_model:    PeftModel with the merged adapter already set as active.
        adapter_name:  Name of the merged adapter (e.g. "dare_ties").
        scope_lambda:  Dict mapping scope key to λ scalar,
                       e.g. {"vis": 1.0, "lm": 0.7}.
    """
    vis_lambda = float(scope_lambda.get("vis", 1.0))
    lm_lambda = float(scope_lambda.get("lm", 1.0))

    if vis_lambda == 1.0 and lm_lambda == 1.0:
        return

    n_vis = n_lm = 0
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if not (hasattr(module, "lora_B") and adapter_name in module.lora_B):
                continue
            if "visual" in name:
                if vis_lambda != 1.0:
                    module.lora_B[adapter_name].weight.mul_(vis_lambda)
                n_vis += 1
            else:
                if lm_lambda != 1.0:
                    module.lora_B[adapter_name].weight.mul_(lm_lambda)
                n_lm += 1

    print(
        f"[scope_lambda] Applied λ_vis={vis_lambda} to {n_vis} vision modules, "
        f"λ_lm={lm_lambda} to {n_lm} LM modules."
    )


def resolve_lora_to_merged_path(lora_paths, config):
    """
    Merge one or more LoRA adapters into a single checkpoint and return its path.

    - Single adapter: merges with base model via merge_and_unload().
    - Multiple adapters: combines with PEFT add_weighted_adapter (TIES / DARE-TIES)
      then merges with base model.
    - Non-adapter path: returned as-is.

    Merged checkpoint is saved to:
        save_folder/checkpoints/{experiment_name}/merged_{dataset}@{ckpt}[_...]

    Reuses an existing checkpoint if <merged_dir>/config.json already exists.

    Args:
        lora_paths: Single adapter path (str) or list of adapter paths.
        config: Dict with model_id, experiment_name, and optional keys:
                lora_merge_combination_type, lora_merge_density, lora_merge_weights,
                lora_normalize_task_vectors (bool, default False),
                lora_scope_lambda (dict, e.g. {"vis": 1.0, "lm": 0.7}).

    Returns:
        Path to the merged checkpoint (str), or original input if not a LoRA adapter.
    """
    if isinstance(lora_paths, str):
        adapter_paths = [os.path.abspath(os.path.expanduser(lora_paths))]
        is_single = True
    else:
        adapter_paths = [os.path.abspath(os.path.expanduser(p)) for p in lora_paths]
        is_single = len(adapter_paths) == 1

    first_path = adapter_paths[0]
    first_adapter_config = os.path.join(first_path, "adapter_config.json")
    if not os.path.isdir(first_path) or not os.path.isfile(first_adapter_config):
        return lora_paths

    with open(first_adapter_config, encoding="utf-8") as f:
        adapter_cfg = json.load(f)

    base_model_id = config.get("model_id") or adapter_cfg.get("base_model_name_or_path")
    if not base_model_id:
        return lora_paths

    combination_type = config.get("lora_merge_combination_type", "ties")
    density = config.get("lora_merge_density", 0.2)
    weights = config.get("lora_merge_weights")

    merged_dir = get_merged_path(lora_paths, config)

    if os.path.isdir(merged_dir) and os.path.isfile(os.path.join(merged_dir, "config.json")):
        print(f"Reusing existing merged checkpoint: {merged_dir}")
        return merged_dir

    os.makedirs(merged_dir, exist_ok=True)
    print(f"Merging LoRA adapter(s) {adapter_paths} with base {base_model_id} -> {merged_dir}")

    base_model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    if is_single:
        peft_model = PeftModel.from_pretrained(base_model, first_path)
    else:
        peft_model = PeftModel.from_pretrained(base_model, adapter_paths[0], adapter_name="adapter_0")
        adapter_names = ["adapter_0"]
        for idx, apath in enumerate(adapter_paths[1:], start=1):
            name = f"adapter_{idx}"
            peft_model.load_adapter(apath, adapter_name=name)
            adapter_names.append(name)
        if weights is None:
            weights = [1.0] * len(adapter_names)
        elif len(weights) != len(adapter_names):
            raise ValueError("Length of lora_merge_weights must match number of adapters")

        # ── Optional: equalise per-layer ‖ΔW‖_F before merging ───────────────
        # Prevents a high-magnitude adapter from dominating the additive sum.
        if config.get("lora_normalize_task_vectors", False):
            _normalize_task_vectors(peft_model, adapter_names)

        merged_adapter_name = combination_type
        peft_model.add_weighted_adapter(
            adapter_names,
            weights,
            merged_adapter_name,
            combination_type=combination_type,
            density=density,
        )
        peft_model.set_adapter(merged_adapter_name)

        # ── Optional: per-scope lambda scaling after merging ──────────────────
        # Vision layers are very orthogonal (cos-sim < 0.005) → merge at full
        # strength.  LM layers show more interference (up to 0.027) → damp with
        # λ_lm < 1.0 to reduce destructive interference in those modules.
        scope_lambda = config.get("lora_scope_lambda")
        if scope_lambda:
            _apply_scope_lambda(peft_model, merged_adapter_name, scope_lambda)

    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(merged_dir)
    _remap_checkpoint_keys(merged_dir)
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    processor.save_pretrained(merged_dir)

    # Remove tokenizer_class if set to a backend-specific value (e.g. "TokenizersBackend")
    # that may not exist in inference environments (vLLM / other transformers builds).
    tok_cfg_path = os.path.join(merged_dir, "tokenizer_config.json")
    if os.path.isfile(tok_cfg_path):
        with open(tok_cfg_path, encoding="utf-8") as f:
            tok_cfg = json.load(f)
        if tok_cfg.pop("tokenizer_class", None) is not None:
            with open(tok_cfg_path, "w", encoding="utf-8") as f:
                json.dump(tok_cfg, f, indent=2, ensure_ascii=False)

    del base_model, peft_model, merged_model
    torch.cuda.empty_cache()
    print(f"Saved merged model: {merged_dir}")
    return merged_dir


def get_lora_request(lora_path):
    """
    Build a vLLM LoRARequest for a single LoRA adapter.

    Multiple adapters are not supported for native vLLM LoRA inference;
    pass a single adapter path (str).

    Args:
        lora_path: Path to the LoRA adapter directory (str or single-element list).

    Returns:
        LoRARequest, or None if lora_path is not a valid adapter directory.
    """
    from vllm.lora.request import LoRARequest

    if isinstance(lora_path, (list, tuple)):
        if len(lora_path) > 1:
            raise ValueError(
                "vLLM native LoRA inference supports only a single adapter. "
                "Got multiple paths: {}".format(lora_path)
            )
        lora_path = lora_path[0]

    lora_path = os.path.abspath(os.path.expanduser(lora_path))
    adapter_config_path = os.path.join(lora_path, "adapter_config.json")
    if not os.path.isdir(lora_path) or not os.path.isfile(adapter_config_path):
        raise ValueError(f"Cannot find LoRA path as defined...{lora_path}")

    adapter_name = os.path.basename(lora_path.rstrip(os.sep))
    return LoRARequest(adapter_name, 1, lora_path)
