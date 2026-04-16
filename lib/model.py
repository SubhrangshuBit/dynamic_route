# coding=utf-8
"""Vision-language model loading with optional LoRA and vision component unfreezing."""

import random
import warnings

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from utils.io import print_lora_eval_config


# =============================================================================
# Suppress noisy library warnings
# =============================================================================

def _setup_warnings():
    warnings.filterwarnings("ignore", message=".*torchcodec.*")
    warnings.filterwarnings("ignore", message=".*torchvision.*")
    warnings.filterwarnings("ignore", message=".*TorchCodec.*")
    warnings.filterwarnings("ignore", message=".*torch_dtype.*")
    warnings.filterwarnings("ignore", message=".*TRANSFORMERS_CACHE.*")
    warnings.filterwarnings("ignore", message=".*use_cache.*")
    warnings.filterwarnings("ignore", message=".*video decoding.*")
    warnings.filterwarnings("ignore", message=".*deprecated.*video.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="transformers.video_processing_utils")
    warnings.filterwarnings("ignore", category=UserWarning, module="transformers.video_utils")
    warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.utils.checkpoint")
    warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
    warnings.filterwarnings("ignore", category=DeprecationWarning)


_setup_warnings()


# =============================================================================
# LoRA target module resolution
# =============================================================================

def _expand_lora_targets(model, patterns: list) -> list:
    """
    Resolve target module patterns against the model's named modules.

    Patterns containing '*' are treated as glob wildcards where '*' matches
    exactly one dot-separated path segment (e.g. "visual.blocks.*.attn.qkv"
    expands to "visual.blocks.0.attn.qkv", "visual.blocks.1.attn.qkv", ...).
    Concrete names without '*' are passed through unchanged.

    Returns a deduplicated list of module name suffixes ready for LoraConfig.
    """
    import re

    all_names = [name for name, _ in model.named_modules() if name]
    resolved = []

    for pattern in patterns:
        if '*' not in pattern:
            resolved.append(pattern)
            continue

        # '*' → match any single non-dot segment; anchor to name boundary
        regex_body = re.escape(pattern).replace(r'\*', '[^.]+')
        regex = re.compile(r'(?:(?<=\.)|^)' + regex_body + r'$')

        matched = [name for name in all_names if regex.search(name)]
        if matched:
            resolved.extend(matched)
        else:
            print(f"[LoRA] WARNING: no modules matched pattern '{pattern}' — keeping as-is")
            resolved.append(pattern)

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for name in resolved:
        if name not in seen:
            seen.add(name)
            deduped.append(name)

    print(f"[LoRA] Resolved {len(deduped)} target modules from {len(patterns)} patterns")
    return deduped


# =============================================================================
# Top-k layer selection
# =============================================================================

_TOP_K_ALGORITHMS = ("all", "random")


def _select_top_k_modules(modules: list, top_k: int | None, algo: str, seed: int) -> list:
    """
    Select up to *top_k* target modules from *modules* using *algo*.

    Args:
        modules: Fully-resolved list of module name strings.
        top_k:   Maximum number of modules to keep.  ``None`` (or a value
                 >= len(modules)) means keep all.
        algo:    Selection algorithm.  One of:
                   ``"all"``    - return all modules unchanged (default).
                   ``"random"`` - draw *top_k* modules without replacement,
                                  using a fixed seed for reproducibility.

    Returns:
        A (possibly shorter) deduplicated list of module names.
    """
    if algo not in _TOP_K_ALGORITHMS:
        raise ValueError(
            f"[LoRA] Unknown top_k_algo '{algo}'. "
            f"Valid options: {_TOP_K_ALGORITHMS}"
        )

    if algo == "all" or top_k is None or top_k >= len(modules):
        if algo != "all" and top_k is not None:
            print(
                f"[LoRA] top_k={top_k} >= total modules ({len(modules)}); "
                "keeping all."
            )
        return modules

    if algo == "random":
        selected = random.Random(seed).sample(modules, top_k)
        # Preserve the original relative ordering for determinism in printing.
        order = {m: i for i, m in enumerate(modules)}
        selected = sorted(selected, key=lambda m: order[m])
        print(f"[LoRA] top_k={top_k}, algo=random → selected {len(selected)} modules")
        return selected

    # Unreachable given the guard above, but keeps the function explicit.
    return modules


# =============================================================================
# Parameter freezing helpers
# =============================================================================

def freeze_all(model):
    """Freeze all model parameters."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_vision(model):
    """Unfreeze the visual encoder (model.visual), if present."""
    if hasattr(model, "visual"):
        for p in model.visual.parameters():
            p.requires_grad = True


def unfreeze_vision_merger(model):
    """Unfreeze the vision-to-language projection module, if present."""
    for name in ["multi_modal_projector", "vision_merger", "vision_proj", "visual_proj"]:
        module = getattr(model, name, None)
        if module is not None:
            for p in module.parameters():
                p.requires_grad = True
            print(f"[model] Unfroze vision merger: {name}")
            break


# =============================================================================
# Model loading
# =============================================================================

def load_model(config: dict):
    """
    Load a vision-language model and processor from config.

    Supports optional LoRA (PEFT), and selective unfreezing of vision components.

    Args:
        config: Dict with keys:
            model_id, train_max_len, hf_read_token (opt), device_map (opt),
            use_lora (opt), lora_r, lora_alpha, lora_dropout, lora_target_modules,
            train_vision_encoder (opt), train_vision_merger (opt).

    Returns:
        (model, processor)
    """
    model_id = config["model_id"]
    train_max_len = config["train_max_len"]
    hf_read_token = config.get("hf_read_token")
    device_map = config.get("device_map", None)

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        token=hf_read_token,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        ignore_mismatched_sizes=True,
        attn_implementation="flash_attention_2",
    )
    processor = AutoProcessor.from_pretrained(model_id, token=hf_read_token)

    if config.get("use_lora", False):
        import deepspeed
        from peft import LoraConfig, get_peft_model

        raw_targets = config.get("lora_target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"])
        target_modules = _expand_lora_targets(model, raw_targets)
        target_modules = _select_top_k_modules(
            target_modules,
            top_k=config.get("lora_top_k", None),
            algo=config.get("lora_top_k_algo", "all"),
            seed=config.get("seed", 42)
        )

        print_lora_eval_config(config, target_modules)

        peft_kwargs = dict(
            r=config.get("lora_r", 8),
            lora_alpha=config.get("lora_alpha", 16),
            lora_dropout=config.get("lora_dropout", 0.05),
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        # Per-layer rank/alpha overrides (PEFT ≥ 0.7): e.g. give LM layers a
        # higher rank than vision encoder layers without separate configs.
        if config.get("lora_rank_pattern"):
            peft_kwargs["rank_pattern"] = config["lora_rank_pattern"]
        if config.get("lora_alpha_pattern"):
            peft_kwargs["alpha_pattern"] = config["lora_alpha_pattern"]

        peft_config = LoraConfig(**peft_kwargs)
        with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
            model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    if config.get("train_vision_encoder", False):
        unfreeze_vision(model)
    if config.get("train_vision_merger", False):
        unfreeze_vision_merger(model)

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"Trainable parameters: {len(trainable)}\n{'=' * 50}")

    processor.model_max_length = train_max_len
    processor.padding_side = "right"
    for cfg in [model.config, getattr(model, "generation_config", None)]:
        if cfg is not None:
            cfg.pad_token_id = processor.tokenizer.pad_token_id
            cfg.eos_token_id = processor.tokenizer.eos_token_id
            cfg.bos_token_id = processor.tokenizer.bos_token_id

    return model, processor
