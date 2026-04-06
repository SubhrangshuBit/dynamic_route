# coding=utf-8
"""LoRA adapter merging and model sequence-limit helpers."""

import os
import json

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def _get_model_limits(model_name):
    """Return (max_model_len, max_tokens) for known model families."""
    if "medgemma" in model_name:
        return 131072, 8192
    if "Qwen" in model_name:
        return 32768, 1024
    return 32768, 1024


def resolve_lora_to_merged_path(model_name_or_path, config):
    """
    Resolve one or more LoRA adapters to a merged checkpoint path.

    - Single adapter: merge with base model, save to <adapter_path>-merged.
    - Multiple adapters: merge using PEFT add_weighted_adapter (TIES / DARE-TIES),
      save to <adapter_path>-merged-<combination_type>.
    - Non-adapter path: returned as-is.

    Reuses an existing merged checkpoint if <merged_dir>/config.json exists.

    Args:
        model_name_or_path: Single adapter path (str) or list of adapter paths.
        config: Dict with model_id, optional lora_merge_combination_type,
                lora_merge_density, lora_merge_weights.

    Returns:
        Path to merged checkpoint (str), or original input if not a LoRA adapter.
    """
    if isinstance(model_name_or_path, (list, tuple)):
        adapter_paths = [os.path.abspath(os.path.expanduser(p)) for p in model_name_or_path]
    else:
        adapter_paths = [os.path.abspath(os.path.expanduser(model_name_or_path))]

    first_path = adapter_paths[0]
    first_adapter_config = os.path.join(first_path, "adapter_config.json")
    if not os.path.isdir(first_path) or not os.path.isfile(first_adapter_config):
        return model_name_or_path

    with open(first_adapter_config, encoding="utf-8") as f:
        adapter_cfg = json.load(f)

    base_model_id = config.get("model_id") or adapter_cfg.get("base_model_name_or_path")
    if not base_model_id:
        return model_name_or_path

    combination_type = config.get("lora_merge_combination_type", "ties")
    density = config.get("lora_merge_density", 0.2)
    weights = config.get("lora_merge_weights")

    is_single = len(adapter_paths) == 1 and not isinstance(model_name_or_path, (list, tuple))
    merged_dir = (
        first_path.rstrip(os.sep) + "-merged"
        if is_single
        else first_path.rstrip(os.sep) + f"-merged-{combination_type}"
    )

    if os.path.isdir(merged_dir) and os.path.isfile(os.path.join(merged_dir, "config.json")):
        return merged_dir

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

        merged_adapter_name = combination_type
        peft_model.add_weighted_adapter(
            adapter_names, weights, merged_adapter_name,
            combination_type=combination_type, density=density,
        )
        peft_model.set_adapter(merged_adapter_name)
        peft_model.save_pretrained(first_path.rstrip(os.sep) + f"-adapter-{merged_adapter_name}")

    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(merged_dir)
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    processor.save_pretrained(merged_dir)
    del base_model, peft_model, merged_model
    torch.cuda.empty_cache()
    return merged_dir
