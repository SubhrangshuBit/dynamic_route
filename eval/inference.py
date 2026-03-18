#!/usr/bin/env python
# coding=utf-8
"""
Run model inference on user-defined prompts specified in code (no dataset).

Uses the same model loading and LoRA resolution as eval_naccqa.py.
Define PROMPTS below; each is a chat conversation [system, user] with
user content as text and/or video URLs (file:// paths for MRI videos).
"""

import os
import sys

import torch
from vllm import LLM, SamplingParams
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

from utils.utils import load_config


# =============================================================================
# Define your prompts here (edit this section)
# =============================================================================

# Each prompt is a list of {"role": "system"|"user", "content": ...}.
# For "user", content can be:
#   - A string (text only)
#   - A list of {"type": "text", "text": "..."} and/or {"type": "video_url", "video_url": {"url": "file:///path/to/video.mp4"}}
PROMPTS = [
    [
        {"role": "system", "content": "You are an expert neuroradiologist."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    # "We have a 75-year-old male with cognitive decline.\n\n"
                    "Question: What type of MRI scan is this?\n"
                    "(A) Brain\n"
                    "(B) Spine\n"
                    "(C) Abdomen"
                )},
                {"type": "video_url", "video_url": {"url": "file:///projectnb/vkolagrp/sbit/dynamic_route/vllm_cache/Infer/sample0_vol0.mp4"}},
            ],
        },
    ],
    # Add more prompts as needed. Example with video:
    # [
    #     {"role": "system", "content": SYSTEM_PROMPT_QA + "\n\n" + prompts_list["Multiple Choice QA"]},
    #     {
    #         "role": "user",
    #         "content": [
    #             {"type": "text", "text": "Clinical context: ...\n\nQuestion: ..."},
    #             {"type": "video_url", "video_url": {"url": "file:///path/to/mri_video.mp4"}},
    #         ],
    #     },
    # ],
]


# =============================================================================
# Model loading (shared with eval_naccqa)
# =============================================================================

def _resolve_lora_to_merged_path(model_name_or_path, config):
    """Resolve LoRA adapter(s) to merged checkpoint path. See eval_naccqa.py."""
    if isinstance(model_name_or_path, (list, tuple)):
        adapter_paths = [os.path.abspath(os.path.expanduser(p)) for p in model_name_or_path]
    else:
        adapter_paths = [os.path.abspath(os.path.expanduser(model_name_or_path))]

    first_path = adapter_paths[0]
    first_adapter_config = os.path.join(first_path, "adapter_config.json")
    if not os.path.isdir(first_path) or not os.path.isfile(first_adapter_config):
        return model_name_or_path

    import json
    with open(first_adapter_config, encoding="utf-8") as f:
        adapter_cfg = json.load(f)

    base_model_id = config.get("model_id") or adapter_cfg.get("base_model_name_or_path")
    if not base_model_id:
        return model_name_or_path

    combination_type = config.get("lora_merge_combination_type", "ties")
    density = config.get("lora_merge_density", 0.2)
    weights = config.get("lora_merge_weights")

    if len(adapter_paths) == 1 and not isinstance(model_name_or_path, (list, tuple)):
        merged_dir = first_path.rstrip(os.sep) + "-merged"
    else:
        merged_dir = first_path.rstrip(os.sep) + f"-merged-{combination_type}"

    if os.path.isdir(merged_dir) and os.path.isfile(os.path.join(merged_dir, "config.json")):
        return merged_dir

    print(f"Merging LoRA adapter(s) {adapter_paths} with base {base_model_id} -> {merged_dir}")
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    if len(adapter_paths) == 1 and not isinstance(model_name_or_path, (list, tuple)):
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
        merged_adapter_name = combination_type
        peft_model.add_weighted_adapter(
            adapter_names, weights, merged_adapter_name,
            combination_type=combination_type, density=density,
        )
        peft_model.set_adapter(merged_adapter_name)
        merged_adapter_dir = first_path.rstrip(os.sep) + f"-adapter-{merged_adapter_name}"
        peft_model.save_pretrained(merged_adapter_dir)

    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(merged_dir)
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    processor.save_pretrained(merged_dir)
    del base_model, peft_model, merged_model
    torch.cuda.empty_cache()
    return merged_dir


def _get_model_limits(model_name):
    if "medgemma" in model_name:
        return 131072, 8192
    if "Qwen" in model_name:
        return 262144, 8192
    return 32768, 1024


# =============================================================================
# Main
# =============================================================================

def main():
    config_path = "config.yml"
    config = load_config(config_path) if os.path.isfile(config_path) else {}

    model_name = config.get("model_id", "Qwen/Qwen3-VL-8B-Instruct")
    use_lora = config.get("use_lora", False)
    lora_cfg = config.get("lora_path")
    if lora_cfg is not None:
        dataset_name = config.get("dataset_name", "Hemorrhage")
        lora_path = [p.format(dataset_name=dataset_name) for p in lora_cfg] if isinstance(lora_cfg, (list, tuple)) else lora_cfg.format(dataset_name=dataset_name)
    else:
        lora_path = None

    if use_lora and lora_path:
        model_path = _resolve_lora_to_merged_path(lora_path, config)
    else:
        model_path = model_name

    max_model_len, max_tokens = _get_model_limits(model_name)
    num_gpus = max(1, torch.cuda.device_count())

    # video_folder = config.get("video_folder", "./vllm_cache").format(dataset_name=config.get("dataset_name", "Hemorrhage"))
    video_folder = "./vllm_cache/Infer"
    video_folder = os.path.abspath(os.path.expanduser(video_folder))
    os.makedirs(video_folder, exist_ok=True)

    print(f"Loading model: {model_path}")
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        max_model_len=max_model_len,
        tensor_parallel_size=num_gpus,
        allowed_local_media_path=video_folder,
        mm_processor_kwargs={"min_pixels": 28 * 28, "max_pixels": 128000 * 28 * 28, "fps": 1},
        mm_processor_cache_gb=128,
        gpu_memory_utilization=0.95,
    )

    sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=max_tokens)
    outputs = llm.chat(
        PROMPTS,
        sampling_params,
        chat_template_content_format="qwen",
        use_tqdm=False,
    )

    print("\n" + "=" * 80)
    print("INFERENCE RESULTS")
    print("=" * 80)
    for i, (prompt, out) in enumerate(zip(PROMPTS, outputs)):
        text = out.outputs[0].text
        print(f"\n--- Prompt {i + 1} ---")
        print(f"Response: {text.strip()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
