#!/usr/bin/env python
# coding=utf-8
"""
Run model inference on user-defined prompts (no dataset required).

Edit PROMPTS below with your own conversations. Each entry is a list of
{"role": "system"|"user", "content": ...} messages. User content can include
text and video_url items for MRI video input.
"""

import os

import torch
from vllm import LLM, SamplingParams

from utils.io import load_config
from utils.lora import resolve_lora_to_merged_path, _get_model_limits


# =============================================================================
# Define your prompts here
# =============================================================================

PROMPTS = [
    [
        {"role": "system", "content": "You are an expert neuroradiologist."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    "Question: What type of MRI scan is this?\n"
                    "(A) Brain\n"
                    "(B) Spine\n"
                    "(C) Abdomen"
                )},
                {"type": "video_url", "video_url": {"url": "file:///path/to/your/mri_video.mp4"}},
            ],
        },
    ],
]


# =============================================================================
# Main
# =============================================================================

def main():
    config = load_config("config.yml") if os.path.isfile("config.yml") else {}

    model_name = config.get("model_id", "Qwen/Qwen3-VL-8B-Instruct")
    use_lora   = config.get("use_lora", False)
    lora_cfg   = config.get("lora_path")

    lora_path = None
    if lora_cfg is not None:
        dataset_name = config.get("dataset_name", "Hemorrhage")
        lora_path = (
            [p.format(dataset_name=dataset_name) for p in lora_cfg]
            if isinstance(lora_cfg, (list, tuple))
            else lora_cfg.format(dataset_name=dataset_name)
        )

    model_path = resolve_lora_to_merged_path(lora_path, config) if (use_lora and lora_path) else model_name

    max_model_len, max_tokens = _get_model_limits(model_name)
    num_gpus = max(1, torch.cuda.device_count())

    video_folder = os.path.abspath("./vllm_cache/Infer")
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

    outputs = llm.chat(
        PROMPTS,
        SamplingParams(temperature=0, top_p=1, max_tokens=max_tokens),
        chat_template_content_format="qwen",
        use_tqdm=False,
    )

    print(f"\n{'=' * 80}\nINFERENCE RESULTS\n{'=' * 80}")
    for i, (prompt, out) in enumerate(zip(PROMPTS, outputs)):
        print(f"\n--- Prompt {i + 1} ---\nResponse: {out.outputs[0].text.strip()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
