#!/usr/bin/env python
# coding=utf-8
"""
NACC-style radiology QA evaluation with vLLM.

Loads a RadiologyDataset, builds multimodal prompts (clinical context + MRI
videos per modality), runs vLLM chat inference, extracts multiple-choice
answers, and computes accuracy / precision / recall / F1. Results are saved
per batch and aggregated to a single JSON.
"""

import argparse
import os
import json
import shutil
import sys
import warnings
from datetime import datetime
from logging import DEBUG, INFO, basicConfig

import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from vllm import LLM, SamplingParams
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

from lib.data_manager import RadiologyDataset
from lib.prompt_file import SYSTEM_PROMPT_QA, prompts_list
from utils.utils import (
    CustomStream,
    extract_answer,
    images_to_video,
    load_config,
    pretty_print_qa,
    select_slices,
)


# =============================================================================
# Prompt building
# =============================================================================

def build_prompts_for_batch(batch, start_idx, args, video_folder, video_cache):
    """
    Build vLLM chat prompts and write temporary videos for one batch of samples.

    Each prompt is [system, user] with user content = clinical context +
    modality list + per-modality video placeholders (file:// URLs) + question.
    Videos are written under video_folder / {start_idx + sample_id}.

    Args:
        batch: List of sample dicts from RadiologyDataset (id, clinical_context,
            full_modality_images, qa, ...).
        start_idx: Starting index in the full dataset (for paths and logging).
        args: Object with max_num_slices, image_size, temporal_merge_size (optional).
        video_folder: Base directory for temporary video files.

    Returns:
        (prompts, batch_video_dirs): List of chat prompts (list of role/content dicts)
        and set of temporary video directories to remove later.
    """
    batch_video_paths = set()
    batch_video_dirs = set()
    prompts = []

    for sample_id, sample in enumerate(batch):
        global_idx = start_idx + sample_id
        system_prompt = SYSTEM_PROMPT_QA + "\n\n" + prompts_list["Multiple Choice QA"]
        conversation = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": []},
        ]

        image_keys = list(sample["full_modality_images"].keys())
        modalities_str = ", ".join(image_keys)
        content = [
            {
                "type": "text",
                "text": (
                    f"{sample['clinical_context'].strip()}\n"
                    f"MRI Study:\n"
                    f"- Imaging sequences: {modalities_str}.\n"
                ),
            },
        ]

        num_slice = args.max_num_slices
        if len(image_keys) > 10:
            num_slice = args.max_num_slices // 2
        if args.max_num_slices == 1:
            num_slice = 1

        modality_keys, volumes_per_modality = select_slices(sample=sample, num_slice=num_slice)
        for modality_name, volumes in zip(modality_keys, volumes_per_modality):
            content.append({"type": "text", "text": f"\nSequence: {modality_name}\n"})
            for vol_idx, volume_slices in enumerate(volumes):
                if isinstance(volume_slices, list) and volume_slices and isinstance(volume_slices[0], list):
                    volume_slices = [frame for volume in volume_slices for frame in volume]
                if not volume_slices:
                    continue
                content.append({"type": "text", "text": f"Volume {vol_idx + 1} ({modality_name}):\n"})

                cache_key = f"{sample['id']}_{modality_name}_{vol_idx}"
                video_file = video_cache.get(cache_key)
                if video_file is None:
                    video_file = images_to_video(
                        images=volume_slices,
                        image_size=args.img_size,
                        video_folder=video_folder + f"/{sample['id']}",
                        modality_key=modality_name,
                        fps=1,
                    )
                    if video_file:
                        video_file = os.path.abspath(video_file)
                        video_cache[cache_key] = video_file

                if video_file:
                    batch_video_paths.add(video_file)
                    batch_video_dirs.add(os.path.dirname(video_file))
                    content.append({"type": "video_url", "video_url": {"url": f"file://{video_file}"}})
        content.append({"type": "text", "text": f"\nQuestion: {sample['qa']['Question']}\n"})
        conversation[1]["content"] = content
        prompts.append(conversation)

    return prompts, batch_video_dirs


def print_prompt_inspection(prompts, max_preview=1):
    """
    Print structure and a short preview of the first few prompts (for debugging).

    Args:
        prompts: List of chat prompts (list of {role, content}).
        max_preview: Number of prompts to inspect in detail.
    """
    print("\n" + "=" * 80)
    print("PROMPT INSPECTION")
    print("=" * 80)
    for idx, prompt in enumerate(prompts[:max_preview]):
        print(f"\n--- Prompt {idx} ---")
        print(f"Type: {type(prompt)}")
        print(f"Structure: {json.dumps(prompt, indent=2, default=str)}")
        for msg in prompt:
            content = msg.get("content", None)
            if isinstance(content, str):
                print("Content is STRING (1 item)")
                continue
            if not isinstance(content, list):
                print(f"Unknown content type: {type(content)}")
                continue
            print(f"Number of content items: {len(content)}")
            for i, item in enumerate(content):
                if not isinstance(item, dict):
                    continue
                ctype = item.get("type", "unknown")
                if ctype == "text":
                    text = item.get("text", "")
                    print(f"  [{i}] text: {text.replace(chr(10), ' ')[:80]}...")
                elif ctype == "video_url":
                    url = (item.get("video_url") or {}).get("url", "")
                    print(f"  [{i}] video_url: {url}")
    print("=" * 80 + "\n")


# =============================================================================
# Inference and metrics
# =============================================================================

def _resolve_lora_to_merged_path(model_name_or_path, config):
    """
    If model_name_or_path is a PEFT/LoRA checkpoint, merge with base model and
    return path to merged checkpoint. Otherwise return the input as-is.
    """
    path = os.path.abspath(os.path.expanduser(model_name_or_path))
    adapter_config = os.path.join(path, "adapter_config.json")
    if not os.path.isdir(path) or not os.path.isfile(adapter_config):
        return model_name_or_path

    with open(adapter_config, encoding="utf-8") as f:
        adapter_cfg = json.load(f)
    base_model_id = config.get("model_id") or adapter_cfg.get("base_model_name_or_path")
    if not base_model_id:
        return model_name_or_path

    merged_dir = path.rstrip(os.sep) + "-merged"
    if os.path.isdir(merged_dir) and os.path.isfile(os.path.join(merged_dir, "config.json")):
        return merged_dir

    print(f"Merging LoRA adapter {path} with base {base_model_id} -> {merged_dir}")
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, path)
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(merged_dir)
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    processor.save_pretrained(merged_dir)
    del base_model, peft_model, merged_model
    torch.cuda.empty_cache()
    return merged_dir

def run_batch_inference(llm, prompts, sampling_params):
    """
    Run vLLM chat completion on a list of prompts.

    Args:
        llm: vLLM LLM instance.
        prompts: List of chat conversations (list of role/content).
        sampling_params: SamplingParams (temperature, max_tokens, etc.).

    Returns:
        List of response objects (each with .outputs[0].text).
    """
    return llm.chat(
        prompts,
        sampling_params,
        chat_template_content_format="qwen",
        use_tqdm=True,
    )


def compute_metrics(ground_truths, predictions):
    """
    Compute classification metrics (accuracy, macro precision/recall/F1).

    Args:
        ground_truths: List of gold labels (e.g. "A", "B", "C").
        predictions: List of predicted labels (same length).

    Returns:
        Dict with keys accuracy, precision, recall, f1 (float).
    """
    return {
        "accuracy": accuracy_score(ground_truths, predictions),
        "precision": precision_score(ground_truths, predictions, average="macro", zero_division=0),
        "recall": recall_score(ground_truths, predictions, average="macro", zero_division=0),
        "f1": f1_score(ground_truths, predictions, average="macro", zero_division=0),
    }


def save_batch_results(results, save_dir, start_idx, end_idx):
    """Write one JSON file for the batch (results list). Returns path."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"results_{start_idx}_{end_idx}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    return path


def save_all_results(all_results, save_dir):
    """Write aggregated all_results.json. Returns path."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "all_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=4)
    return path


def cleanup_video_dirs(dirs):
    """Remove temporary video directories. Logs warnings on failure."""
    for dpath in dirs:
        try:
            if os.path.exists(dpath):
                shutil.rmtree(dpath)
        except OSError as e:
            warnings.warn(f"Failed to remove temporary video directory {dpath}: {e}")


# =============================================================================
# Main evaluation loop
# =============================================================================

def main(args, dataset, llm, video_folder):
    """
    Run evaluation over the full dataset in batches: build prompts, run vLLM,
    extract answers, compute metrics, and save results.

    Args:
        args: Parsed args (model_name, dataset_name, max_num_slices, etc.).
        dataset: RadiologyDataset instance.
        llm: vLLM LLM instance.
        video_folder: Base path for temporary video files.
    """
    predictions = []
    ground_truths = []
    all_results = []
    batch_size = 128
    num_samples = len(dataset)
    all_batch_video_dirs = set()
    
    if args.use_lora:
        save_dir = os.path.join(
            args.result_dir, 
            args.model_name.split("/")[-1] + f"_lora={args.use_lora}", 
            args.lora_path.split("/")[-1].replace("-", "_")
        )
    else:
        save_dir = os.path.join(args.result_dir, args.model_name.split("/")[-1] + f"_lora={args.use_lora}")


    # Cache videos per (id, modality, volume) so repeated questions on the same
    # NACCID reuse the same MRI videos instead of rewriting them.
    video_cache = {}

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = []
        for idx in range(start_idx, end_idx):
            sample = dataset[idx]
            if sample is not None:
                batch.append(sample)

        if not batch:
            continue

        prompts, batch_video_dirs = build_prompts_for_batch(batch, start_idx, args, video_folder, video_cache)
        all_batch_video_dirs.update(batch_video_dirs)
        print_prompt_inspection(prompts)

        sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=args.max_tokens)
        outputs = run_batch_inference(llm, prompts, sampling_params)

        batch_predictions = []
        batch_ground_truths = []
        results = []
        for idx, (response, sample) in enumerate(zip(outputs, batch)):
            response_text = response.outputs[0].text
            prediction = extract_answer(completion=response_text, option_range="a-cA-C")
            if prediction is None:
                prediction = "unknown"
            pretty_print_qa(
                prompt_text=json.dumps(prompts[idx], indent=2, default=str) if prompts else "",
                model_output=response_text,
                prediction=prediction,
                header=f"Sample {sample['id']}",
            )
            predictions.append(prediction)
            batch_predictions.append(prediction)
            ground_truths.append(sample["qa"]["Answer"])
            batch_ground_truths.append(sample["qa"]["Answer"])
            results.append({
                "id": sample["id"],
                "clinical_context": sample["clinical_context"],
                "full_modality_images": list(sample["full_modality_images"].keys()),
                "source": sample["qa"].get("Source Variable"),
                "question type id": sample["qa"].get("Question Type ID"),
                "question": sample["qa"]["Question"],
                "answer": sample["qa"]["Answer"],
                "response": response_text,
                "prediction": prediction,
            })
            all_results.append(results[-1])

        batch_metrics = compute_metrics(batch_ground_truths, batch_predictions)
        print(f"BATCH Accuracy:  {batch_metrics['accuracy']:.4f}")
        print(f"BATCH Precision: {batch_metrics['precision']:.4f}")
        print(f"BATCH Recall:    {batch_metrics['recall']:.4f}")
        print(f"BATCH F1-score:  {batch_metrics['f1']:.4f}")
        print("-" * 100 + "\n")

        path = save_batch_results(results, save_dir, start_idx, end_idx)
        print(f"Saved batch output: {path}")

    final_metrics = compute_metrics(ground_truths, predictions)
    print(f"FINAL Accuracy:  {final_metrics['accuracy']:.4f}")
    print(f"FINAL Precision: {final_metrics['precision']:.4f}")
    print(f"FINAL Recall:    {final_metrics['recall']:.4f}")
    print(f"FINAL F1-score:  {final_metrics['f1']:.4f}")
    path = save_all_results(all_results, save_dir)
    print(f"Saved all results: {path}")
    cleanup_video_dirs(all_batch_video_dirs)


# =============================================================================
# Entrypoint
# =============================================================================

def _get_model_limits(model_name):
    """Return (max_model_len, max_tokens) for known model families."""
    if "medgemma" in model_name:
        return 131072, 8192
    if "Qwen" in model_name:
        return 262144, 8192
    return 32768, 1024


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multimodal NACC QA evaluation with vLLM.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yml")
    # Model configuration
    parser.add_argument("--model_name", type=str, default=None, help="Model or checkpoint path")
    parser.add_argument("--use_lora", type=bool, default=False, help="Use LoRA")
    parser.add_argument("--lora_path", type=str, default=None, help="LoRA checkpoint path")

    # Dataset configuration
    parser.add_argument("--dataset_name", type=str, default=None, help="Dataset name override")
    parser.add_argument("--dataset_path", type=str, default=None, help="Path to NACC JSON dataset")
    parser.add_argument("--max_num_slices", type=int, default=256, help="Max slices per modality")
    parser.add_argument("--img_size", type=int, default=128, help="Image size")
    
    # Saving path
    parser.add_argument("--logs_save_dir", type=str, default=None, help="Logs directory")
    parser.add_argument("--result_dir", type=str, default=None, help="Result directory")
    parser.add_argument("--save_dir", type=str, default=None, help="Checkpoint directory")
    parser.add_argument("--video_folder", type=str, default=None, help="Temporary video directory")
    
    args = parser.parse_args()

    config_path = "config.yml"
    config = load_config(config_path) if os.path.isfile(config_path) else {}

    args.model_name = args.model_name or config.get("model_id", "Qwen/Qwen3-VL-8B-Instruct")
    args.use_lora = args.use_lora or config.get("use_lora", False)
    args.save_dir = args.save_dir or config.get("save_dir").format(dataset_name=config.get("dataset_name"))
    args.lora_path = args.lora_path or config.get("lora_path").format(dataset_name=config.get("dataset_name"))

    args.dataset_name = args.dataset_name or config.get("dataset_name", "Hemorrhage")
    args.dataset_path = args.dataset_path or config.get("eval_dataset_path") or "dataset/naccqa/NACC_conversationsQAs.json"
    args.img_size = args.img_size or config.get("img_size", 128)
    
    # Logs
    args.logs_save_dir = args.logs_save_dir or config.get("logs_save_dir").format(dataset_name=config.get("dataset_name"))
    os.makedirs(args.logs_save_dir, exist_ok=True)
    # Results
    args.result_dir = args.result_dir or config.get("result_dir").format(dataset_name=config.get("dataset_name"))
    os.makedirs(args.result_dir, exist_ok=True)
    # vLLM cache videos
    video_folder = args.video_folder or config.get("video_folder").format(dataset_name=config.get("dataset_name"))
    video_folder = os.path.join(
        video_folder, 
        args.model_name.split("/")[-1] + f"_lora={args.use_lora}",
        args.lora_path.split("/")[-1].replace("-", "_") if args.use_lora else "",
    )
    video_folder = os.path.abspath(os.path.expanduser(video_folder))
    os.makedirs(video_folder, exist_ok=True)
    args.video_folder = video_folder

    time = datetime.now()
    log_dir = os.path.join(args.logs_save_dir + "eval", time.strftime("%Y-%m-%d"))
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, time.strftime("%H-%M-%S.log.txt"))
    basicConfig(filename=log_path, level=INFO, format="%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sys.stdout = CustomStream(log_path, sys.stdout)

    print(f"Config: {config_path} \nModel: {args.model_name} \nDataset: {args.dataset_name} \nMax slices: {args.max_num_slices}")
    if args.use_lora:
        print(f"LoRA: {args.use_lora} \nLoRA path: {args.lora_path} \nVideo folder: {args.video_folder}")
    
    num_gpus = torch.cuda.device_count()
    print(f"GPUs: {num_gpus}")
    if num_gpus > 0:
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("No GPU detected.")

    if args.use_lora:
        model_path = _resolve_lora_to_merged_path(args.lora_path, config)
    else:
        model_path = args.model_name
    max_model_len, max_tokens = _get_model_limits(args.model_name)
    args.max_tokens = max_tokens
    sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=max_tokens)

    basicConfig(level=DEBUG)
    os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"

    # Load the model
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
    dataset = RadiologyDataset(file_path=args.dataset_path)
    main(args, dataset, llm, video_folder)
    sys.stdout = sys.__stdout__
