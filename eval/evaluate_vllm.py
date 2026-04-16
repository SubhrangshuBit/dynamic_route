#!/usr/bin/env python
# coding=utf-8
"""
NACC-style radiology QA evaluation with vLLM.

Loads a RadiologyDataset, builds multimodal prompts (clinical context + MRI
videos per modality), runs vLLM chat inference, extracts answers, and computes
accuracy / precision / recall / F1. Results are saved per batch and aggregated.
"""

import os
import sys
import json
import shutil
import warnings
import argparse
from datetime import datetime
from logging import INFO, basicConfig

import torch
from huggingface_hub import login as hf_login
from vllm import LLM, SamplingParams

from lib.dataset import RadiologyDataset
from lib.prompts import SYSTEM_PROMPT_QA, prompts_list
from utils.io import load_config, CustomStream, pretty_print_qa, seed_everything, str2bool
from utils.video import images_to_video, select_slices
from utils.text import extract_answer, extract_answer_by_type
from utils.metrics import compute_metrics, compute_qa_metrics
from utils.lora import get_lora_request, _get_model_limits


# =============================================================================
# Prompt building
# =============================================================================

def build_prompts_for_batch(batch, start_idx, args, video_folder, video_cache):
    """
    Build vLLM chat prompts and write temporary videos for one batch of samples.

    Args:
        batch: List of sample dicts from RadiologyDataset.
        start_idx: Starting index in the full dataset.
        args: Object with max_num_slices, img_size, temporal_merge_size.
        video_folder: Base directory for temporary video files.
        video_cache: Dict caching (id, modality, vol_idx) -> video path.

    Returns:
        (prompts, batch_video_dirs): List of chat prompts and set of temp dirs.
    """
    batch_video_dirs = set()
    prompts = []

    for sample_id, sample in enumerate(batch):
        question_type = sample["qa"]["Question Type"]
        system_prompt = SYSTEM_PROMPT_QA + "\n\n" + prompts_list[question_type]
        conversation = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": []},
        ]

        image_keys = list(sample["full_modality_images"].keys())
        modalities_str = ", ".join(image_keys)
        content = [
            {"type": "text", "text": (
                f"{sample['clinical_context'].strip()}\n"
                f"MRI Study:\n"
                f"Imaging sequences: {modalities_str}.\n"
            )},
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
                content.append({"type": "text", "text": f"\nVolume {vol_idx + 1} ({modality_name}):\n"})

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
                    batch_video_dirs.add(os.path.dirname(video_file))
                    content.append({"type": "video_url", "video_url": {"url": f"file://{video_file}"}})

        content.append({"type": "text", "text": f"\nQuestion: {sample['qa']['Question']}\n"})
        conversation[1]["content"] = content
        prompts.append(conversation)

    return prompts, batch_video_dirs


# =============================================================================
# Inference
# =============================================================================

def run_batch_inference(llm, prompts, sampling_params, lora_request=None):
    """Run vLLM chat completion on a list of prompts."""
    return llm.chat(
        prompts,
        sampling_params,
        chat_template_content_format="openai",
        chat_template_kwargs={"enable_thinking": False},
        lora_request=lora_request,
        use_tqdm=True,
    )


# =============================================================================
# Results saving
# =============================================================================

def save_batch_results(results, save_dir, start_idx, end_idx):
    """Write one JSON file per batch. Returns path."""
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
    """Remove temporary video directories."""
    for dpath in dirs:
        try:
            if os.path.exists(dpath):
                shutil.rmtree(dpath)
        except OSError as e:
            warnings.warn(f"Failed to remove {dpath}: {e}")


# =============================================================================
# Main evaluation loop
# =============================================================================

def main(args, dataset, llm, video_folder):
    """
    Evaluate over the full dataset in batches: build prompts, run vLLM,
    extract answers, compute metrics, and save results.
    """
    predictions, ground_truths = [], []
    all_question_type_ids, all_question_types = [], []
    all_results = []
    batch_size = 128
    all_batch_video_dirs = set()

    if args.use_lora:
        lora_name = (
            "+".join(str(p).split("/")[-1] for p in args.lora_path)
            if isinstance(args.lora_path, (list, tuple))
            else args.lora_path.split("/")[-1]
        )
        save_dir = os.path.join(
            args.result_dir,
            args.model_name.split("/")[-1] + f"_lora={args.use_lora}",
            lora_name.replace("-", "_"),
        )
    else:
        save_dir = os.path.join(args.result_dir, args.model_name.split("/")[-1] + f"_lora={args.use_lora}")

    # Defined based on task in https://huggingface.co/Qwen/Qwen3.5-4B#using-qwen35-via-the-chat-completions-api
    sampling_params = SamplingParams(
        temperature=1.0, 
        top_p=1.0, 
        top_k=40, 
        min_p=0.0, 
        presence_penalty=2.0, 
        repetition_penalty=1.0, 
        max_tokens=args.max_tokens,
    )
    video_cache = {}

    for start_idx in range(0, len(dataset), batch_size):
        end_idx = min(start_idx + batch_size, len(dataset))
        batch = []
        for idx in range(start_idx, end_idx):
            s = dataset[idx]
            if s is not None:
                batch.append(s)
        if not batch:
            continue

        prompts, batch_video_dirs = build_prompts_for_batch(batch, start_idx, args, video_folder, video_cache)
        all_batch_video_dirs.update(batch_video_dirs)
        outputs = run_batch_inference(llm, prompts, sampling_params, lora_request=args.lora_request)

        batch_predictions, batch_ground_truths = [], []
        batch_question_type_ids, batch_question_types = [], []
        results = []
        for idx, (response, sample) in enumerate(zip(outputs, batch)):
            response_text = response.outputs[0].text
            question_type_id = sample["qa"].get("Question Type ID", 0)
            question_type    = sample["qa"].get("Question Type", "")
            prediction = extract_answer_by_type(
                completion=response_text,
                question_type_id=question_type_id,
                question_type=question_type,
            ) or "unknown"
            pretty_print_qa(
                prompt_text=json.dumps(prompts[idx], indent=2, default=str),
                model_output=response_text,
                prediction=prediction,
                header=f"Sample {sample['id']} | type={question_type_id} ({question_type})",
            )
            predictions.append(prediction)
            batch_predictions.append(prediction)
            ground_truths.append(sample["qa"]["Answer"])
            batch_ground_truths.append(sample["qa"]["Answer"])
            all_question_type_ids.append(question_type_id)
            all_question_types.append(question_type)
            batch_question_type_ids.append(question_type_id)
            batch_question_types.append(question_type)
            results.append({
                "id":                   sample["id"],
                "clinical_context":     sample["clinical_context"],
                "full_modality_images": list(sample["full_modality_images"].keys()),
                "source":               sample["qa"].get("Source Variable"),
                "question_type_id":     question_type_id,
                "question_type":        question_type,
                "question":             sample["qa"]["Question"],
                "answer":               sample["qa"]["Answer"],
                "answer_text":          sample["qa"].get("Answer Text", ""),
                "response":             response_text,
                "prediction":           prediction,
            })
            all_results.append(results[-1])

        batch_metrics = compute_metrics(batch_ground_truths, batch_predictions)
        batch_qa_overall, batch_qa_summary = compute_qa_metrics(
            batch_ground_truths, batch_predictions,
            question_type_ids=batch_question_type_ids,
            question_types=batch_question_types,
        )
        print(f"BATCH Accuracy:  {batch_metrics['accuracy']:.4f}")
        print(f"BATCH F1-score:  {batch_metrics['f1']:.4f}")
        print(f"BATCH QA-Accuracy (normalised): {batch_qa_overall['accuracy']:.4f}")
        print(f"BATCH QA-Macro-F1 (normalised): {batch_qa_overall['macro_f1']:.4f}")
        if batch_qa_summary.get("per_type"):
            for qt, info in batch_qa_summary["per_type"].items():
                print(f"  type {qt:>3}: acc={info['accuracy']:.4f}  F1={info['macro_f1']:.4f}  n={info['n_samples']}")
        print(f"[DONE] batch: results_{start_idx}_{end_idx}\n{'-' * 100}")

    # ── Final metrics ────────────────────────────────────────────────────────
    final_metrics = compute_metrics(ground_truths, predictions)
    print(f"FINAL Accuracy: {final_metrics['accuracy']:.4f}  F1: {final_metrics['f1']:.4f}")

    qa_overall, qa_summary = compute_qa_metrics(
        ground_truths, predictions,
        question_type_ids=all_question_type_ids,
        question_types=all_question_types,
    )
    print(f"\n{'=' * 80}\nQUESTION-TYPE-AWARE EVALUATION\n{'=' * 80}")
    print(f"  Overall QA accuracy (normalised): {qa_overall['accuracy']:.4f}")
    print(f"  Overall macro F1:                 {qa_overall['macro_f1']:.4f}")
    if qa_summary.get("per_type"):
        print("\n  Per-question-type breakdown:")
        for qt, info in qa_summary["per_type"].items():
            label = f"type {qt}" if isinstance(qt, int) else qt
            print(f"    {label:>40s}: acc={info['accuracy']:.4f}  F1={info['macro_f1']:.4f}  n={info['n_samples']}")
    if qa_summary.get("per_family"):
        print("\n  Per-family breakdown:")
        for fam, info in qa_summary["per_family"].items():
            print(f"    {fam:>20s}: acc={info['accuracy']:.4f}  F1={info['macro_f1']:.4f}  n={info['n_samples']}")
    print("=" * 80)

    path = save_all_results(all_results, save_dir)
    print(f"Saved all results: {path}")

    qa_metrics_combined = {"raw_metrics": final_metrics, "qa_metrics": qa_overall, "qa_summary": qa_summary}
    os.makedirs(save_dir, exist_ok=True)
    qa_metrics_path = os.path.join(save_dir, "qa_metrics.json")
    with open(qa_metrics_path, "w", encoding="utf-8") as f:
        json.dump(qa_metrics_combined, f, ensure_ascii=False, indent=4, default=str)
    print(f"Saved QA metrics: {qa_metrics_path}")

    cleanup_video_dirs(all_batch_video_dirs)


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multimodal NACC QA evaluation with vLLM.")
    parser.add_argument("--config",          type=str,  default=None)
    parser.add_argument("--model_name",      type=str,  default=None)
    parser.add_argument("--use_lora",        type=str2bool, default=None)
    parser.add_argument("--lora_path",       type=str,  default=None)
    parser.add_argument("--dataset_name",    type=str,  default=None)
    parser.add_argument("--dataset_path",    type=str,  default=None)
    parser.add_argument("--max_num_slices",  type=int,  default=None)
    parser.add_argument("--img_size",        type=int,  default=None)
    parser.add_argument("--logs_save_dir",   type=str,  default=None)
    parser.add_argument("--result_dir",      type=str,  default=None)
    parser.add_argument("--save_dir",        type=str,  default=None)
    parser.add_argument("--video_folder",    type=str,  default=None)
    parser.add_argument("--hf_token",        type=str,  default=None,
                        help="HuggingFace read token (overrides config hf_read_token).")
    args = parser.parse_args()

    config = load_config("eval_config.yml") if os.path.isfile("eval_config.yml") else {}
    seed_everything(config.get("seed", 42))

    hf_token = args.hf_token or config.get("hf_read_token") or os.environ.get("HF_TOKEN")
    if hf_token:
        hf_login(token=hf_token)

    args.model_name   = args.model_name   or config.get("model_id", "Qwen/Qwen3-VL-8B-Instruct")
    args.use_lora     = args.use_lora if args.use_lora is not None else config.get("use_lora", False)
    lora_cfg = config.get("lora_path")
    if args.lora_path is None and lora_cfg is not None:
        dataset_name = config.get("dataset_name")
        args.lora_path = (
            [p.format(dataset_name=dataset_name) for p in lora_cfg]
            if isinstance(lora_cfg, (list, tuple))
            else lora_cfg.format(dataset_name=dataset_name)
        )

    args.dataset_name =   args.dataset_name or config.get("dataset_name", "Hemorrhage")
    args.dataset_path =   args.dataset_path or config.get("test_dataset_path")
    args.img_size     =   args.img_size     or config.get("img_size", 128)
    args.max_num_slices = args.max_num_slices or config.get("num_slice", 256)

    args.save_dir      = args.save_dir      or config.get("save_dir")
    args.logs_save_dir = args.logs_save_dir or config.get("logs_save_dir")
    args.result_dir    = args.result_dir    or config.get("result_dir")
    for d in [args.save_dir, args.logs_save_dir, args.result_dir]:
        os.makedirs(d, exist_ok=True)

    video_folder = args.video_folder or config.get("video_folder")
    lora_suffix = ""
    if args.use_lora and args.lora_path:
        lora_name = (
            "+".join(str(p).split("/")[-1] for p in args.lora_path)
            if isinstance(args.lora_path, (list, tuple))
            else args.lora_path.split("/")[-1]
        )
        lora_suffix = os.path.join(args.model_name.split("/")[-1] + f"_lora=True", lora_name.replace("-", "_"))
    else:
        lora_suffix = args.model_name.split("/")[-1] + "_lora=False"
    video_folder = os.path.abspath(os.path.expanduser(os.path.join(video_folder, lora_suffix)))
    os.makedirs(video_folder, exist_ok=True)
    args.video_folder = video_folder

    time = datetime.now()
    log_dir = os.path.join(args.logs_save_dir, "eval", time.strftime("%Y-%m-%d"))
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, time.strftime("%H-%M-%S.log"))
    basicConfig(filename=log_path, level=INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    sys.stdout = CustomStream(log_path, sys.stdout)

    print(f"Model: {args.model_name} | Dataset: {args.dataset_name} | Max slices: {args.max_num_slices}")

    num_gpus = torch.cuda.device_count()
    print(f"GPUs: {num_gpus}")

    max_model_len, max_tokens = _get_model_limits(args.model_name)
    args.max_tokens = max_tokens

    lora_request = None
    if args.use_lora and args.lora_path:
        lora_request = get_lora_request(args.lora_path)
    args.lora_request = lora_request

    max_lora_rank = config.get("lora_r", 64)
    llm = LLM(
        model=args.model_name,
        trust_remote_code=True,
        max_model_len=max_model_len,
        tensor_parallel_size=num_gpus,
        allowed_local_media_path=video_folder,
        mm_processor_kwargs={"min_pixels": 28 * 28, "max_pixels": 128000 * 28 * 28, "fps": 1},
        mm_processor_cache_gb=128,
        gpu_memory_utilization=0.90,
        enable_lora=args.use_lora,
        max_lora_rank=max_lora_rank if args.use_lora else None,
        enable_tower_connector_lora=args.use_lora,
    )

    dataset = RadiologyDataset(file_path=args.dataset_path)

    main(args, dataset, llm, video_folder)
    sys.stdout = sys.__stdout__
