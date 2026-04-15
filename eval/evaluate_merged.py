#!/usr/bin/env python
# coding=utf-8
"""
NACC-style radiology QA evaluation with vLLM on a pre-merged model.

Expects a fully-merged HuggingFace checkpoint (produced by eval/merge_adapters.py).
Run in the vLLM environment — no PEFT/transformers merge step here.

Loads a RadiologyDataset, builds multimodal prompts (clinical context + MRI
videos per modality), runs vLLM chat inference, extracts answers, and computes
accuracy / precision / recall / F1. Results are saved per batch and aggregated.

Includes a video-ablation pass: inference is run with and without MRI videos to
detect whether the model uses visual features or answers from language priors.

Workflow
--------
1. (PEFT env)  python eval/merge_adapters.py
2. (vLLM env)  python eval/evaluate_merged.py --merged_model_path <path>
"""

import os
import sys
import json
import shutil
import warnings
import argparse
from collections import defaultdict
from datetime import datetime
from logging import INFO, basicConfig

import torch
from huggingface_hub import login as hf_login
from vllm import LLM, SamplingParams

from lib.dataset import RadiologyDataset
from lib.prompts import SYSTEM_PROMPT_QA, prompts_list
from utils.io import load_config, CustomStream, pretty_print_qa, seed_everything
from utils.video import images_to_video, select_slices
from utils.text import extract_answer, extract_answer_by_type
from utils.metrics import compute_metrics, compute_qa_metrics
from utils.lora import get_merged_path, _get_model_limits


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


def strip_videos_from_prompts(prompts):
    """Return prompts with all video_url items removed (for text-only ablation pass)."""
    text_only_prompts = []
    for conversation in prompts:
        stripped = []
        for message in conversation:
            content = message.get("content")
            if isinstance(content, list):
                stripped.append({
                    **message,
                    "content": [item for item in content if item.get("type") != "video_url"],
                })
            else:
                stripped.append(message)
        text_only_prompts.append(stripped)
    return text_only_prompts


# =============================================================================
# Inference
# =============================================================================

def run_batch_inference(llm, prompts, sampling_params):
    """Run vLLM chat completion on a list of prompts."""
    return llm.chat(
        prompts,
        sampling_params,
        chat_template_content_format="openai",
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=True,
    )


# =============================================================================
# Video ablation
# =============================================================================

def run_video_ablation(llm, prompts, batch, sampling_params, preds_with_video, save_dir, start_idx):
    """
    Run a text-only inference pass and compare against full-modality predictions.

    Writes per-sample records to <save_dir>/ablation_results.jsonl.

    A high image_invariance_rate (unchanged predictions without MRI) indicates
    the model is answering from language priors rather than visual features.

    Returns:
        ablation_records (list[dict])
    """
    text_only_outputs = run_batch_inference(llm, strip_videos_from_prompts(prompts), sampling_params)

    ablation_records = []
    n_changed = n_correct_with = n_correct_without = 0

    print(f"\n{'=' * 80}\nVIDEO ABLATION — batch starting at idx {start_idx}")
    print(f"{'ID':<20} {'GT':<4} {'w/ video':<10} {'w/o video':<12} {'changed?':<10} {'video helps?'}")
    print("-" * 80)

    os.makedirs(save_dir, exist_ok=True)
    ablation_path = os.path.join(save_dir, "ablation_results.jsonl")

    for sample, pred_with, text_output in zip(batch, preds_with_video, text_only_outputs):
        ground_truth = sample["qa"]["Answer"]
        pred_without = extract_answer_by_type(
            completion=text_output.outputs[0].text,
            question_type_id=sample["qa"].get("Question Type ID"),
            question_type=sample["qa"].get("Question Type"),
        ) or "unknown"

        prediction_changed    = pred_with != pred_without
        correct_with_video    = pred_with    == ground_truth
        correct_without_video = pred_without == ground_truth

        if prediction_changed:    n_changed += 1
        if correct_with_video:    n_correct_with += 1
        if correct_without_video: n_correct_without += 1

        video_helps = correct_with_video and not correct_without_video
        video_hurts = not correct_with_video and correct_without_video
        flag = ("✓ HELPS" if video_helps else "✗ HURTS" if video_hurts else "~ changed" if prediction_changed else "")

        print(
            f"{str(sample['id']):<20} {ground_truth:<4} {pred_with:<10} "
            f"{pred_without:<12} {'YES' if prediction_changed else 'no':<10} {flag}"
        )
        record = {
            "id": sample["id"], "ground_truth": ground_truth,
            "pred_with_video": pred_with, "pred_without_video": pred_without,
            "prediction_changed": prediction_changed,
            "correct_with_video": correct_with_video, "correct_without_video": correct_without_video,
            "video_helps": video_helps, "video_hurts": video_hurts,
        }
        ablation_records.append(record)
        with open(ablation_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    n = len(batch)
    invariance = (n - n_changed) / n if n > 0 else 0.0
    print("-" * 80)
    print(f"  Samples: {n}  |  Unchanged: {n - n_changed}/{n} ({invariance:.1%})")
    print(f"  Acc w/ video: {n_correct_with/n:.4f}  |  w/o video: {n_correct_without/n:.4f}")
    if invariance > 0.9:
        print("\n  WARNING: HIGH IMAGE INVARIANCE — model may be answering from text priors.")
    print("=" * 80)
    return ablation_records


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


def save_ablation_summary(ablation_records, save_dir):
    """Aggregate ablation records and write ablation_summary.json."""
    if not ablation_records:
        return
    n = len(ablation_records)
    n_changed         = sum(1 for r in ablation_records if r["prediction_changed"])
    n_correct_with    = sum(1 for r in ablation_records if r["correct_with_video"])
    n_correct_without = sum(1 for r in ablation_records if r["correct_without_video"])
    n_helps           = sum(1 for r in ablation_records if r["video_helps"])
    n_hurts           = sum(1 for r in ablation_records if r["video_hurts"])

    per_class = defaultdict(lambda: {"n": 0, "changed": 0, "helps": 0, "hurts": 0})
    for r in ablation_records:
        gt = r["ground_truth"]
        per_class[gt]["n"]       += 1
        per_class[gt]["changed"] += int(r["prediction_changed"])
        per_class[gt]["helps"]   += int(r["video_helps"])
        per_class[gt]["hurts"]   += int(r["video_hurts"])

    summary = {
        "n_samples":             n,
        "n_predictions_changed": n_changed,
        "image_invariance_rate": round((n - n_changed) / n, 4),
        "acc_with_video":        round(n_correct_with    / n, 4),
        "acc_without_video":     round(n_correct_without / n, 4),
        "acc_delta":             round((n_correct_with - n_correct_without) / n, 4),
        "n_video_helps":         n_helps,
        "n_video_hurts":         n_hurts,
        "per_class": {
            cls: {
                "n": v["n"],
                "changed": v["changed"],
                "invariance_rate": round((v["n"] - v["changed"]) / v["n"], 4) if v["n"] else 0,
                "video_helps": v["helps"],
                "video_hurts": v["hurts"],
            }
            for cls, v in sorted(per_class.items())
        },
    }

    print(f"\n{'=' * 80}\nVIDEO ABLATION — FINAL SUMMARY\n{'=' * 80}")
    print(f"  Ablation samples:       {n}")
    print(f"  Unchanged predictions:  {n - n_changed}/{n} ({summary['image_invariance_rate']:.1%})")
    print(f"  Acc with video:         {summary['acc_with_video']:.4f}")
    print(f"  Acc without video:      {summary['acc_without_video']:.4f}")
    print(f"  Acc delta (with - w/o): {summary['acc_delta']:+.4f}")
    print(f"  Video helps / hurts:    {n_helps} / {n_hurts}")
    if summary["image_invariance_rate"] > 0.9:
        print("\n  WARNING: >90% image invariance — model answering from text priors.")
    elif summary["acc_delta"] <= 0:
        print("\n  WARNING: Videos not helping (acc_delta <= 0).")
    print("=" * 80)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "ablation_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)
    print(f"Saved ablation summary: {path}")
    return summary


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

    When args.ablation_samples > 0, a video-ablation verification pass runs on
    the first N samples after all batches have been evaluated.
    """
    predictions, ground_truths = [], []
    all_question_type_ids, all_question_types = [], []
    all_results, all_ablation_records = [], []
    batch_size = 128
    all_batch_video_dirs = set()
    ablation_samples_remaining = args.ablation_samples
    ablation_queue = []

    merged_tag = os.path.basename(args.merged_model_path.rstrip(os.sep))
    save_dir = os.path.join(args.result_dir, args.model_name.split("/")[-1], merged_tag)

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
        outputs = run_batch_inference(llm, prompts, sampling_params)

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

        if ablation_samples_remaining > 0:
            n_ablate = min(len(batch), ablation_samples_remaining)
            ablation_queue.append({
                "prompts": prompts[:n_ablate],
                "batch":   batch[:n_ablate],
                "preds":   batch_predictions[:n_ablate],
                "start_idx": start_idx,
            })
            ablation_samples_remaining -= len(batch)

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

    # ── Video ablation pass ──────────────────────────────────────────────────
    if ablation_queue:
        print(f"\n{'=' * 80}\nABLATION PASS — {sum(len(q['batch']) for q in ablation_queue)} samples\n{'=' * 80}")
        for entry in ablation_queue:
            records = run_video_ablation(
                llm=llm, prompts=entry["prompts"], batch=entry["batch"],
                sampling_params=sampling_params, preds_with_video=entry["preds"],
                save_dir=save_dir, start_idx=entry["start_idx"],
            )
            all_ablation_records.extend(records)
    if all_ablation_records:
        save_ablation_summary(all_ablation_records, save_dir)

    cleanup_video_dirs(all_batch_video_dirs)


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run multimodal NACC QA evaluation with vLLM on a pre-merged model.",
        epilog="Run eval/merge_adapters.py first to produce the merged checkpoint.",
    )
    parser.add_argument("--config",             type=str, default="merge_config.yml")
    parser.add_argument("--model_name",         type=str, default=None,
                        help="Base model ID (used for context length limits)")
    parser.add_argument("--merged_model_path",  type=str, default=None,
                        help="Path to merged checkpoint. If omitted, derived from config lora_path.")
    parser.add_argument("--dataset_name",       type=str, default=None)
    parser.add_argument("--dataset_path",       type=str, default=None)
    parser.add_argument("--max_num_slices",     type=int, default=None)
    parser.add_argument("--img_size",           type=int, default=None)
    parser.add_argument("--logs_save_dir",      type=str, default=None)
    parser.add_argument("--result_dir",         type=str, default=None)
    parser.add_argument("--save_dir",           type=str, default=None)
    parser.add_argument("--video_folder",       type=str, default=None)
    parser.add_argument("--ablation_samples",   type=int, default=256,
                        help="Number of samples for video-ablation (0 to disable).")
    parser.add_argument("--hf_token",           type=str, default=None,
                        help="HuggingFace read token (overrides config hf_read_token).")
    args = parser.parse_args()

    config = load_config(args.config) if os.path.isfile(args.config) else {}
    seed_everything(config.get("seed", 42))

    hf_token = args.hf_token or config.get("hf_read_token") or os.environ.get("HF_TOKEN")
    if hf_token:
        hf_login(token=hf_token)

    args.model_name     = args.model_name     or config.get("model_id", "Qwen/Qwen3-VL-8B-Instruct")
    args.dataset_name   = args.dataset_name   or config.get("dataset_name", "Hemorrhage")
    args.dataset_path   = args.dataset_path   or config.get("test_dataset_path")
    args.max_num_slices = args.max_num_slices  or config.get("num_slice", 256)
    args.img_size       = args.img_size        or config.get("img_size", 128)
    args.save_dir       = args.save_dir        or config.get("save_dir")
    args.logs_save_dir  = args.logs_save_dir   or config.get("logs_save_dir")
    args.result_dir     = args.result_dir      or config.get("result_dir")

    # Resolve merged model path — either explicit or derived from lora_path in config
    if args.merged_model_path is None:
        lora_cfg = config.get("lora_path")
        if not lora_cfg:
            print("ERROR: --merged_model_path not given and no lora_path in config.", file=sys.stderr)
            sys.exit(1)
        dataset_name = config.get("dataset_name", "")
        lora_paths = (
            [p.format(dataset_name=dataset_name) for p in lora_cfg]
            if isinstance(lora_cfg, (list, tuple))
            else [lora_cfg.format(dataset_name=dataset_name)]
        )
        args.merged_model_path = get_merged_path(lora_paths, config)

    if not os.path.isdir(args.merged_model_path) or \
            not os.path.isfile(os.path.join(args.merged_model_path, "config.json")):
        print(
            f"ERROR: Merged model not found at:\n  {args.merged_model_path}\n"
            "Run eval/merge_adapters.py first to produce the merged checkpoint.",
            file=sys.stderr,
        )
        sys.exit(1)

    for d in [args.save_dir, args.logs_save_dir, args.result_dir]:
        os.makedirs(d, exist_ok=True)

    # Video folder: named after the last component of the merged model path
    merged_tag = os.path.basename(args.merged_model_path.rstrip(os.sep))
    video_folder = args.video_folder or config.get("video_folder")
    video_folder = os.path.abspath(os.path.expanduser(os.path.join(video_folder, merged_tag)))
    os.makedirs(video_folder, exist_ok=True)
    args.video_folder = video_folder

    time = datetime.now()
    log_dir = os.path.join(args.logs_save_dir + "eval", time.strftime("%Y-%m-%d"))
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, time.strftime("%H-%M-%S.log.txt"))
    basicConfig(filename=log_path, level=INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    sys.stdout = CustomStream(log_path, sys.stdout)

    print(f"Merged model: {args.merged_model_path}")
    print(f"Base model:   {args.model_name} | Dataset: {args.dataset_name} | Max slices: {args.max_num_slices}")

    num_gpus = torch.cuda.device_count()
    print(f"GPUs: {num_gpus}")

    max_model_len, max_tokens = _get_model_limits(args.model_name)
    args.max_tokens = max_tokens

    llm = LLM(
        model=args.merged_model_path,
        tokenizer=args.model_name,  # load tokenizer from HF Hub, not the local merged dir
        trust_remote_code=True,
        max_model_len=max_model_len,
        tensor_parallel_size=num_gpus,
        allowed_local_media_path=video_folder,
        mm_processor_kwargs={"min_pixels": 28 * 28, "max_pixels": 128000 * 28 * 28, "fps": 1},
        mm_processor_cache_gb=128,
        gpu_memory_utilization=0.90,
    )

    dataset = RadiologyDataset(file_path=args.dataset_path)
    print(f"Ablation samples: {args.ablation_samples} ({'disabled' if args.ablation_samples == 0 else 'enabled'})")

    main(args, dataset, llm, video_folder)
    sys.stdout = sys.__stdout__