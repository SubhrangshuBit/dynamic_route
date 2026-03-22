#!/usr/bin/env python
# coding=utf-8
"""
NACC-style radiology QA evaluation with vLLM.

Loads a RadiologyDataset, builds multimodal prompts (clinical context + MRI
videos per modality), runs vLLM chat inference, extracts multiple-choice
answers, and computes accuracy / precision / recall / F1. Results are saved
per batch and aggregated to a single JSON.

Includes a video-ablation verification pass: for a configurable number of
samples, inference is run twice — once with MRI videos (standard), once with
all video content stripped (text-only). If predictions are identical the model
is answering from language/question priors rather than visual features.
"""

import os
import sys
import json
import argparse
from datetime import datetime
from logging import DEBUG, INFO, basicConfig

import torch
from vllm import LLM, SamplingParams

from lib.data.data_manager import RadiologyDataset
from utils.utils import CustomStream, extract_answer, extract_answer_by_type, load_config, pretty_print_qa
from utils.evaluation import (
    build_prompts_for_batch,
    cleanup_video_dirs,
    compute_metrics,
    compute_qa_metrics,
    run_batch_inference,
    run_video_ablation,
    save_ablation_summary,
    save_all_results,
    save_batch_results,
    _resolve_lora_to_merged_path,
)


# =============================================================================
# Main evaluation loop
# =============================================================================

def main(args, dataset, llm, video_folder):
    """
    Run evaluation over the full dataset in batches: build prompts, run vLLM,
    extract answers, compute metrics, and save results.

    When args.ablation_samples > 0, a video-ablation verification pass is run
    on the first N samples: inference is repeated with all video content stripped,
    and predictions are compared to detect whether the model is using visual
    features or answering from language priors.

    Args:
        args: Parsed args (model_name, dataset_name, max_num_slices, etc.).
        dataset: RadiologyDataset instance.
        llm: vLLM LLM instance.
        video_folder: Base path for temporary video files.
    """
    predictions = []
    ground_truths = []
    all_question_type_ids = []
    all_question_types = []
    all_results = []
    all_ablation_records = []
    batch_size = 128
    num_samples = len(dataset)
    all_batch_video_dirs = set()
    ablation_samples_remaining = args.ablation_samples
    ablation_queue = []  # collect samples/prompts/preds for a single ablation pass after eval

    if args.use_lora:
        if isinstance(args.lora_path, (list, tuple)):
            lora_name = "+".join(str(p).split("/")[-1] for p in args.lora_path)
        else:
            lora_name = args.lora_path.split("/")[-1]
        save_dir = os.path.join(
            args.result_dir,
            args.model_name.split("/")[-1] + f"_lora={args.use_lora}",
            lora_name.replace("-", "_")
        )
    else:
        save_dir = os.path.join(args.result_dir, args.model_name.split("/")[-1] + f"_lora={args.use_lora}")

    sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=args.max_tokens)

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

        outputs = run_batch_inference(llm, prompts, sampling_params)

        batch_predictions = []
        batch_ground_truths = []
        batch_question_type_ids = []
        batch_question_types = []
        results = []
        for idx, (response, sample) in enumerate(zip(outputs, batch)):
            response_text = response.outputs[0].text
            question_type_id = sample["qa"].get("Question Type ID", 0)
            question_type = sample["qa"].get("Question Type", "")

            prediction = extract_answer_by_type(
                completion=response_text,
                question_type_id=question_type_id,
                question_type=question_type,
            )
            if prediction is None:
                prediction = "unknown"
            pretty_print_qa(
                prompt_text=json.dumps(prompts[idx], indent=2, default=str) if prompts else "",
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
                "id": sample["id"],
                "clinical_context": sample["clinical_context"],
                "full_modality_images": list(sample["full_modality_images"].keys()),
                "source": sample["qa"].get("Source Variable"),
                "question_type_id": question_type_id,
                "question_type": question_type,
                "question": sample["qa"]["Question"],
                "answer": sample["qa"]["Answer"],
                "answer_text": sample["qa"].get("Answer Text", ""),
                "response": response_text,
                "prediction": prediction,
            })
            all_results.append(results[-1])

        batch_metrics = compute_metrics(batch_ground_truths, batch_predictions)
        batch_qa_overall, batch_qa_summary = compute_qa_metrics(
            batch_ground_truths, batch_predictions,
            question_type_ids=batch_question_type_ids,
            question_types=batch_question_types,
        )
        print(f"BATCH Accuracy:  {batch_metrics['accuracy']:.4f}")
        print(f"BATCH Precision: {batch_metrics['precision']:.4f}")
        print(f"BATCH Recall:    {batch_metrics['recall']:.4f}")
        print(f"BATCH F1-score:  {batch_metrics['f1']:.4f}")
        print(f"BATCH QA-Accuracy (normalised): {batch_qa_overall['accuracy']:.4f}")
        print(f"BATCH QA-Macro-F1 (normalised): {batch_qa_overall['macro_f1']:.4f}")
        if batch_qa_summary.get("per_type"):
            for qt, info in batch_qa_summary["per_type"].items():
                print(f"  type {qt:>3}: acc={info['accuracy']:.4f}  F1={info['macro_f1']:.4f}  n={info['n_samples']}")
        print("-" * 100 + "\n")

        # path = save_batch_results(results, save_dir, start_idx, end_idx)
        # print(f"Saved batch output: {path}")
        print(f"[DONE] batch: results_{start_idx}_{end_idx}")

        # ------------------------------------------------------------------
        # Collect ablation samples to run AFTER full-video evaluation
        # ------------------------------------------------------------------
        if ablation_samples_remaining > 0:
            n_ablate = min(len(batch), ablation_samples_remaining)
            ablation_queue.append({
                    "prompts": prompts[:n_ablate],
                    "batch": batch[:n_ablate],
                    "preds": batch_predictions[:n_ablate],
                    "start_idx": start_idx,
                })
            ablation_samples_remaining -= len(batch)

    final_metrics = compute_metrics(ground_truths, predictions)
    print(f"FINAL Accuracy:  {final_metrics['accuracy']:.4f}")
    print(f"FINAL Precision: {final_metrics['precision']:.4f}")
    print(f"FINAL Recall:    {final_metrics['recall']:.4f}")
    print(f"FINAL F1-score:  {final_metrics['f1']:.4f}")

    # ── Type-aware QA metrics ────────────────────────────────────────────
    qa_overall, qa_summary = compute_qa_metrics(
        ground_truths, predictions,
        question_type_ids=all_question_type_ids,
        question_types=all_question_types,
    )
    print("\n" + "=" * 80)
    print("QUESTION-TYPE-AWARE EVALUATION")
    print("=" * 80)
    print(f"  Overall QA accuracy (normalised): {qa_overall['accuracy']:.4f}")
    print(f"  Overall macro precision:          {qa_overall['macro_precision']:.4f}")
    print(f"  Overall macro recall:             {qa_overall['macro_recall']:.4f}")
    print(f"  Overall macro F1:                 {qa_overall['macro_f1']:.4f}")

    if qa_summary.get("per_type"):
        print("\n  Per-question-type breakdown:")
        for qt, info in qa_summary["per_type"].items():
            label = f"type {qt}" if isinstance(qt, int) else qt
            print(
                f"    {label:>40s}: acc={info['accuracy']:.4f}  "
                f"P={info['macro_precision']:.4f}  R={info['macro_recall']:.4f}  "
                f"F1={info['macro_f1']:.4f}  n={info['n_samples']}"
            )

    if qa_summary.get("per_family"):
        print("\n  Per-family breakdown:")
        for fam, info in qa_summary["per_family"].items():
            print(
                f"    {fam:>20s}: acc={info['accuracy']:.4f}  "
                f"P={info['macro_precision']:.4f}  R={info['macro_recall']:.4f}  "
                f"F1={info['macro_f1']:.4f}  n={info['n_samples']}"
            )

    if qa_summary.get("option_wise"):
        print("\n  Per-option breakdown (across all types):")
        for opt, info in sorted(qa_summary["option_wise"].items()):
            print(
                f"    {opt:>10s}: P={info['precision']:.4f}  R={info['recall']:.4f}  "
                f"F1={info['f1']:.4f}  support={info['support']}"
            )
    print("=" * 80 + "\n")

    # ── Save results ─────────────────────────────────────────────────────
    # Merge QA metrics into the results JSON
    qa_metrics_combined = {
        "raw_metrics": final_metrics,
        "qa_metrics": qa_overall,
        "qa_summary": qa_summary,
    }
    path = save_all_results(all_results, save_dir)
    print(f"Saved all results: {path}")

    # Save QA metrics summary separately
    os.makedirs(save_dir, exist_ok=True)
    qa_metrics_path = os.path.join(save_dir, "qa_metrics.json")
    with open(qa_metrics_path, "w", encoding="utf-8") as f:
        json.dump(qa_metrics_combined, f, ensure_ascii=False, indent=4, default=str)
    print(f"Saved QA metrics: {qa_metrics_path}")

    # ------------------------------------------------------------------
    # Run video ablation AFTER full evaluation (text-only vs with-video)
    # ------------------------------------------------------------------
    if ablation_queue:
        print("\n" + "=" * 80)
        print(f"ABLATION PASS — running {sum(len(q['batch']) for q in ablation_queue)} samples "
              f"across {len(ablation_queue)} queued batch(es)")
        print("=" * 80)
        for entry in ablation_queue:
            ablation_records = run_video_ablation(
                llm=llm,
                prompts=entry["prompts"],
                batch=entry["batch"],
                sampling_params=sampling_params,
                preds_with_video=entry["preds"],
                save_dir=save_dir,
                start_idx=entry["start_idx"],
            )
            all_ablation_records.extend(ablation_records)
    # ------------------------------------------------------------------
    # Ablation summary across all ablated samples
    # ------------------------------------------------------------------
    if all_ablation_records:
        save_ablation_summary(all_ablation_records, save_dir)

    cleanup_video_dirs(all_batch_video_dirs)


# =============================================================================
# Entrypoint
# =============================================================================

def _get_model_limits(model_name):
    """Return (max_model_len, max_tokens) for known model families."""
    if "medgemma" in model_name:
        return 131072, 8192
    if "Qwen" in model_name:
        return 32768, 1024 # 262144, 8192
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

    # Ablation
    parser.add_argument(
        "--ablation_samples", type=int, default=256,
        help="Number of samples to run video-ablation verification on (0 to disable).",
    )

    args = parser.parse_args()

    config_path = "config.yml"
    config = load_config(config_path) if os.path.isfile(config_path) else {}

    # Model
    args.model_name = args.model_name or config.get("model_id", "Qwen/Qwen3-VL-8B-Instruct")
    args.use_lora = args.use_lora or config.get("use_lora", False)
    lora_cfg = config.get("lora_path")
    if args.lora_path is None and lora_cfg is not None:
        if isinstance(lora_cfg, (list, tuple)):
            args.lora_path = [p.format(dataset_name=config.get("dataset_name")) for p in lora_cfg]
        else:
            args.lora_path = lora_cfg.format(dataset_name=config.get("dataset_name"))
    
    # Dataset
    args.dataset_name = args.dataset_name or config.get("dataset_name", "Hemorrhage")
    args.dataset_path = args.dataset_path or config.get("eval_dataset_path")
    args.max_num_slices = args.max_num_slices or config.get("num_slice", 256)
    args.img_size = args.img_size or config.get("img_size", 128)

    # Saving
    args.save_dir = args.save_dir or config.get("save_dir").format(dataset_name=config.get("dataset_name"))
    os.makedirs(args.save_dir, exist_ok=True)
    args.logs_save_dir = args.logs_save_dir or config.get("logs_save_dir").format(dataset_name=config.get("dataset_name"))
    os.makedirs(args.logs_save_dir, exist_ok=True)
    args.result_dir = args.result_dir or config.get("result_dir").format(dataset_name=config.get("dataset_name"))
    os.makedirs(args.result_dir, exist_ok=True)
    
    # vLLM cache videos
    video_folder = args.video_folder or config.get("video_folder").format(dataset_name=config.get("dataset_name"))
    if args.use_lora:
        if isinstance(args.lora_path, (list, tuple)):
            lora_name = "+".join(str(p).split("/")[-1] for p in args.lora_path)
        else:
            lora_name = args.lora_path.split("/")[-1]
        video_folder = os.path.join(
            video_folder,
            args.model_name.split("/")[-1] + f"_lora={args.use_lora}",
            lora_name.replace("-", "_"),
        )
    else:
        video_folder = os.path.join(
            video_folder,
            args.model_name.split("/")[-1] + f"_lora={args.use_lora}",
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
        gpu_memory_utilization=0.90,
    )
    dataset = RadiologyDataset(file_path=args.dataset_path)
    
    # NOTE: Setting the ablation samples
    # args.ablation_samples = len(dataset)
    print(f"Ablation samples: {args.ablation_samples} ({'disabled' if args.ablation_samples == 0 else 'enabled'})")
    
    main(args, dataset, llm, video_folder)
    sys.stdout = sys.__stdout__