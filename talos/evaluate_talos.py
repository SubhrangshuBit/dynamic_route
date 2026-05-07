#!/usr/bin/env python
# coding=utf-8
"""
Distributed evaluation of a TALOS merged checkpoint (full HF model, no LoRA).

Mirrors eval/evaluate_merged.py but loads the model directly with
AutoModelForImageTextToText.from_pretrained instead of via PEFT adapters.
All inference, metrics, and saving logic is imported from evaluate_merged.py.

Usage:
    accelerate launch \\
        --num_processes $NUM_GPUS --mixed_precision bf16 \\
        --deepspeed_config_file configs/ds_config.json \\
        talos/evaluate_talos.py \\
            --model_path save_folder/checkpoints/talos_baseline/merged/... \\
            --config talos/talos_config.yml
"""

import json
import math
import os
import sys
import argparse
from datetime import datetime
from logging import INFO, basicConfig

import torch
from accelerate import Accelerator
from accelerate.utils import gather_object
from huggingface_hub import login as hf_login
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.evaluate_merged import (
    build_prompts_for_batch,
    cleanup_video_dirs,
    run_batch_inference,
    save_all_results,
)
from lib.dataset import RadiologyDataset
from utils.io import CustomStream, load_config, pretty_print_qa, seed_everything
from utils.lora import _get_model_limits
from utils.metrics import compute_clinical_metrics, compute_metrics, compute_qa_metrics
from utils.text import extract_answer_by_type


def load_model_and_processor(args, accelerator):
    """Load a merged TALOS checkpoint as a plain HF model (no PEFT)."""
    accelerator.print(f"Loading TALOS model: {args.model_path}")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    processor.model_max_length = args.max_seq_len
    processor.padding_side = "right"

    model = accelerator.prepare(model)
    model.eval()
    accelerator.print("Model ready.")
    return model, processor


def main(args, dataset, model, processor, video_folder, accelerator):
    """Distributed evaluation loop for a TALOS merged model."""
    total    = len(dataset)
    n_proc   = accelerator.num_processes
    rank     = accelerator.process_index

    per_proc    = math.ceil(total / n_proc)
    local_start = rank * per_proc
    local_end   = min(local_start + per_proc, total)

    model_tag = os.path.basename(args.model_path.rstrip(os.sep))
    save_dir  = os.path.join(args.result_dir, "talos_merged", model_tag, args.dataset_name)

    gen_cfg = dict(
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.05,
        max_new_tokens=min(64, args.max_tokens),
    )

    local_preds, local_gts     = [], []
    local_qt_ids, local_qts    = [], []
    local_results              = []
    all_video_dirs             = set()
    batch_size                 = 128

    accelerator.print(
        f"Rank {rank}/{n_proc}: samples [{local_start}, {local_end}) "
        f"({local_end - local_start} samples)"
    )

    for b_start in range(local_start, local_end, batch_size):
        b_end = min(b_start + batch_size, local_end)

        batch, batch_path_labels = [], []
        for idx in range(b_start, b_end):
            s = dataset[idx]
            if s is not None:
                batch.append(s)
                pl = (
                    dataset.path_labels[idx]
                    if (hasattr(dataset, "path_labels") and dataset.path_labels)
                    else ""
                )
                batch_path_labels.append(pl)
        if not batch:
            continue

        prompts, vp, vm, batch_dirs = build_prompts_for_batch(batch, args, video_folder)
        all_video_dirs.update(batch_dirs)

        responses = run_batch_inference(
            model, processor, prompts, vp, vm, gen_cfg, accelerator.device
        )

        batch_preds, batch_gts = [], []
        for idx, (resp, sample, path_label) in enumerate(
            zip(responses, batch, batch_path_labels)
        ):
            qt_id = sample["qa"].get("Question Type ID", 0)
            qt    = sample["qa"].get("Question Type", "")
            pred  = (
                extract_answer_by_type(
                    completion=resp, question_type_id=qt_id, question_type=qt
                ) or "unknown"
            )

            if accelerator.is_main_process:
                pretty_print_qa(
                    prompt_text=json.dumps(prompts[idx], indent=2, default=str),
                    model_output=resp,
                    prediction=pred,
                    header=f"Sample {sample['id']} | rank={rank} | type={qt_id} ({qt})",
                )

            local_preds.append(pred)
            local_gts.append(sample["qa"]["Answer"])
            local_qt_ids.append(qt_id)
            local_qts.append(qt)
            batch_preds.append(pred)
            batch_gts.append(sample["qa"]["Answer"])
            local_results.append({
                "id":                  sample["id"],
                "clinical_context":    sample["clinical_context"],
                "full_modality_images": list(sample["full_modality_images"].keys()),
                "source":              sample["qa"].get("Source Variable"),
                "question_type_id":    qt_id,
                "question_type":       qt,
                "question":            sample["qa"]["Question"],
                "answer":              sample["qa"]["Answer"],
                "path_label":          path_label,
                "response":            resp,
                "prediction":          pred,
            })

        m = compute_metrics(batch_gts, batch_preds)
        accelerator.print(
            f"[rank {rank}] batch [{b_start},{b_end}): "
            f"acc={m['accuracy']:.4f}  f1={m['f1']:.4f}"
        )

    accelerator.wait_for_everyone()

    all_preds   = gather_object(local_preds)
    all_gts     = gather_object(local_gts)
    all_qt_ids  = gather_object(local_qt_ids)
    all_qts     = gather_object(local_qts)
    all_results = gather_object(local_results)

    if accelerator.is_main_process:
        final = compute_metrics(all_gts, all_preds)
        print(f"FINAL  Accuracy: {final['accuracy']:.4f}   F1: {final['f1']:.4f}")

        qa_overall, qa_summary = compute_qa_metrics(
            all_gts, all_preds,
            question_type_ids=all_qt_ids,
            question_types=all_qts,
        )
        print(f"\n{'=' * 80}\nQUESTION-TYPE-AWARE EVALUATION\n{'=' * 80}")
        print(f"  Overall accuracy: {qa_overall['accuracy']:.4f}")
        print(f"  Overall macro F1: {qa_overall['macro_f1']:.4f}")
        if qa_summary.get("per_type"):
            print("\n  Per-question-type breakdown:")
            for qt, info in qa_summary["per_type"].items():
                label = f"type {qt}" if isinstance(qt, int) else qt
                print(
                    f"    {label:>40s}: acc={info['accuracy']:.4f}  "
                    f"F1={info['macro_f1']:.4f}  n={info['n_samples']}"
                )
        print("=" * 80)

        path = save_all_results(all_results, save_dir)
        print(f"Saved results: {path}")

        all_path_labels = [r.get("path_label", "") for r in all_results]
        clin = compute_clinical_metrics(all_gts, all_preds, all_path_labels)
        print(f"  Balanced accuracy:  {clin['balanced_accuracy']:.4f}")
        print(f"  Normal accuracy:    {clin['normal_accuracy']:.4f}  (n={clin['n_normal']})")
        print(f"  Abnormal accuracy:  {clin['abnormal_accuracy']:.4f}  (n={clin['n_abnormal']})")

        combined = {
            "raw_metrics":      final,
            "qa_metrics":       qa_overall,
            "qa_summary":       qa_summary,
            "clinical_metrics": clin,
        }
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "qa_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(combined, f, ensure_ascii=False, indent=4, default=str)

    accelerator.wait_for_everyone()
    cleanup_video_dirs(all_video_dirs)


if __name__ == "__main__":
    accelerator = Accelerator()

    parser = argparse.ArgumentParser(description="Evaluate a merged TALOS model checkpoint.")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the merged TALOS HF checkpoint directory.")
    parser.add_argument("--config",       type=str, default="talos/talos_config.yml")
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--result_dir",   type=str, default=None)
    parser.add_argument("--video_folder", type=str, default=None)
    parser.add_argument("--logs_save_dir",type=str, default=None)
    parser.add_argument("--hf_token",     type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config) if os.path.isfile(args.config) else {}
    seed_everything(config.get("seed", 42))

    hf_token = args.hf_token or config.get("hf_read_token") or os.environ.get("HF_TOKEN")
    if hf_token:
        hf_login(token=hf_token)

    args.dataset_name  = args.dataset_name  or config.get("dataset_name", "Hemorrhage")
    args.dataset_path  = args.dataset_path  or config.get("test_dataset_path")
    args.img_size      = config.get("img_size", 128)
    args.max_num_slices= config.get("num_slice", 32)
    args.temporal_merge_size = config.get("temporal_merge_size", 2)
    args.result_dir    = args.result_dir    or config.get("result_dir", "results/talos_baseline/")
    args.logs_save_dir = args.logs_save_dir or config.get(
        "logs_save_dir", f"save_folder/logs/talos_baseline/{args.dataset_name}/"
    )
    args.max_seq_len   = config.get("train_max_len", 32768)
    _, args.max_tokens = _get_model_limits(config.get("model_id", "Qwen/Qwen3.5-4B"))

    if accelerator.is_main_process:
        for d in filter(None, [args.result_dir, args.logs_save_dir]):
            os.makedirs(d, exist_ok=True)
    accelerator.wait_for_everyone()

    model_tag    = os.path.basename(args.model_path.rstrip(os.sep))
    video_folder = args.video_folder or config.get(
        "video_folder", f"vllm_cache/{args.dataset_name}/"
    )
    video_folder = os.path.abspath(
        os.path.join(video_folder, f"talos_{model_tag}_{args.dataset_name}")
    )
    os.makedirs(video_folder, exist_ok=True)

    if accelerator.is_main_process:
        now     = datetime.now()
        log_dir = os.path.join(args.logs_save_dir, "eval", now.strftime("%Y-%m-%d"))
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, now.strftime("%H-%M-%S.log"))
        basicConfig(filename=log_path, level=INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
        sys.stdout = CustomStream(log_path, sys.stdout)

    accelerator.print(
        f"TALOS eval | model: {args.model_path} | "
        f"dataset: {args.dataset_name} | GPUs: {accelerator.num_processes}"
    )

    model, processor = load_model_and_processor(args, accelerator)
    dataset = RadiologyDataset(file_path=args.dataset_path)
    accelerator.print(f"Dataset: {len(dataset)} samples")

    main(args, dataset, model, processor, video_folder, accelerator)

    if accelerator.is_main_process:
        sys.stdout = sys.__stdout__
