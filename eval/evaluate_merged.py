#!/usr/bin/env python
# coding=utf-8
"""
NACC-style radiology QA evaluation for merged LoRA adapters using
HuggingFace Transformers + Accelerate (same environment as training).

Multiple LoRA adapters are merged inline using PEFT's add_weighted_adapter
with a configurable combination algorithm (linear, ties, dare_ties,
dare_linear). All merge parameters are read from merge_config.yml and
can be overridden via CLI.

Pipeline mirrors evaluate.py:
  1. Distribute dataset indices evenly across ranks.
  2. Each rank builds prompts and runs model.generate() independently.
  3. Results are gathered to rank-0 for metrics and saving.

Workflow
--------
    accelerate launch eval/evaluate_merged.py          # uses merge_config.yml
    accelerate launch eval/evaluate_merged.py \\
        --lora_path ckpt1 ckpt2 ckpt3 \\
        --combination_type dare_ties
"""

import math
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
from accelerate import Accelerator
from accelerate.utils import gather_object
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

from lib.dataset import RadiologyDataset
from lib.trainer import build_video_content
from utils.io import load_config, CustomStream, pretty_print_qa, seed_everything
from utils.text import extract_answer_by_type
from utils.metrics import compute_metrics, compute_qa_metrics, compute_clinical_metrics
from utils.lora import _get_model_limits, _extract_lora_tag, _normalize_task_vectors, _apply_scope_lambda


# =============================================================================
# Model loading
# =============================================================================

def load_model_and_processor(args, accelerator):
    """
    Load base model, merge LoRA adapters with the configured algorithm,
    then prepare with Accelerator.

    Supports:
      - Single adapter   : merge_and_unload() via PEFT.
      - Multiple adapters: PEFT add_weighted_adapter with combination_type
                           (linear, ties, dare_ties, dare_linear) + density
                           + weights, then merge_and_unload().

    Model is loaded on CPU first; accelerator.prepare() places it on the
    correct device(s) according to the DeepSpeed / distributed config.

    Returns:
        (model, processor)
    """
    model_id = args.model_name

    accelerator.print(f"Loading base model: {model_id} ...")
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    lora_paths = [os.path.abspath(os.path.expanduser(p)) for p in args.lora_path]
    accelerator.print(
        f"Merging {len(lora_paths)} LoRA adapter(s) "
        f"[combination_type={args.combination_type!r}  "
        f"density={args.lora_merge_density}] ..."
    )

    if len(lora_paths) == 1:
        model = PeftModel.from_pretrained(model, lora_paths[0])
    else:
        model = PeftModel.from_pretrained(model, lora_paths[0], adapter_name="adapter_0")
        adapter_names = ["adapter_0"]
        for idx, apath in enumerate(lora_paths[1:], start=1):
            name = f"adapter_{idx}"
            model.load_adapter(apath, adapter_name=name)
            adapter_names.append(name)

        weights = list(args.lora_merge_weights) if args.lora_merge_weights else [1.0] * len(adapter_names)
        if len(weights) != len(adapter_names):
            raise ValueError(
                f"--lora_merge_weights has {len(weights)} entries "
                f"but {len(adapter_names)} adapters were given."
            )

        # ── Optional: equalise per-layer ‖ΔW‖_F before merging ───────────────
        if getattr(args, "normalize_task_vectors", False):
            accelerator.print("[merge] Normalizing task vectors ...")
            _normalize_task_vectors(model, adapter_names)

        model.add_weighted_adapter(
            adapters=adapter_names,
            weights=weights,
            adapter_name="merged_adapter",
            combination_type=args.combination_type,
            density=args.lora_merge_density,
        )
        model.set_adapter("merged_adapter")

        # ── Optional: per-scope lambda scaling after merging ──────────────────
        scope_lambda = getattr(args, "scope_lambda", None)
        if scope_lambda:
            accelerator.print(f"[merge] Applying scope lambda: {scope_lambda} ...")
            _apply_scope_lambda(model, "merged_adapter", scope_lambda)

    accelerator.print("Merging LoRA weights into base model ...")
    model = model.merge_and_unload()

    # Mirror training's processor configuration (lib/model.py)
    processor.model_max_length = args.max_seq_len
    processor.padding_side = "right"

    # Prepare places the model on accelerator.device and wraps with DeepSpeed
    model = accelerator.prepare(model)
    model.eval()
    accelerator.print("Model ready.")
    return model, processor


# =============================================================================
# Prompt building  (mirrors evaluate.py / trainer.py's build_video_content)
# =============================================================================

def build_prompts_for_batch(batch, args, video_folder):
    """
    Build chat prompts for one batch using build_video_content from trainer.py.

    Returns:
        prompts                  : List[List[dict]]
        video_paths_per_sample   : List[List[str]]
        video_metadata_per_sample: List[List[VideoMetadata]]
        batch_video_dirs         : set[str]  (for cleanup)
    """
    from lib.prompts import SYSTEM_PROMPT_QA, prompts_list

    prompts, video_paths_per_sample, video_metadata_per_sample = [], [], []
    batch_video_dirs = set()
    temporal_merge_size = getattr(args, "temporal_merge_size", 2)

    for sample in batch:
        question_type = sample["qa"]["Question Type"]
        system_prompt = SYSTEM_PROMPT_QA + "\n\n" + prompts_list[question_type]

        content_chunks, video_paths, video_metadata = build_video_content(
            example=sample,
            sample_key="full_modality_images",
            context=sample["clinical_context"],
            num_slice=args.max_num_slices,
            img_size=args.img_size,
            video_folder=video_folder,
            temporal_merge_size=temporal_merge_size,
        )

        path_iter = iter(video_paths)
        for item in content_chunks:
            if item.get("type") == "video":
                path = next(path_iter, None)
                if path:
                    item["_path"] = os.path.abspath(path)

        prompts.append([
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": content_chunks},
        ])
        video_paths_per_sample.append(video_paths)
        video_metadata_per_sample.append(video_metadata)
        for p in video_paths:
            batch_video_dirs.add(os.path.dirname(p))

    return prompts, video_paths_per_sample, video_metadata_per_sample, batch_video_dirs


# =============================================================================
# Inference
# =============================================================================

def run_batch_inference(model, processor, prompts, video_paths_per_sample,
                        video_metadata_per_sample, generation_config, device):
    """
    Run model.generate() on a list of chat prompts, one sample at a time.

    Processes samples individually to avoid cross-sample padding issues with
    variable-length multimodal inputs.

    Returns:
        List of decoded output strings (one per prompt).
    """
    raw_model = model.module if hasattr(model, "module") else model

    outputs = []
    for prompt, video_paths, video_metadata in zip(
        prompts, video_paths_per_sample, video_metadata_per_sample
    ):
        text = processor.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        proc_kwargs = dict(text=[text], return_tensors="pt", do_sample_frames=False)
        if video_paths:
            valid = [(p, m) for p, m in zip(video_paths, video_metadata) if p]
            if valid:
                valid_paths, valid_meta = zip(*valid)
                proc_kwargs["videos"] = [list(valid_paths)]
                proc_kwargs["video_metadata"] = [list(valid_meta)]

        inputs = processor(**proc_kwargs).to(device)

        with torch.no_grad():
            output_ids = raw_model.generate(**inputs, **generation_config)

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        decoded = processor.decode(new_tokens, skip_special_tokens=True)
        outputs.append(decoded)

    return outputs


# =============================================================================
# Results saving  (rank-0 only)
# =============================================================================

def save_all_results(all_results, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "all_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=4)
    return path


def cleanup_video_dirs(dirs):
    for dpath in dirs:
        try:
            if os.path.exists(dpath):
                shutil.rmtree(dpath)
        except OSError as e:
            warnings.warn(f"Failed to remove {dpath}: {e}")


# =============================================================================
# Main evaluation loop
# =============================================================================

def main(args, dataset, model, processor, video_folder, accelerator):
    """
    Distributed evaluation loop (mirrors evaluate.py).

    Dataset is split into contiguous chunks, one per rank. Each rank processes
    its chunk independently. After all batches, results are gathered to rank-0
    for final metrics and saving.
    """
    total_samples = len(dataset)
    num_proc      = accelerator.num_processes
    rank          = accelerator.process_index

    # ── Per-rank dataset slice ────────────────────────────────────────────────
    per_process = math.ceil(total_samples / num_proc)
    local_start = rank * per_process
    local_end   = min(local_start + per_process, total_samples)

    # Save directory encodes the merge algorithm, adapter tags, and eval dataset
    adapter_tags = "_".join(_extract_lora_tag(p) for p in args.lora_path)
    merge_tag    = f"{args.combination_type}_{adapter_tags}"
    save_dir = os.path.join(
        args.result_dir,
        args.model_name.split("/")[-1] + "_merged",
        merge_tag,
        args.dataset_name,
    )

    # Generation config — greedy decoding for deterministic, reproducible outputs.
    generation_config = dict(
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.05,
        max_new_tokens=min(64, args.max_tokens),
    )

    # ── Per-rank accumulators ─────────────────────────────────────────────────
    local_predictions, local_ground_truths = [], []
    local_question_type_ids, local_question_types = [], []
    local_results  = []
    all_video_dirs = set()

    batch_size = 128   # per rank; effective global batch = batch_size * num_proc

    accelerator.print(
        f"Rank {rank}/{num_proc}: samples [{local_start}, {local_end}) "
        f"({local_end - local_start} samples)"
    )

    for b_start in range(local_start, local_end, batch_size):
        b_end = min(b_start + batch_size, local_end)

        batch = []
        batch_path_labels = []
        for idx in range(b_start, b_end):
            s = dataset[idx]
            if s is not None:
                batch.append(s)
                pl = (dataset.path_labels[idx]
                      if (hasattr(dataset, "path_labels") and dataset.path_labels) else "")
                batch_path_labels.append(pl)
        if not batch:
            continue

        prompts, vp, vm, batch_video_dirs = build_prompts_for_batch(batch, args, video_folder)
        all_video_dirs.update(batch_video_dirs)

        response_texts = run_batch_inference(
            model, processor, prompts, vp, vm, generation_config, accelerator.device
        )

        batch_preds, batch_gts = [], []
        for idx, (response_text, sample, path_label) in enumerate(zip(response_texts, batch, batch_path_labels)):
            qt_id = sample["qa"].get("Question Type ID", 0)
            qt    = sample["qa"].get("Question Type", "")
            pred  = extract_answer_by_type(
                completion=response_text,
                question_type_id=qt_id,
                question_type=qt,
            ) or "unknown"

            if accelerator.is_main_process:
                pretty_print_qa(
                    prompt_text=json.dumps(prompts[idx], indent=2, default=str),
                    model_output=response_text,
                    prediction=pred,
                    header=f"Sample {sample['id']} | rank={rank} | type={qt_id} ({qt})",
                )

            local_predictions.append(pred)
            local_ground_truths.append(sample["qa"]["Answer"])
            local_question_type_ids.append(qt_id)
            local_question_types.append(qt)
            batch_preds.append(pred)
            batch_gts.append(sample["qa"]["Answer"])
            local_results.append({
                "id":                   sample["id"],
                "clinical_context":     sample["clinical_context"],
                "full_modality_images": list(sample["full_modality_images"].keys()),
                "source":               sample["qa"].get("Source Variable"),
                "question_type_id":     qt_id,
                "question_type":        qt,
                "question":             sample["qa"]["Question"],
                "answer":               sample["qa"]["Answer"],
                "path_label":           path_label,
                "response":             response_text,
                "prediction":           pred,
            })

        batch_metrics = compute_metrics(batch_gts, batch_preds)
        accelerator.print(
            f"[rank {rank}] batch [{b_start},{b_end}): "
            f"acc={batch_metrics['accuracy']:.4f}  f1={batch_metrics['f1']:.4f}"
        )

    # ── Gather results from all ranks ─────────────────────────────────────────
    accelerator.wait_for_everyone()

    all_preds_gathered   = gather_object(local_predictions)
    all_gts_gathered     = gather_object(local_ground_truths)
    all_qt_ids_gathered  = gather_object(local_question_type_ids)
    all_qt_gathered      = gather_object(local_question_types)
    all_results_gathered = gather_object(local_results)

    # ── Rank-0: metrics + saving ──────────────────────────────────────────────
    if accelerator.is_main_process:
        predictions           = all_preds_gathered
        ground_truths         = all_gts_gathered
        all_question_type_ids = all_qt_ids_gathered
        all_question_types    = all_qt_gathered
        all_results           = all_results_gathered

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

        all_path_labels = [r.get("path_label", "") for r in all_results]
        clinical_metrics = compute_clinical_metrics(
            ground_truths, predictions, all_path_labels
        )
        print(f"\n  Balanced accuracy:  {clinical_metrics['balanced_accuracy']:.4f}")
        print(f"  Normal   accuracy:  {clinical_metrics['normal_accuracy']:.4f}"
              f"  (n={clinical_metrics['n_normal']})")
        print(f"  Abnormal accuracy:  {clinical_metrics['abnormal_accuracy']:.4f}"
              f"  (n={clinical_metrics['n_abnormal']})")

        qa_metrics_combined = {
            "raw_metrics":      final_metrics,
            "qa_metrics":       qa_overall,
            "qa_summary":       qa_summary,
            "clinical_metrics": clinical_metrics,
        }
        os.makedirs(save_dir, exist_ok=True)
        qa_path = os.path.join(save_dir, "qa_metrics.json")
        with open(qa_path, "w", encoding="utf-8") as f:
            json.dump(qa_metrics_combined, f, ensure_ascii=False, indent=4, default=str)
        print(f"Saved QA metrics: {qa_path}")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    accelerator.wait_for_everyone()
    cleanup_video_dirs(all_video_dirs)


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    # Accelerator must be created before any other distributed/CUDA work
    accelerator = Accelerator()

    parser = argparse.ArgumentParser(
        description="Distributed multimodal NACC QA evaluation for merged LoRA adapters."
    )
    parser.add_argument("--config",              type=str,   default="merge_config.yml")
    parser.add_argument("--model_name",          type=str,   default=None)
    parser.add_argument("--lora_path",           type=str,   nargs="+", default=None,
                        help="One or more LoRA adapter paths to merge (overrides config).")
    parser.add_argument("--combination_type",    type=str,   default=None,
                        help="Merge algorithm: linear | ties | dare_ties | dare_linear (overrides config).")
    parser.add_argument("--lora_merge_density",  type=float, default=None,
                        help="Density for ties/dare_ties pruning (overrides config).")
    parser.add_argument("--lora_merge_weights",  type=float, nargs="+", default=None,
                        help="Per-adapter weights (overrides config).")
    parser.add_argument("--dataset_name",        type=str,   default=None)
    parser.add_argument("--dataset_path",        type=str,   default=None)
    parser.add_argument("--max_num_slices",      type=int,   default=None)
    parser.add_argument("--img_size",            type=int,   default=None)
    parser.add_argument("--logs_save_dir",       type=str,   default=None)
    parser.add_argument("--result_dir",          type=str,   default=None)
    parser.add_argument("--save_dir",            type=str,   default=None)
    parser.add_argument("--video_folder",        type=str,   default=None)
    parser.add_argument("--hf_token",            type=str,   default=None,
                        help="HuggingFace read token (overrides config hf_read_token).")
    args = parser.parse_args()

    config = load_config(args.config) if os.path.isfile(args.config) else {}
    seed = config.get("seed", 42)
    seed_everything(seed)

    hf_token = args.hf_token or config.get("hf_read_token") or os.environ.get("HF_TOKEN")
    if hf_token:
        hf_login(token=hf_token)

    args.model_name = args.model_name or config.get("model_id", "Qwen/Qwen3-VL-8B-Instruct")

    # ── Resolve LoRA paths (CLI overrides config) ─────────────────────────────
    if args.lora_path is None:
        lora_cfg = config.get("lora_path")
        if not lora_cfg:
            print("ERROR: No lora_path provided via --lora_path or config.", file=sys.stderr)
            sys.exit(1)
        # load_config already resolves ${experiment_name} / ${dataset_name} via Template
        args.lora_path = lora_cfg if isinstance(lora_cfg, list) else [lora_cfg]

    # ── Resolve merge algorithm params (CLI overrides config) ─────────────────
    args.combination_type      = args.combination_type   or config.get("lora_merge_combination_type", "linear")
    args.lora_merge_density    = args.lora_merge_density if args.lora_merge_density is not None \
                                 else config.get("lora_merge_density", 0.2)
    if args.lora_merge_weights is None:
        cfg_weights = config.get("lora_merge_weights")
        args.lora_merge_weights = cfg_weights  # None means equal weights; resolved in load_model
    args.normalize_task_vectors = config.get("lora_normalize_task_vectors", False)
    args.scope_lambda           = config.get("lora_scope_lambda")        # None → skip

    # ── Dataset + paths ───────────────────────────────────────────────────────
    args.dataset_name   = args.dataset_name   or config.get("dataset_name", "Hemorrhage")
    args.dataset_path   = args.dataset_path   or config.get("test_dataset_path")
    args.img_size       = args.img_size       or config.get("img_size", 128)
    args.max_num_slices = args.max_num_slices or config.get("num_slice", 256)
    args.temporal_merge_size = config.get("temporal_merge_size", 2)  # bug fix: read from config

    args.save_dir      = args.save_dir      or config.get("save_dir")
    args.logs_save_dir = args.logs_save_dir or config.get("logs_save_dir")
    args.result_dir    = args.result_dir    or config.get("result_dir")
    args.max_seq_len   = config.get("train_max_len", 32768)

    if accelerator.is_main_process:
        for d in [args.save_dir, args.logs_save_dir, args.result_dir]:
            os.makedirs(d, exist_ok=True)
    accelerator.wait_for_everyone()

    # ── Video folder (scoped by merge tag so runs don't share temp files) ─────
    # dataset_name MUST be part of the tag: concurrent jobs for different datasets
    # use the same adapter paths and combination_type, so without it they land in
    # the same directory and cleanup_video_dirs from the first job to finish
    # deletes temp files the other job is still reading.
    adapter_tags = "_".join(_extract_lora_tag(p) for p in args.lora_path)
    merge_tag    = f"{args.combination_type}_{args.dataset_name}_{adapter_tags}"
    video_folder = args.video_folder or config.get("video_folder")
    video_folder = os.path.abspath(os.path.expanduser(
        os.path.join(video_folder, merge_tag)
    ))
    os.makedirs(video_folder, exist_ok=True)
    args.video_folder = video_folder

    # ── Logging: rank-0 only ──────────────────────────────────────────────────
    if accelerator.is_main_process:
        time = datetime.now()
        log_dir  = os.path.join(args.logs_save_dir, "eval", time.strftime("%Y-%m-%d"))
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, time.strftime("%H-%M-%S.log"))
        basicConfig(filename=log_path, level=INFO, format="%(asctime)s - %(levelname)s - %(message)s")
        sys.stdout = CustomStream(log_path, sys.stdout)

    accelerator.print(
        f"Model: {args.model_name} | Dataset: {args.dataset_name} "
        f"| Slices: {args.max_num_slices} | GPUs: {accelerator.num_processes} "
        f"| Merge: {args.combination_type} ({len(args.lora_path)} adapters)"
    )

    _, max_tokens   = _get_model_limits(args.model_name)
    args.max_tokens = max_tokens

    model, processor = load_model_and_processor(args, accelerator)

    dataset = RadiologyDataset(file_path=args.dataset_path)
    accelerator.print(f"Dataset: {len(dataset)} samples")

    main(args, dataset, model, processor, video_folder, accelerator)

    if accelerator.is_main_process:
        sys.stdout = sys.__stdout__
