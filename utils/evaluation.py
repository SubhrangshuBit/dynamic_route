#!/usr/bin/env python
# coding=utf-8

import os
import json
import shutil
import warnings
from collections import defaultdict

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from lib.prompt_file import SYSTEM_PROMPT_QA, prompts_list
from utils.utils import extract_answer, extract_answer_by_type, images_to_video, pretty_print_qa, select_slices
from utils.eval_utils import qa_family, norm_by_family, classification_metrics_per_option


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
        question_type = sample["qa"]["Question Type"]
        system_prompt = SYSTEM_PROMPT_QA + "\n\n" + prompts_list[question_type]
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
                    f"Imaging sequences: {modalities_str}.\n"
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
                    batch_video_paths.add(video_file)
                    batch_video_dirs.add(os.path.dirname(video_file))
                    content.append({"type": "video_url", "video_url": {"url": f"file://{video_file}"}})
        content.append({"type": "text", "text": f"\nQuestion: {sample['qa']['Question']}\n"})
        conversation[1]["content"] = content
        prompts.append(conversation)

    return prompts, batch_video_dirs


def strip_videos_from_prompts(prompts):
    """
    Return a copy of prompts with all video_url content items removed.

    Used for the ablation pass: the model sees identical text (context,
    sequence names, question) but no visual input. If predictions match the
    full-modality pass, the model is not using the MRI images.

    Args:
        prompts: List of chat conversations as returned by build_prompts_for_batch.

    Returns:
        text_only_prompts: Deep-copied prompts with video_url items stripped.
    """
    text_only_prompts = []
    for conversation in prompts:
        stripped_conversation = []
        for message in conversation:
            content = message.get("content")
            if isinstance(content, list):
                stripped_content = [
                    item for item in content
                    if item.get("type") != "video_url"
                ]
                stripped_conversation.append({**message, "content": stripped_content})
            else:
                stripped_conversation.append(message)
        text_only_prompts.append(stripped_conversation)
    print("\n" + "=" * 80)
    print("TEXT ONLY PROMPTS")
    print(json.dumps(text_only_prompts, indent=2, default=str))
    print("=" * 80)
    return text_only_prompts


# def print_prompt_inspection(prompts, max_preview=1):
#     """
#     Print structure and a short preview of the first few prompts (for debugging).

#     Args:
#         prompts: List of chat prompts (list of {role, content}).
#         max_preview: Number of prompts to inspect in detail.
#     """
#     print("\n" + "=" * 80)
#     print("PROMPT INSPECTION")
#     print("=" * 80)
#     for idx, prompt in enumerate(prompts[:max_preview]):
#         print(f"\n--- Prompt {idx} ---")
#         print(f"Type: {type(prompt)}")
#         print(f"Structure: {json.dumps(prompt, indent=2, default=str)}")
#         for msg in prompt:
#             content = msg.get("content", None)
#             if isinstance(content, str):
#                 print("Content is STRING (1 item)")
#                 continue
#             if not isinstance(content, list):
#                 print(f"Unknown content type: {type(content)}")
#                 continue
#             print(f"Number of content items: {len(content)}")
#             for i, item in enumerate(content):
#                 if not isinstance(item, dict):
#                     continue
#                 ctype = item.get("type", "unknown")
#                 if ctype == "text":
#                     text = item.get("text", "")
#                     print(f"  [{i}] text: {text.replace(chr(10), ' ')[:80]}...")
#                 elif ctype == "video_url":
#                     url = (item.get("video_url") or {}).get("url", "")
#                     print(f"  [{i}] video_url: {url}")
#     print("=" * 80 + "\n")


# =============================================================================
# Video ablation verification
# =============================================================================

def run_video_ablation(llm, prompts, batch, sampling_params, preds_with_video, save_dir, start_idx):
    """
    Run a text-only inference pass and compare against full-modality predictions.

    For each sample, records whether removing MRI videos changes the prediction.

    For each sample, records whether removing MRI videos changes the prediction.
    Prints a per-sample breakdown and aggregate statistics. Results are written
    to <save_dir>/ablation_results.jsonl (appended, one JSON object per sample).

    A high image_invariance_rate (predictions unchanged without MRI) indicates
    the model is solving the task from language/question priors alone and is not
    using visual features — a critical failure mode for radiology VLMs.

    Args:
        llm: vLLM LLM instance (shared with main eval loop).
        prompts: Full-modality prompts for this batch (list of chat conversations).
        batch: Corresponding sample dicts (for ground-truth labels and IDs).
        sampling_params: SamplingParams (same as main eval, temperature=0).
        preds_with_video: Pre-computed predictions from the full-modality pass.
        save_dir: Directory to write ablation_results.jsonl.
        start_idx: Offset of this batch in the full dataset (for logging).

    Returns:
        ablation_records (list[dict]): One record per sample with keys:
            id, ground_truth, pred_with_video, pred_without_video,
            prediction_changed, correct_with_video, correct_without_video.
    """
    text_only_prompts = strip_videos_from_prompts(prompts)
    text_only_outputs = run_batch_inference(llm, text_only_prompts, sampling_params)

    ablation_records = []
    n_changed = 0
    n_correct_with    = 0
    n_correct_without = 0

    print("\n" + "=" * 80)
    print(f"VIDEO ABLATION — batch starting at idx {start_idx}")
    print(f"{'ID':<20} {'GT':<4} {'w/ video':<10} {'w/o video':<12} {'changed?':<10} {'video helps?'}")
    print("-" * 80)

    os.makedirs(save_dir, exist_ok=True)
    ablation_path = os.path.join(save_dir, "ablation_results.jsonl")

    for sample, pred_with, text_output in zip(batch, preds_with_video, text_only_outputs):
        ground_truth    = sample["qa"]["Answer"]
        pred_without    = extract_answer_by_type(
            completion=text_output.outputs[0].text,
            question_type_id=sample["qa"].get("Question Type ID"),
            question_type=sample["qa"].get("Question Type"),
        ) or "unknown"
        prediction_changed    = pred_with != pred_without
        correct_with_video    = pred_with    == ground_truth
        correct_without_video = pred_without == ground_truth

        if prediction_changed:
            n_changed += 1
        if correct_with_video:
            n_correct_with += 1
        if correct_without_video:
            n_correct_without += 1

        # "video helps" = correct with video but wrong without
        video_helps = correct_with_video and not correct_without_video
        video_hurts = not correct_with_video and correct_without_video

        flag = ""
        if video_helps:
            flag = "✓ HELPS"
        elif video_hurts:
            flag = "✗ HURTS"
        elif prediction_changed:
            flag = "~ changed"

        print(
            f"{str(sample['id']):<20} {ground_truth:<4} {pred_with:<10} "
            f"{pred_without:<12} {'YES' if prediction_changed else 'no':<10} {flag}"
        )

        record = {
            "id":                    sample["id"],
            "ground_truth":          ground_truth,
            "pred_with_video":       pred_with,
            "pred_without_video":    pred_without,
            "prediction_changed":    prediction_changed,
            "correct_with_video":    correct_with_video,
            "correct_without_video": correct_without_video,
            "video_helps":           video_helps,
            "video_hurts":           video_hurts,
        }
        ablation_records.append(record)

        with open(ablation_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    n = len(batch)
    image_invariance_rate = (n - n_changed) / n if n > 0 else 0.0
    acc_with    = n_correct_with    / n if n > 0 else 0.0
    acc_without = n_correct_without / n if n > 0 else 0.0

    print("-" * 80)
    print(f"  Samples:                  {n}")
    print(f"  Predictions unchanged:    {n - n_changed}/{n}  ({image_invariance_rate:.1%})")
    print(f"  Acc with video:           {acc_with:.4f}")
    print(f"  Acc without video:        {acc_without:.4f}")
    print(f"  Acc delta (with - w/o):   {acc_with - acc_without:+.4f}")
    if image_invariance_rate > 0.9:
        print(
            "\n  ⚠  HIGH IMAGE INVARIANCE — model is answering from text priors.\n"
            "     Fine-tuning on this task may not improve visual grounding."
        )
    print("=" * 80 + "\n")

    return ablation_records


# =============================================================================
# Inference and metrics
# =============================================================================

def _resolve_lora_to_merged_path(model_name_or_path, config):
    """
    Resolve one or more LoRA adapters to a merged checkpoint path.

    - If given a single PEFT/LoRA checkpoint (string), merge with base model and
      return path to merged checkpoint (backwards compatible).
    - If given a list/tuple of adapter paths, merge them using PEFT's
      add_weighted_adapter (TIES / DARE-TIES) and return the merged checkpoint.
    - If the input does not look like a PEFT/LoRA checkpoint, return as-is.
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

    if len(adapter_paths) == 1 and not isinstance(model_name_or_path, (list, tuple)):
        merged_dir = first_path.rstrip(os.sep) + "-merged"
    else:
        suffix = f"-merged-{combination_type}"
        merged_dir = first_path.rstrip(os.sep) + suffix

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
        else:
            if len(weights) != len(adapter_names):
                raise ValueError("Length of lora_merge_weights must match number of adapters")

        merged_adapter_name = combination_type
        peft_model.add_weighted_adapter(
            adapter_names,
            weights,
            merged_adapter_name,
            combination_type=combination_type,
            density=density,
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


def compute_qa_metrics(ground_truths, predictions, question_type_ids=None,
                       question_types=None):
    """
    Question-type-aware evaluation: normalise predictions and references by
    their evaluation family, compute accuracy + per-option P/R/F1, and
    optionally break down by question type and family.

    Args:
        ground_truths: List of gold answers (raw strings).
        predictions:   List of predicted answers (raw strings, same length).
        question_type_ids: Optional list of int type IDs (one per sample).
        question_types:    Optional list of string type names (one per sample).

    Returns:
        (overall_dict, summary_dict)
        overall_dict  : {"accuracy", "macro_precision", "macro_recall", "macro_f1"}
        summary_dict  : detailed breakdown with per-type and per-family stats.
    """
    N = len(predictions)
    if len(ground_truths) != N:
        raise ValueError(
            f"predictions/ground_truths length mismatch: {N} vs {len(ground_truths)}"
        )

    # Resolve families
    if question_type_ids is not None:
        families = [qa_family(qtid) for qtid in question_type_ids]
    elif question_types is not None:
        families = [qa_family(qt) for qt in question_types]
    else:
        families = ["letter_choice"] * N

    # Normalise answers by family
    pred_norms, ref_norms, correct = [], [], []
    for p, gt, fam in zip(predictions, ground_truths, families):
        pn = norm_by_family(p, fam)
        rn = norm_by_family(gt, fam)
        pred_norms.append(pn)
        ref_norms.append(rn)
        correct.append(float(pn == rn))

    accuracy = float(np.mean(correct)) if N else 0.0
    option_wise, macro_overall = classification_metrics_per_option(
        pred_norms, ref_norms,
    )

    overall = {
        "accuracy":        accuracy,
        "macro_precision": macro_overall["macro_precision"],
        "macro_recall":    macro_overall["macro_recall"],
        "macro_f1":        macro_overall["macro_f1"],
    }

    # ── Per-question-type breakdown ───────────────────────────────────────
    per_type = {}
    qtypes_list = question_type_ids or question_types
    if qtypes_list is not None:
        type_groups = defaultdict(list)
        for i, qt in enumerate(qtypes_list):
            type_groups[qt].append(i)

        for qt, indices in sorted(type_groups.items(), key=lambda x: str(x[0])):
            qt_preds = [pred_norms[i] for i in indices]
            qt_refs  = [ref_norms[i]  for i in indices]
            qt_corr  = [correct[i]    for i in indices]
            qt_acc   = float(np.mean(qt_corr)) if qt_corr else 0.0
            qt_option, qt_macro = classification_metrics_per_option(qt_preds, qt_refs)
            per_type[qt] = {
                "n_samples":       len(indices),
                "accuracy":        qt_acc,
                "macro_precision": qt_macro["macro_precision"],
                "macro_recall":    qt_macro["macro_recall"],
                "macro_f1":        qt_macro["macro_f1"],
                "option_wise":     qt_option,
            }

    # ── Per-family breakdown ──────────────────────────────────────────────
    per_family = {}
    fam_groups = defaultdict(list)
    for i, fam in enumerate(families):
        fam_groups[fam].append(i)
    for fam, indices in sorted(fam_groups.items()):
        fam_corr = [correct[i] for i in indices]
        fam_preds = [pred_norms[i] for i in indices]
        fam_refs  = [ref_norms[i]  for i in indices]
        fam_acc   = float(np.mean(fam_corr)) if fam_corr else 0.0
        _, fam_macro = classification_metrics_per_option(fam_preds, fam_refs)
        per_family[fam] = {
            "n_samples":       len(indices),
            "accuracy":        fam_acc,
            "macro_precision": fam_macro["macro_precision"],
            "macro_recall":    fam_macro["macro_recall"],
            "macro_f1":        fam_macro["macro_f1"],
        }

    summary = {
        "overall":     overall,
        "option_wise": option_wise,
        "per_type":    per_type,
        "per_family":  per_family,
    }
    return overall, summary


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


def save_ablation_summary(ablation_records, save_dir):
    """
    Aggregate all per-sample ablation records and write a summary JSON.

    Computes overall image_invariance_rate, per-class breakdown, and
    accuracy delta (with_video - without_video). Printed to stdout and saved
    to <save_dir>/ablation_summary.json.
    """
    if not ablation_records:
        return

    n = len(ablation_records)
    n_changed         = sum(1 for r in ablation_records if r["prediction_changed"])
    n_correct_with    = sum(1 for r in ablation_records if r["correct_with_video"])
    n_correct_without = sum(1 for r in ablation_records if r["correct_without_video"])
    n_helps           = sum(1 for r in ablation_records if r["video_helps"])
    n_hurts           = sum(1 for r in ablation_records if r["video_hurts"])

    # Per ground-truth class breakdown
    from collections import defaultdict
    per_class = defaultdict(lambda: {"n": 0, "changed": 0, "helps": 0, "hurts": 0})
    for r in ablation_records:
        gt = r["ground_truth"]
        per_class[gt]["n"]       += 1
        per_class[gt]["changed"] += int(r["prediction_changed"])
        per_class[gt]["helps"]   += int(r["video_helps"])
        per_class[gt]["hurts"]   += int(r["video_hurts"])

    summary = {
        "n_samples":               n,
        "n_ablation_samples":      n,
        "n_predictions_changed":   n_changed,
        "image_invariance_rate":   round((n - n_changed) / n, 4),
        "acc_with_video":          round(n_correct_with    / n, 4),
        "acc_without_video":       round(n_correct_without / n, 4),
        "acc_delta":               round((n_correct_with - n_correct_without) / n, 4),
        "n_video_helps":           n_helps,
        "n_video_hurts":           n_hurts,
        "per_class": {
            cls: {
                "n":                    v["n"],
                "changed":              v["changed"],
                "invariance_rate":      round((v["n"] - v["changed"]) / v["n"], 4) if v["n"] else 0,
                "video_helps":          v["helps"],
                "video_hurts":          v["hurts"],
            }
            for cls, v in sorted(per_class.items())
        },
    }

    print("\n" + "=" * 80)
    print("VIDEO ABLATION — FINAL SUMMARY")
    print("=" * 80)
    print(f"  Ablation samples:         {n}")
    print(f"  Predictions unchanged:    {n - n_changed}/{n}  ({summary['image_invariance_rate']:.1%})")
    print(f"  Acc with video:           {summary['acc_with_video']:.4f}")
    print(f"  Acc without video:        {summary['acc_without_video']:.4f}")
    print(f"  Acc delta (with - w/o):   {summary['acc_delta']:+.4f}")
    print(f"  Video helps (correct↑):   {n_helps}")
    print(f"  Video hurts (correct↓):   {n_hurts}")
    print("\n  Per-class breakdown:")
    for cls, v in summary["per_class"].items():
        print(f"    {cls}: invariance={v['invariance_rate']:.1%}  helps={v['video_helps']}  hurts={v['video_hurts']}")
    if summary["image_invariance_rate"] > 0.9:
        print(
            "\n  ⚠  HIGH IMAGE INVARIANCE (>90%) — model is answering from text priors.\n"
            "     Fine-tuning on this task is unlikely to improve visual grounding."
        )
    elif summary["acc_delta"] <= 0:
        print("\n  ⚠  Videos not helping (acc_delta ≤ 0) — check visual encoder or prompt format.")
    print("=" * 80 + "\n")

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "ablation_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)
    print(f"Saved ablation summary: {path}")
    return summary


def cleanup_video_dirs(dirs):
    """Remove temporary video directories. Logs warnings on failure."""
    for dpath in dirs:
        try:
            if os.path.exists(dpath):
                shutil.rmtree(dpath)
        except OSError as e:
            warnings.warn(f"Failed to remove temporary video directory {dpath}: {e}")

