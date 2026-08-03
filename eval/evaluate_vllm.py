#!/usr/bin/env python
# coding=utf-8

import os
import sys
import json
import glob
import shutil
import queue
import threading
import warnings
import argparse
import traceback
import time as time_module
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from logging import INFO, basicConfig

import torch
from huggingface_hub import login as hf_login
from vllm import LLM, SamplingParams

from lib.dataset import RadiologyDataset, is_mostly_uppercase, smart_case_report
from lib.trainer import build_video_content
from utils.io import load_config, CustomStream, seed_everything, str2bool
from utils.text import extract_answer_by_type
from utils.metrics import compute_metrics, compute_qa_metrics, compute_clinical_metrics
from utils.lora import get_lora_request, resolve_lora_to_merged_path, _get_model_limits

# =============================================================================
# Prompt building  (mirrors trainer.py's build_video_content + collate_fn)
# =============================================================================


def group_rows_by_study(dataset):
    """
    Group dataset row indices by study ID, preserving first-seen order.
    """
    groups, order = {}, []
    for idx in range(len(dataset)):
        sid = dataset.data[idx].get("ID")
        if sid not in groups:
            groups[sid] = []
            order.append(sid)
        groups[sid].append(idx)
    return [(sid, groups[sid]) for sid in order]


def _to_vllm_content(content_chunks, video_paths):
    """Rewrite each {"type": "video"} placeholder into a vLLM video_url chunk."""
    path_iter, content = iter(video_paths), []
    for item in content_chunks:
        if item.get("type") == "video":
            path = next(path_iter, None)
            if not path:
                continue
            content.append({"type": "video_url", "video_url": {"url": f"file://{os.path.abspath(path)}"}})
        else:
            content.append(item)
    return content


def _row_context(row):
    """Clinical context for one row, exactly as RadiologyDataset.__getitem__ builds it."""
    context = row["conversations"][0]["value"]
    if is_mostly_uppercase(context):
        context = smart_case_report(context)
    return context.strip()


def build_prompts_for_study(dataset, row_idxs, args, video_folder):
    """
    Load one study's volumes once, then emit one prompt per QA row of that study.
    """
    from lib.prompts import SYSTEM_PROMPT_QA, prompts_list

    t0 = time_module.perf_counter()
    base = dataset[row_idxs[0]]  # NIfTI decode — once per study, not once per question
    load_s = time_module.perf_counter() - t0

    content_chunks, video_paths, _ = build_video_content(
        example=base,
        sample_key="full_modality_images",
        context=base["clinical_context"],
        num_slice=args.max_num_slices,
        img_size=args.img_size,
        video_folder=video_folder,
        temporal_merge_size=args.temporal_merge_size,
        collect_metadata=False,
    )

    # build_video_content appends the question as the final chunk
    # Split it off so each row can supply its own
    base_question = {"type": "text", "text": f"\nQuestion: {base['qa']['Question']}\n"}
    has_question = bool(content_chunks) and content_chunks[-1] == base_question
    media_chunks = content_chunks[:-1] if has_question else content_chunks
    media_content = _to_vllm_content(media_chunks, video_paths)

    base_context = base["clinical_context"]
    modality_names = list(base["full_modality_images"].keys())
    video_dir = os.path.join(video_folder, str(base["id"])) if video_paths else None
    # Drop the decoded slices now that they are on disk as mp4s
    base["full_modality_images"] = None

    has_path_labels = bool(getattr(dataset, "path_labels", None))
    prompts, samples = [], []
    for idx in row_idxs:
        row = dataset.data[idx]
        qa = row["QAs"][0]
        content = list(media_content)

        # Contexts are per-study in every current dataset, but rebuild the head
        # chunk if a row disagrees so the prompt still matches the row-by-row path.
        context = _row_context(row)
        if context != base_context and content and content[0].get("type") == "text":
            head = content[0]["text"]
            if head.startswith(base_context):
                content[0] = {"type": "text", "text": context + head[len(base_context) :]}

        if has_question:
            content.append({"type": "text", "text": f"\nQuestion: {qa['Question']}\n"})

        system_prompt = SYSTEM_PROMPT_QA + "\n\n" + prompts_list[qa["Question Type"]]
        prompts.append([{"role": "system", "content": system_prompt}, {"role": "user", "content": content}])
        samples.append(
            {
                "row_idx": idx,
                "id": base["id"],
                "qa": qa,
                "clinical_context": context,
                "modality_names": modality_names,
                "path_label": dataset.path_labels[idx] if has_path_labels else "",
            }
        )

    return {
        "prompts": prompts,
        "samples": samples,
        "row_idxs": list(row_idxs),
        "video_dir": video_dir,
        "load_s": load_s,
        "build_s": time_module.perf_counter() - t0 - load_s,
    }


def _safe_build_prompts_for_study(dataset, sid, row_idxs, args, video_folder):
    """build_prompts_for_study with per-study error isolation."""
    try:
        return build_prompts_for_study(dataset, row_idxs, args, video_folder)
    except Exception as e:  # noqa: one bad study must not kill the eval
        print(f"WARNING: study {sid} failed preprocessing: {e}")
        traceback.print_exc()
        return {
            "prompts": [],
            "samples": [],
            "row_idxs": list(row_idxs),
            "video_dir": None,
            "load_s": 0.0,
            "build_s": 0.0,
        }


def start_study_producer(dataset, groups, args, video_folder, out_queue, stop_event):
    """
    Run study preprocessing in a background pool, feeding out_queue in order.
    """

    def producer():
        try:
            with ThreadPoolExecutor(max_workers=args.num_workers, thread_name_prefix="prep") as pool:
                in_flight, group_iter, exhausted = deque(), iter(groups), False
                while not stop_event.is_set():
                    while not exhausted and len(in_flight) < args.num_workers + args.prefetch:
                        try:
                            sid, row_idxs = next(group_iter)
                        except StopIteration:
                            exhausted = True
                            break
                        in_flight.append(
                            pool.submit(_safe_build_prompts_for_study, dataset, sid, row_idxs, args, video_folder)
                        )
                    if not in_flight:
                        break
                    out_queue.put(in_flight.popleft().result())
        finally:
            out_queue.put(None)

    thread = threading.Thread(target=producer, name="study-producer", daemon=True)
    thread.start()
    return thread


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


def partial_results_dir(save_dir):
    """Directory holding per-batch partial results (for resume)."""
    return os.path.join(save_dir, "partial")


def save_batch_results(results, save_dir, batch_idx):
    """
    Write one JSON file per inference batch so a killed job keeps its progress.
    """
    pdir = partial_results_dir(save_dir)
    os.makedirs(pdir, exist_ok=True)
    path = os.path.join(pdir, f"results_batch{batch_idx:05d}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    os.replace(tmp, path)
    return path


def load_partial_results(save_dir):
    """
    Load previously saved partial batches.
    """
    results, done = [], set()
    paths = sorted(glob.glob(os.path.join(partial_results_dir(save_dir), "results_batch*.json")))
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                batch = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[Resume] WARNING: ignoring unreadable {path}: {e}")
            continue
        results.extend(batch)
        done.update(r["_row_idx"] for r in batch if "_row_idx" in r)
    return results, done, len(paths)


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
    Evaluate over the full dataset: preprocess studies in a background pool,
    run vLLM on batches of QA rows, extract answers, compute metrics and save.
    """
    if args.use_lora and args.lora_path:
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

    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.05,
        max_tokens=min(64, args.max_tokens),
        seed=args.seed,
    )

    groups = group_rows_by_study(dataset)
    n_rows = sum(len(idxs) for _, idxs in groups)
    print(
        f"Studies: {len(groups)} | QA rows: {n_rows} | rows/study: {n_rows / max(1, len(groups)):.1f} "
        f"(media is built once per study) | workers={args.num_workers} prefetch={args.prefetch} "
        f"batch_size={args.batch_size}"
    )

    # Resume
    all_results, done_rows, batch_counter = [], set(), 0
    if args.resume:
        all_results, done_rows, batch_counter = load_partial_results(save_dir)
        if done_rows:
            groups = [(sid, [i for i in idxs if i not in done_rows]) for sid, idxs in groups]
            groups = [(sid, idxs) for sid, idxs in groups if idxs]
            print(
                f"[Resume] {len(all_results)} rows already done in {batch_counter} batches; "
                f"{sum(len(i) for _, i in groups)} rows left across {len(groups)} studies"
            )

    # Producer/consumer: preprocessing runs while the GPU is busy
    result_queue = queue.Queue(maxsize=args.prefetch)
    stop_event = threading.Event()
    producer = start_study_producer(dataset, groups, args, video_folder, result_queue, stop_event)

    pending_prompts, pending_samples, pending_dirs = [], [], []
    leftover_video_dirs = set()
    gpu_s, wait_s, rows_done = 0.0, 0.0, 0
    t_start = time_module.perf_counter()

    def flush():
        """Run inference on the accumulated rows, save them, free their videos."""
        nonlocal pending_prompts, pending_samples, pending_dirs, batch_counter, gpu_s, rows_done
        if not pending_prompts:
            return

        t0 = time_module.perf_counter()
        outputs = run_batch_inference(llm, pending_prompts, sampling_params, lora_request=args.lora_request)
        gpu_s += time_module.perf_counter() - t0

        batch_results, batch_predictions, batch_ground_truths = [], [], []
        for response, sample in zip(outputs, pending_samples):
            response_text = response.outputs[0].text
            question_type_id = sample["qa"].get("Question Type ID", 0)
            question_type = sample["qa"].get("Question Type", "")
            prediction = (
                extract_answer_by_type(
                    completion=response_text,
                    question_type_id=question_type_id,
                    question_type=question_type,
                )
                or "unknown"
            )
            batch_predictions.append(prediction)
            batch_ground_truths.append(sample["qa"]["Answer"])
            batch_results.append(
                {
                    "_row_idx": sample["row_idx"],
                    "id": sample["id"],
                    "clinical_context": sample["clinical_context"],
                    "full_modality_images": sample["modality_names"],
                    "source": sample["qa"].get("Source Variable"),
                    "question_type_id": question_type_id,
                    "question_type": question_type,
                    "question": sample["qa"]["Question"],
                    "answer": sample["qa"]["Answer"],
                    "path_label": sample["path_label"],
                    "response": response_text,
                    "prediction": prediction,
                }
            )

        all_results.extend(batch_results)
        rows_done += len(batch_results)
        save_batch_results(batch_results, save_dir, batch_counter)
        batch_counter += 1

        # Videos are only needed until the rows that reference them are done.
        cleanup_video_dirs(pending_dirs)

        batch_metrics = compute_metrics(batch_ground_truths, batch_predictions)
        elapsed = time_module.perf_counter() - t_start
        print(
            f"batch {batch_counter - 1} (n={len(batch_results)}, {len(all_results)}/{n_rows} rows): "
            f"acc={batch_metrics['accuracy']:.4f}  f1={batch_metrics['f1']:.4f}  |  "
            f"gpu={gpu_s / max(elapsed, 1e-9):.0%} of wall  prep_wait={wait_s:.0f}s  "
            f"{rows_done / max(elapsed, 1e-9) * 3600:.0f} rows/h",
            flush=True,
        )
        pending_prompts, pending_samples, pending_dirs = [], [], []

    try:
        while True:
            t0 = time_module.perf_counter()
            item = result_queue.get()
            wait_s += time_module.perf_counter() - t0
            if item is None:
                break
            if not item["prompts"]:
                if item["video_dir"]:
                    leftover_video_dirs.add(item["video_dir"])
                continue

            pending_prompts.extend(item["prompts"])
            pending_samples.extend(item["samples"])
            if item["video_dir"]:
                pending_dirs.append(item["video_dir"])

            # A single study can exceed batch_size (up to 41 QA rows); flush on
            # reaching the target rather than splitting a study's prompts.
            if len(pending_prompts) >= args.batch_size:
                flush()
        flush()
    except KeyboardInterrupt:
        print("\nInterrupted — signalling preprocessing to stop; partial results are on disk.")
        stop_event.set()
        raise
    finally:
        stop_event.set()
        while not result_queue.empty():
            try:
                leftover = result_queue.get_nowait()
            except queue.Empty:
                break
            if leftover and leftover.get("video_dir"):
                leftover_video_dirs.add(leftover["video_dir"])
        producer.join(timeout=120)

    # Final metrics
    all_results.sort(key=lambda r: r.get("_row_idx", 0))
    predictions = [r["prediction"] for r in all_results]
    ground_truths = [r["answer"] for r in all_results]
    all_question_type_ids = [r.get("question_type_id", 0) for r in all_results]
    all_question_types = [r.get("question_type", "") for r in all_results]

    final_metrics = compute_metrics(ground_truths, predictions)
    print(f"FINAL Accuracy: {final_metrics['accuracy']:.4f}  F1: {final_metrics['f1']:.4f}")

    qa_overall, qa_summary = compute_qa_metrics(
        ground_truths,
        predictions,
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

    # _row_idx is bookkeeping for resume; keep it out of the published results.
    path = save_all_results([{k: v for k, v in r.items() if k != "_row_idx"} for r in all_results], save_dir)
    print(f"Saved all results: {path}")

    # Clinical metrics: use absolute Normal/Abnormal path_labels
    all_path_labels = [r.get("path_label", "") for r in all_results]
    clinical_metrics = compute_clinical_metrics(ground_truths, predictions, all_path_labels)
    print(f"\n  Balanced accuracy:  {clinical_metrics['balanced_accuracy']:.4f}")
    print(f"  Normal   accuracy:  {clinical_metrics['normal_accuracy']:.4f}  (n={clinical_metrics['n_normal']})")
    print(f"  Abnormal accuracy:  {clinical_metrics['abnormal_accuracy']:.4f}  (n={clinical_metrics['n_abnormal']})")

    qa_metrics_combined = {
        "raw_metrics": final_metrics,
        "qa_metrics": qa_overall,
        "qa_summary": qa_summary,
        "clinical_metrics": clinical_metrics,
    }
    os.makedirs(save_dir, exist_ok=True)
    qa_metrics_path = os.path.join(save_dir, "qa_metrics.json")
    with open(qa_metrics_path, "w", encoding="utf-8") as f:
        json.dump(qa_metrics_combined, f, ensure_ascii=False, indent=4, default=str)
    print(f"Saved QA metrics: {qa_metrics_path}")
    cleanup_video_dirs(leftover_video_dirs)


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multimodal NACC QA evaluation with vLLM.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--use_lora", type=str2bool, default=None)
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--max_num_slices", type=int, default=None)
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--logs_save_dir", type=str, default=None)
    parser.add_argument("--result_dir", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--video_folder", type=str, default=None)
    parser.add_argument(
        "--hf_token", type=str, default=None, help="HuggingFace read token (overrides config hf_read_token)."
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed (overrides eval_config.yml).")
    parser.add_argument(
        "--merge_lora",
        type=str2bool,
        default=None,
        help=(
            "Merge LoRA into the base weights and serve the merged checkpoint instead of "
            "vLLM's runtime LoRARequest. Required for multi-adapter evals and for exact "
            "parity with evaluate.py; writes a full merged checkpoint to disk."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=128, help="QA rows per llm.chat() call.")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help=(
            "Threads decoding NIfTIs and encoding videos ahead of the GPU. Keep at or "
            "below the job's core count (-pe omp N); each worker can hold a whole "
            "study's slices in RAM."
        ),
    )
    parser.add_argument("--prefetch", type=int, default=4, help="Preprocessed studies buffered ahead of the GPU.")
    parser.add_argument(
        "--resume",
        type=str2bool,
        default=False,
        help=(
            "Reuse per-batch partial results under <save_dir>/partial and only "
            "evaluate the rows still missing. Set False to force a clean run."
        ),
    )
    args = parser.parse_args()

    config = load_config("eval_config.yml") if os.path.isfile("eval_config.yml") else {}
    seed = args.seed if args.seed is not None else config.get("seed", 42)
    seed_everything(seed)
    args.seed = seed
    print(f"Seed: {seed}")

    hf_token = args.hf_token or config.get("hf_read_token") or os.environ.get("HF_TOKEN")
    if hf_token:
        hf_login(token=hf_token)

    args.model_name = args.model_name or config.get("model_id", "Qwen/Qwen3-VL-8B-Instruct")
    args.use_lora = args.use_lora if args.use_lora is not None else config.get("use_lora", False)
    args.merge_lora = args.merge_lora if args.merge_lora is not None else config.get("vllm_merge_lora", False)
    lora_cfg = config.get("lora_path")
    if args.lora_path is None and lora_cfg is not None:
        dataset_name = config.get("dataset_name")
        args.lora_path = (
            [p.format(dataset_name=dataset_name) for p in lora_cfg]
            if isinstance(lora_cfg, (list, tuple))
            else lora_cfg.format(dataset_name=dataset_name)
        )

    args.dataset_name = args.dataset_name or config.get("dataset_name", "Hemorrhage")
    args.dataset_path = args.dataset_path or config.get("test_dataset_path")
    args.img_size = args.img_size or config.get("img_size", 128)
    args.max_num_slices = args.max_num_slices or config.get("num_slice", 256)
    args.temporal_merge_size = config.get("temporal_merge_size", 2)

    args.save_dir = args.save_dir or config.get("save_dir")
    args.logs_save_dir = args.logs_save_dir or config.get("logs_save_dir")
    args.result_dir = args.result_dir or config.get("result_dir")
    for d in [args.save_dir, args.logs_save_dir, args.result_dir]:
        os.makedirs(d, exist_ok=True)

    video_folder = args.video_folder or config.get("video_folder")
    if args.use_lora and args.lora_path:
        lora_name = (
            "+".join(str(p).split("/")[-1] for p in args.lora_path)
            if isinstance(args.lora_path, (list, tuple))
            else args.lora_path.split("/")[-1]
        )
        lora_suffix = os.path.join(args.model_name.split("/")[-1] + "_lora=True", lora_name.replace("-", "_"))
    else:
        lora_suffix = args.model_name.split("/")[-1] + "_lora=False"
    video_folder = os.path.abspath(os.path.expanduser(os.path.join(video_folder, lora_suffix, f"seed{seed}")))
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

    # LoRA: merged checkpoint
    model_path = args.model_name
    lora_request = None
    if args.use_lora and args.lora_path:
        if args.merge_lora:
            # Merge into the base weights exactly as evaluate.py does
            # (linear combination, weights 1.0)
            merge_cfg = dict(config)
            merge_cfg.setdefault("lora_merge_combination_type", "linear")
            n_adapters = len(args.lora_path) if isinstance(args.lora_path, (list, tuple)) else 1
            merge_cfg.setdefault("lora_merge_weights", [1.0] * n_adapters)
            model_path = resolve_lora_to_merged_path(args.lora_path, merge_cfg)
            print(f"Serving merged checkpoint: {model_path}")
        else:
            # vLLM native LoRA: single adapter only, and the adapted module set
            lora_request = get_lora_request(args.lora_path)
    args.lora_request = lora_request

    enable_lora = lora_request is not None
    max_lora_rank = config.get("lora_r", 64)
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        max_model_len=max_model_len,
        tensor_parallel_size=num_gpus,
        allowed_local_media_path=video_folder,
        gpu_memory_utilization=0.90,
        seed=seed,
        enable_lora=enable_lora,
        max_lora_rank=max_lora_rank if enable_lora else None,
        enable_tower_connector_lora=enable_lora,
        media_io_kwargs={"video": {"num_frames": -1}},
        mm_processor_kwargs={
            "min_pixels": 28 * 28,
            "max_pixels": 128000 * 28 * 28,
            "fps": 1,
            "do_sample_frames": False,
        },
        mm_processor_cache_gb=16,
    )

    dataset = RadiologyDataset(file_path=args.dataset_path)
    print(f"Dataset: {len(dataset)} samples")

    main(args, dataset, llm, video_folder)
    sys.stdout = sys.__stdout__
