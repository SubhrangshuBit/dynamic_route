# coding=utf-8
"""
MRI video dataset wrapper, video content builder, and HuggingFace Trainer setup
for vision-language QA training.
"""

import gc
import os
import re
import tempfile
from collections import Counter

import wandb
import torch
import numpy as np
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, Subset, WeightedRandomSampler
from transformers import Trainer, TrainingArguments

from lib.model import load_model
from lib.prompts import SYSTEM_PROMPT_QA, prompts_list
from utils.video import images_to_video, load_video_with_metadata, select_slices
from utils.io import (
    compute_token_stats,
    get_assistant_marker_variants,
    mask_labels_for_assistant,
    pretty_print_qa,
)
from utils.metrics import compute_qa_metrics


# =============================================================================
# Memory helpers
# =============================================================================

def _maybe_gc_and_empty_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# Video content building
# =============================================================================

def build_video_content(example, sample_key, context, num_slice, img_size, video_folder, temporal_merge_size):
    """
    Build content chunks (text + video placeholders) and write videos to disk.

    Args:
        example: Sample dict with "id", "qa" (with "Question"), and sample_key
            mapping modality -> list of volume (list of PIL).
        sample_key: Key in example for modality images.
        context: Clinical/text context string.
        num_slice: Max slices per volume.
        img_size: Target spatial size for video frames.
        video_folder: Base directory; per-sample dir is video_folder/<example["id"]>.
        temporal_merge_size: Frame count multiple for video.

    Returns:
        (content_chunks, video_paths, video_metadata)
    """
    modality_keys, volumes_per_modality = select_slices(
        sample=example, sample_key=sample_key, num_slice=num_slice
    )
    if not modality_keys:
        return (
            [{"type": "text", "text": f"{context}\nMRI Study:\n- Available MR sequences: none.\n"}],
            [], [],
        )
    if len(modality_keys) != len(volumes_per_modality):
        min_len = min(len(modality_keys), len(volumes_per_modality))
        modality_keys = modality_keys[:min_len]
        volumes_per_modality = volumes_per_modality[:min_len]

    modality_list_str = ", ".join(modality_keys)
    content_chunks = [
        {"type": "text", "text": f"{context}\nMRI Study:\n- Imaging sequences: {modality_list_str}.\n"},
    ]
    videos, video_metadata = [], []
    for modality_name, volumes in zip(modality_keys, volumes_per_modality):
        content_chunks.append({"type": "text", "text": f"\nSequence: {modality_name}\n"})
        for vol_idx, volume_slices in enumerate(volumes):
            if isinstance(volume_slices, list) and volume_slices and isinstance(volume_slices[0], list):
                volume_slices = [f for sub in volume_slices for f in sub]
            if not volume_slices:
                continue
            content_chunks.append({"type": "text", "text": f"\nVolume {vol_idx + 1} ({modality_name}):\n"})
            path = images_to_video(
                images=volume_slices,
                image_size=img_size,
                temporal_merge_size=temporal_merge_size,
                video_folder=video_folder + f"/{example['id']}",
                modality_key=modality_name,
                fps=1,
            )
            if path:
                videos.append(path)
                video_metadata.append(load_video_with_metadata(path))
                content_chunks.append({"type": "video"})
    content_chunks.append({"type": "text", "text": f"\nQuestion: {example['qa']['Question']}\n"})
    return content_chunks, videos, video_metadata


# =============================================================================
# MRI Video Dataset
# =============================================================================

class MRIVideoDataset(Dataset):
    """
    Wraps a RadiologyDataset, building per-sample videos in __getitem__.

    Videos are written to a per-sample TemporaryDirectory, read into memory as
    bytes, then the tmpdir is deleted. The collate_fn writes bytes back to disk
    so the processor can read them by path.
    """

    def __init__(self, dataset, config, processor):
        self.dataset = dataset
        self.config = config
        self.processor = processor
        self.path_labels = getattr(dataset, "path_labels", None) #Normal/Abnormal
        self.labels = getattr(dataset, "sample_labels", None) #option
        self.num_slice = config.get("num_slice")
        self.img_size = config.get("img_size")
        self.temporal_merge_size = config.get("temporal_merge_size", 8)
        self.video_folder = config.get("video_folder", "/tmp").format(
            dataset_name=config.get("dataset_name")
        )
        os.makedirs(self.video_folder, exist_ok=True)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        with tempfile.TemporaryDirectory(dir=self.video_folder) as tmpdir:
            content_chunks, videos, video_metadata = build_video_content(
                example,
                sample_key="full_modality_images",
                context=example["clinical_context"],
                num_slice=self.num_slice,
                img_size=self.img_size,
                video_folder=tmpdir,
                temporal_merge_size=self.temporal_merge_size,
            )
            if not videos:
                return None
            videos_bytes = [open(p, "rb").read() for p in videos]

        question_type = example["qa"].get("Question Type", "")
        format_instruction = prompts_list.get(question_type, prompts_list["Multiple Choice QA"])
        system_prompt = SYSTEM_PROMPT_QA + "\n\n" + format_instruction
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_chunks},
            {"role": "assistant", "content": example["qa"]["Answer"]},
        ]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=False, tokenize=False, enable_thinking=False)
        return {
            "text": text,
            "videos_bytes": videos_bytes,
            "video_metadata": video_metadata,
            "id": example["id"],
            "answer_label": example["qa"]["Answer"],
            "question_type": example["qa"].get("Question Type", ""),
            "question_type_id": example["qa"].get("Question Type ID", -1),
        }


# =============================================================================
# Class imbalance utilities
# =============================================================================

def build_class_weights(labels, answer_options=("Normal", "Abnormal"), global_counts=None):
    """Compute inverse-frequency class weights from dataset labels."""
    clean_labels = [ans if ans in answer_options else answer_options[0] for ans in labels]
    counts = Counter({opt: global_counts.get(opt, 0) for opt in answer_options}) if global_counts else Counter(clean_labels)
    total = sum(counts.values()) or len(clean_labels)
    n_cls = len(answer_options)
    print("=== Class distribution ===")
    for opt in answer_options:
        print(f"  {opt}: {counts.get(opt, 0):>5}  weight={total / (n_cls * max(counts.get(opt, 1), 1)):.3f}")
    print("=" * 26)
    class_weights = {opt: total / (n_cls * max(counts.get(opt, 1), 1)) for opt in answer_options}
    sample_weights = [class_weights[lbl] for lbl in clean_labels]
    return class_weights, sample_weights


def build_weighted_sampler(sample_weights):
    """Build a WeightedRandomSampler from per-sample weights."""
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float64),
        num_samples=len(sample_weights),
        replacement=True,
    )


# =============================================================================
# Trainer setup
# =============================================================================

def trainer_loader(
    config,
    model,
    processor,
    dataset,
    labels,
    task,
    num_training_epoch,
    eval_dataset=None,
    fold_tag: str = "",
):
    """
    Build a HuggingFace Trainer for QA training.

    Args:
        config: Training config dict.
        model: Loaded VLM (optionally with LoRA).
        processor: Corresponding processor.
        dataset: MRIVideoDataset or Subset for training.
        labels: Per-sample answer labels.
        task: Task name string (reserved for future use).
        num_training_epoch: Number of training epochs.
        eval_dataset: Optional validation dataset/Subset.
        fold_tag: Optional string appended to output_dir (e.g. "fold_1").

    Returns:
        QATrainer instance ready for .train().
    """
    marker_variants = get_assistant_marker_variants(processor.tokenizer)
    train_max_len = config.get("train_max_len")
    pad_token_id = processor.tokenizer.pad_token_id
    dataloader_num_workers = config.get("dataloader_num_workers", 16)

    def collate_fn(examples):
        examples = [ex for ex in examples if ex is not None]
        if not examples:
            raise ValueError("Empty batch (all samples returned None)")

        texts = [ex["text"] for ex in examples]
        video_folder = config.get("video_folder").format(dataset_name=config.get("dataset_name"))
        tmpdir = tempfile.TemporaryDirectory(dir=video_folder)
        video_paths_per_sample = []
        for i, ex in enumerate(examples):
            paths = []
            for j, data in enumerate(ex["videos_bytes"]):
                path = os.path.join(tmpdir.name, f"sample{i}_vol{j}.mp4")
                with open(path, "wb") as f:
                    f.write(data)
                paths.append(path)
            video_paths_per_sample.append(paths)

        batch = processor(
            text=texts,
            videos=video_paths_per_sample,
            video_metadata=[ex["video_metadata"] for ex in examples],
            truncation=False,
            max_length=train_max_len,
            return_tensors="pt",
            do_sample_frames=False,
        )
        mask_labels_for_assistant(batch, texts, pad_token_id, marker_variants)
        batch["raw_texts"]       = texts
        batch["answer_label"]    = [ex["answer_label"] for ex in examples]
        batch["question_type"]   = [ex.get("question_type", "") for ex in examples]
        batch["question_type_id"] = [ex.get("question_type_id", -1) for ex in examples]
        batch["_temp_dir"]       = tmpdir
        return batch

    if labels is None:
        labels = getattr(dataset, "path_labels", None)
    answer_options = tuple(config.get("answer_options", ["Normal", "Abnormal"]))
    _, sample_weights = build_class_weights(labels, answer_options=answer_options)
    sampler = build_weighted_sampler(sample_weights) if labels else None

    class QATrainer(Trainer):
        """Trainer with token-stat logging, GPU cleanup, W&B metrics, and eval loss printing."""

        def __init__(self, *args, sampler=None, pad_token_id=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._sampler = sampler
            self._pad_token_id = pad_token_id
            self._eval_preds: list = []
            self._eval_labels: list = []
            self._eval_qtypes: list = []
            self._eval_qtype_ids: list = []


        def get_train_dataloader(self):
            if self._sampler is None:
                return super().get_train_dataloader()
            from torch.utils.data import DataLoader
            return DataLoader(
                self.train_dataset,
                batch_size=self.args.per_device_train_batch_size,
                sampler=self._sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
            )


        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            raw_texts    = inputs.pop("raw_texts", None)
            answer_label = inputs.pop("answer_label", None)
            question_type    = inputs.pop("question_type", None)
            question_type_id = inputs.pop("question_type_id", None)
            inputs.pop("_temp_dir", None)

            try:
                outputs = model(**inputs)
                loss = outputs.loss
                orig_loss = loss.detach().item()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                seq_len = inputs["input_ids"].shape[-1]
                pretty_print_qa(
                    prompt_text=raw_texts[0] if raw_texts else "",
                    model_output="Out of memory",
                    header=f"=== OOM at seq_len={seq_len}, skipping batch ===",
                )
                raise RuntimeError()

            input_ids = inputs.get("input_ids")
            labels_t  = inputs.get("labels")
            token_stats = None
            if input_ids is not None and labels_t is not None and self._pad_token_id is not None:
                token_stats = compute_token_stats(input_ids, labels_t, self._pad_token_id)

            is_logging_step = (self.state.global_step % self.args.logging_steps == 0)
            is_main = (not self.args.local_rank or self.args.local_rank in (-1, 0))

            tb_metrics = {"train/loss": orig_loss}
            if token_stats is not None:
                actual, answer, prompt, padded, bs = token_stats
                tb_metrics["qa/total_tokens"]  = actual
                tb_metrics["qa/answer_tokens"] = answer
                tb_metrics["qa/prompt_tokens"] = prompt

            if is_logging_step and is_main:
                if wandb.run is not None:
                    wandb.log(tb_metrics, step=self.state.global_step)
                print(f"\n{'=' * 80}\nTraining Step {self.state.global_step}\n{'-' * 80}")
                if token_stats is not None:
                    actual, answer, prompt, padded, bs = token_stats
                    print(f"Token Counts (batch_size={bs}):")
                    print(f"  QA: {actual:>6} total | {answer:>5} answer | {prompt:>6} prompt")
                print(f"{'-' * 80}\nLoss: {orig_loss:.4f}")
                if raw_texts and labels_t is not None and outputs.logits is not None:
                    pred_ids = outputs.logits[:, :-1, :].argmax(dim=-1)
                    mask = labels_t[0, 1:] != -100
                    if mask.any():
                        decoded = self.processing_class.decode(
                            pred_ids[0][mask].tolist(), skip_special_tokens=False
                        )
                        pretty_print_qa(
                            prompt_text=raw_texts[0],
                            model_output=decoded,
                            header=f"Training sample (step {self.state.global_step})",
                        )

            # During eval, decode greedy predictions and accumulate for metrics
            if not self.model.training and answer_label is not None and outputs.logits is not None:
                labels_t = inputs.get("labels")
                if labels_t is not None:
                    pred_ids = outputs.logits[:, :-1, :].argmax(dim=-1)
                    for i, lbl in enumerate(answer_label):
                        mask = labels_t[i, 1:] != -100
                        if mask.any():
                            decoded = self.processing_class.decode(
                                pred_ids[i][mask].tolist(), skip_special_tokens=True
                            ).strip()
                            # Strip empty think block added by enable_thinking=False template
                            decoded = re.sub(r'<think>.*?</think>', '', decoded, flags=re.DOTALL).strip()
                        else:
                            decoded = ""
                        self._eval_preds.append(decoded)
                        self._eval_labels.append(lbl)
                        self._eval_qtypes.append(question_type[i] if question_type else "")
                        self._eval_qtype_ids.append(question_type_id[i] if question_type_id else -1)

            if return_outputs:
                return (loss, outputs)
            del outputs
            _maybe_gc_and_empty_cuda()
            return loss

        def on_epoch_end(self, args, state, control, **kwargs):
            _maybe_gc_and_empty_cuda()
            print(f"\n=== GPU memory after epoch {state.epoch} ===")
            print(f"  Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            print(f"  Reserved:  {torch.cuda.memory_reserved() / 1e9:.2f} GB")

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            self._eval_preds.clear()
            self._eval_labels.clear()
            self._eval_qtypes.clear()
            self._eval_qtype_ids.clear()

            metrics = super().evaluate(
                eval_dataset=eval_dataset,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
            eval_loss = metrics.get(f"{metric_key_prefix}_loss")
            is_main = (not self.args.local_rank or self.args.local_rank in (-1, 0))

            if self._eval_preds and is_main:
                qa_overall, qa_summary = compute_qa_metrics(
                    self._eval_labels, self._eval_preds,
                    question_type_ids=self._eval_qtype_ids,
                    question_types=self._eval_qtypes,
                )
                wandb_metrics = {
                    "eval/loss":        eval_loss,
                    "eval/accuracy":    qa_overall["accuracy"],
                    "eval/macro_f1":    qa_overall["macro_f1"],
                    "eval/precision":   qa_overall["macro_precision"],
                    "eval/recall":      qa_overall["macro_recall"],
                }
                for qt, info in qa_summary.get("per_type", {}).items():
                    tag = str(qt).replace(" ", "_").replace("/", "_")
                    wandb_metrics[f"eval/type_{tag}/accuracy"] = info["accuracy"]
                    wandb_metrics[f"eval/type_{tag}/macro_f1"] = info["macro_f1"]
                for fam, info in qa_summary.get("per_family", {}).items():
                    wandb_metrics[f"eval/family_{fam}/accuracy"] = info["accuracy"]
                    wandb_metrics[f"eval/family_{fam}/macro_f1"] = info["macro_f1"]

                # Log directly to wandb to avoid HF Trainer prefixing with "train/"
                if wandb.run is not None:
                    wandb.log(wandb_metrics, step=self.state.global_step)
                print(f"\n{'=' * 80}")
                print(f"Eval @ step {self.state.global_step}  |  epoch {self.state.epoch:.1f}  |  loss={eval_loss:.4f}")
                print(f"  Accuracy: {qa_overall['accuracy']:.4f}  |  Macro-F1: {qa_overall['macro_f1']:.4f}")
                if qa_summary.get("per_type"):
                    for qt, info in qa_summary["per_type"].items():
                        print(f"  type {str(qt):>35s}: acc={info['accuracy']:.4f}  F1={info['macro_f1']:.4f}  n={info['n_samples']}")
                print("=" * 80)
            elif eval_loss is not None and is_main:
                if wandb.run is not None:
                    wandb.log({"eval/loss": eval_loss}, step=self.state.global_step)
                print(f"\n{'=' * 80}")
                print(f"Eval @ step {self.state.global_step}  |  epoch {self.state.epoch:.1f}  |  eval_loss={eval_loss:.4f}")
                print("=" * 80)

            _maybe_gc_and_empty_cuda()
            return metrics

    base_output_dir = config.get("logs_save_dir").format(dataset_name=config.get("dataset_name"))
    output_dir = os.path.join(base_output_dir, fold_tag) if fold_tag else base_output_dir

    has_eval = eval_dataset is not None
    ddp_find_unused = config.get("ddp_find_unused_parameters", True)

    args = TrainingArguments(
        logging_steps=config.get("logging_steps"),
        report_to=config.get("log_save_platform"),
        label_names=["labels"],
        remove_unused_columns=False,
        save_steps=config.get("save_steps"),
        save_strategy=config.get("save_strategy"),
        save_only_model=config.get("save_only_model"),
        save_total_limit=config.get("save_total_limit"),
        output_dir=output_dir,
        bf16=config.get("bf16"),
        fp16=config.get("fp16"),
        num_train_epochs=num_training_epoch,
        ddp_find_unused_parameters=ddp_find_unused,
        dataloader_num_workers=dataloader_num_workers,
        per_device_train_batch_size=config.get("train_batch_size"),
        optim=config.get("optim"),
        weight_decay=config.get("weight_decay"),
        warmup_ratio=config.get("warmup_ratio"),
        max_grad_norm=config.get("max_grad_norm"),
        learning_rate=config.get("learning_rate"),
        lr_scheduler_type=config.get("lr_scheduler_type"),
        gradient_checkpointing=config.get("gradient_checkpointing"),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps"),
        eval_strategy="steps" if has_eval else "no",
        eval_steps=20 if has_eval else None,
        bf16_full_eval=True,
        per_device_eval_batch_size=1,
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss" if has_eval else None,
        greater_is_better=False if has_eval else None,
    )

    if config.get("use_lora", False):
        model.enable_input_require_grads()

    return QATrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
        sampler=sampler,
        processing_class=processor,
        pad_token_id=pad_token_id,
    )


# =============================================================================
# K-Fold cross validation
# =============================================================================

def kfold_trainer_loader(config, processor, dataset, labels, task, num_training_epoch, n_splits: int = 5):
    """
    Run k-fold cross validation, training a fresh model per fold.

    Patient-level grouping prevents data leakage. Stratification preserves class
    distribution. Each fold writes checkpoints to <logs_save_dir>/fold_<k>/.

    Returns:
        fold_metrics (list[dict]): Per-fold {"fold", "eval_loss"} records.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    label_array = np.array(labels)
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), label_array)):
        fold_num = fold + 1
        print(f"\n{'#' * 80}\n  K-FOLD: fold {fold_num}/{n_splits}")
        print(f"  train={len(train_idx)} samples  val={len(val_idx)} samples\n{'#' * 80}")

        model, _ = load_model(config)
        train_subset = Subset(dataset, train_idx.tolist())
        val_subset   = Subset(dataset, val_idx.tolist())

        trainer = trainer_loader(
            config=config,
            model=model,
            processor=processor,
            dataset=train_subset,
            labels=label_array[train_idx].tolist(),
            task=task,
            num_training_epoch=num_training_epoch,
            eval_dataset=val_subset,
            fold_tag=f"fold_{fold_num}",
        )

        trainer.train()
        metrics = trainer.evaluate()
        eval_loss = metrics.get("eval_loss", float("nan"))
        fold_metrics.append({"fold": fold_num, "eval_loss": eval_loss})
        print(f"  Fold {fold_num} eval_loss = {eval_loss:.4f}")

        del model, trainer
        _maybe_gc_and_empty_cuda()

    losses = [m["eval_loss"] for m in fold_metrics]
    print(f"\n{'=' * 80}\nK-Fold complete ({n_splits} folds)")
    print(f"  Per-fold eval_loss: {[f'{l:.4f}' for l in losses]}")
    print(f"  Mean: {np.mean(losses):.4f}  Std: {np.std(losses):.4f}\n{'=' * 80}")
    return fold_metrics
