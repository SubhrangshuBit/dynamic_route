# coding=utf-8
"""
MRI video dataset wrapper, video content builder, and HuggingFace Trainer setup
for vision-language QA fine-tuning.
"""

import gc
import glob
import os
import re
import shutil
import tempfile

import torch
from transformers.integrations import WandbCallback
from torch.utils.data import Dataset
from transformers import (
    Trainer,
    TrainerCallback,
    TrainingArguments,
    EarlyStoppingCallback,
)
from accelerate.utils import gather_object

from lib.prompts import SYSTEM_PROMPT_QA, prompts_list
from utils.io import (
    get_assistant_marker_variants,
    mask_labels_for_assistant,
    pretty_print_qa,
)
from utils.metrics import compute_qa_metrics, compute_clinical_metrics
from utils.video import (
    images_to_video,
    load_video_with_metadata,
    select_slices,
)


# Memory helpers
# =============================================================================
def _maybe_gc_and_empty_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Video content building
# =============================================================================
def build_video_content(
    example,
    sample_key,
    context,
    num_slice,
    img_size,
    video_folder,
    temporal_merge_size,
    collect_metadata=True,
):
    """
    Build content chunks (text + video placeholders) and write videos to disk.

    Args:
        example: Sample dict with "id", "qa" (with "Question"), and sample_key
            mapping modality -> list of volume (list of PIL).
        sample_key: Key in example for modality images.
        context: Clinical/text context string.
        num_slice: Max slices per volume.
        img_size: Target spatial size for video frames.
        video_folder: Base directory.
        temporal_merge_size: Frame count multiple for video.
        collect_metadata: Decode each written video with decord to build its
            VideoMetadata.  The HF path needs it for processor;
            vLLM reads the files itself, so evaluate_vllm.py passes False to skip
            a full re-decode of every volume it just wrote.

    Returns:
        (content_chunks, video_paths, video_metadata)  — video_metadata is empty
        when collect_metadata is False.
    """
    modality_keys, volumes_per_modality = select_slices(
        sample=example, sample_key=sample_key, num_slice=num_slice
    )
    if not modality_keys:
        return (
            [
                {
                    "type": "text",
                    "text": f"{context}\nMRI Study:\n"
                    f"- Available MR sequences: none.\n",
                }
            ],
            # [{"type": "text", "text": f"MRI Study:\n"
            # f"- Available MR sequences: none.\n"}],
            [],
            [],
        )
    if len(modality_keys) != len(volumes_per_modality):
        min_len = min(len(modality_keys), len(volumes_per_modality))
        modality_keys = modality_keys[:min_len]
        volumes_per_modality = volumes_per_modality[:min_len]

    content_chunks = [
        {
            "type": "text",
            "text": f"{context}\nMRI Study:\n"
            f"- Imaging sequences: {', '.join(modality_keys)}.\n",
        },
        # {"type": "text", "text": f"MRI Study:\n"
        # f"- Imaging sequences: {', '.join(modality_keys)}.\n"},
    ]
    videos, video_metadata = [], []
    for modality_name, volumes in zip(modality_keys, volumes_per_modality):
        content_chunks.append(
            {"type": "text", "text": f"\nSequence: {modality_name}\n"}
        )
        for vol_idx, volume_slices in enumerate(volumes):
            if (
                isinstance(volume_slices, list)
                and volume_slices
                and isinstance(volume_slices[0], list)
            ):
                volume_slices = [f for sub in volume_slices for f in sub]
            if not volume_slices:
                continue
            content_chunks.append(
                {
                    "type": "text",
                    "text": f"\nVolume {vol_idx + 1} ({modality_name}):\n",
                }
            )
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
                if collect_metadata:
                    video_metadata.append(load_video_with_metadata(path))
                content_chunks.append({"type": "video"})
    content_chunks.append(
        {"type": "text", "text": f"\nQuestion: {example['qa']['Question']}\n"}
    )
    return content_chunks, videos, video_metadata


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
        # RadiologyDataset filters on JSON metadata only it never opens.
        # A record can pass that and still yield zero volumes at load time.
        # With train_batch_size=1 such a sample empties the batch
        # and collate_fn raises, so walk forward to the next usable record.
        n = len(self.dataset)
        for offset in range(n):
            item = self._build((idx + offset) % n)
            if item is not None:
                if offset:
                    print(
                        f"[dataset] index {idx} has no usable volume; "
                        f"substituted index {(idx + offset) % n}"
                    )
                return item
        raise RuntimeError("No record in the dataset produced a usable video")

    def _build(self, idx):
        """
        Build one sample, or None if the record yields no video.
        """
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
        format_instruction = prompts_list.get(question_type, "")
        system_prompt = SYSTEM_PROMPT_QA + "\n" + format_instruction
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_chunks},
            {"role": "assistant", "content": example["qa"]["Answer"]},
        ]
        text = self.processor.apply_chat_template(
            conv,
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=False,
        )
        return {
            "text": text,
            "videos_bytes": videos_bytes,
            "video_metadata": video_metadata,
            "id": example["id"],
            "question_type": question_type,
            "answer_label": example["qa"]["Answer"],
            "question_type_id": example["qa"].get("Question Type ID", -1),
        }


# W&B custom callback
# =============================================================================
def wandb_enabled(config):
    return str(config.get("log_save_platform") or "none").lower() == "wandb"


class _FilteredWandbCallback(WandbCallback):
    """
    WandbCallback that logs only the metrics we care about.

    Scalars are regrouped into train/ and eval/ families so they land in
    separate W&B panel sections instead of one flat list.
    """

    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        if self._wandb is None or not state.is_world_process_zero:
            return
        if not self._initialized:
            self.setup(args, state, model)

        remapped_logs = {}
        for key, val in (logs or {}).items():
            # Mapping evaluation logs
            if key.startswith("eval_") and key in [
                "eval_loss",
                "eval_accuracy",
                "eval_macro_f1",
            ]:
                remapped_logs[key.replace("eval_", "eval/")] = val
            # Mapping training logs
            else:
                remapped_logs[f"train/{key}"] = val

        if remapped_logs:
            remapped_logs["train/global_step"] = state.global_step
            self._wandb.log(remapped_logs)


# Top-k checkpoint management
# =============================================================================
class _CheckpointRetentionCallback(TrainerCallback):
    """
    Retain a bounded set of checkpoints after each save, deleting the rest.
    strategy="last":  keeps the k most-recent checkpoints (by step).
    strategy="best":  keeps the k best-scoring checkpoints by metric_name.
    """

    def __init__(
        self,
        k: int = 3,
        strategy: str = "last",
        metric_name: str | None = None,
        greater_is_better: bool = True,
    ):
        self.k = max(1, int(k))
        self.strategy = strategy
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better

    def _numeric_checkpoints(self, output_dir: str) -> list:
        ckpts = [
            d
            for d in glob.glob(os.path.join(output_dir, "checkpoint-*"))
            if os.path.isdir(d)
            and os.path.basename(d).split("-")[-1].isdigit()
        ]
        return sorted(
            ckpts, key=lambda p: int(os.path.basename(p).split("-")[-1])
        )

    def _best_k(self, ckpts: list, state) -> list:
        metric_by_step = {
            int(e["step"]): e[self.metric_name]
            for e in state.log_history
            if self.metric_name in e and "step" in e
        }
        ranked = sorted(
            ckpts,
            key=lambda p: metric_by_step.get(
                int(os.path.basename(p).split("-")[-1]), float("-inf")
            ),
            reverse=self.greater_is_better,
        )
        return ranked[: self.k]

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        ckpts = self._numeric_checkpoints(args.output_dir)
        if len(ckpts) <= self.k:
            return

        if self.strategy == "best" and self.metric_name:
            keep = set(self._best_k(ckpts, state))
        else:
            keep = set(ckpts[-self.k :])  # k most recent by step

        # Always protect the Trainer's best checkpoint (load_best_model_at_end).
        if state.best_model_checkpoint:
            keep.add(state.best_model_checkpoint)
        keep_abs = {os.path.abspath(p) for p in keep}

        for c in ckpts:
            if os.path.abspath(c) not in keep_abs:
                shutil.rmtree(c, ignore_errors=True)
                print(
                    f"[ckpt-retention] Removed {os.path.basename(c)} "
                    f"(keep {self.strategy}-{self.k} + best)"
                )


# Trainer setup
# =============================================================================
def trainer_loader(
    model,
    config,
    dataset,
    processor,
    num_training_epoch,
    eval_dataset=None,
    fold_tag: str = "",
):
    """
    Build a HuggingFace Trainer for QA fine-tuning.

    Args:
        model: Loaded VLM (optionally with LoRA).
        config: Training config dict.
        dataset: MRIVideoDataset or Subset for training.
        processor: Corresponding processor.
        num_training_epoch: Number of training epochs.
        eval_dataset: Optional validation dataset/Subset.
        fold_tag: String appended to output_dir (e.g. "fold_1").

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
        video_folder = config.get("video_folder").format(
            dataset_name=config.get("dataset_name")
        )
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
        batch["raw_texts"] = texts
        batch["answer_label"] = [ex["answer_label"] for ex in examples]
        batch["path_label"] = [ex.get("path_label", "") for ex in examples]
        batch["question_type"] = [
            ex.get("question_type", "") for ex in examples
        ]
        batch["question_type_id"] = [
            ex.get("question_type_id", -1) for ex in examples
        ]
        batch["_temp_dir"] = tmpdir
        return batch

    class QATrainer(Trainer):
        """
        Trainer with GPU cleanup, QA eval metrics, and filtered W&B logging.
        """

        def __init__(
            self,
            *args,
            sampler=None,
            pad_token_id=None,
            **kwargs,
        ):
            super().__init__(*args, **kwargs)
            self._sampler = sampler
            self._pad_token_id = pad_token_id
            self._eval_preds: list = []
            self._eval_labels: list = []
            self._eval_qtypes: list = []
            self._eval_qtype_ids: list = []
            self._eval_qa: dict | None = None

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

        def _gather_qa_metrics(self):
            """
            All-gather the per-rank eval buffers and score the full val set.
            Collective — every rank must reach it, so no early returns above.
            """
            preds = gather_object(self._eval_preds)
            labels = gather_object(self._eval_labels)
            qtypes = gather_object(self._eval_qtypes)
            qtype_ids = gather_object(self._eval_qtype_ids)
            if not preds:
                return None, None
            return compute_qa_metrics(
                labels,
                preds,
                question_type_ids=qtype_ids,
                question_types=qtypes,
            )

        def log(self, logs, *args, **kwargs):
            """
            Augment eval logs with QA metrics and print a readable summary.
            """
            is_main = not self.args.local_rank or self.args.local_rank in (
                -1,
                0,
            )

            if "eval_loss" in logs:
                eval_loss = logs["eval_loss"]
                qa_overall, qa_summary = self._gather_qa_metrics()
                self._eval_qa = qa_overall
                if qa_overall is not None:
                    # Update in-place so the same dict object
                    # passes to on_evaluate (and EarlyStoppingCallback)
                    logs.update(
                        {
                            "eval_accuracy": qa_overall["accuracy"],
                            "eval_macro_f1": qa_overall["macro_f1"],
                            # **per_type_metrics,
                        }
                    )
                if is_main:
                    print(f"\n{'=' * 80}")
                    print(
                        f"Eval @ step {self.state.global_step}  |  "
                        f"epoch {self.state.epoch:.1f}  |  "
                        f"loss={eval_loss:.4f}"
                    )
                    if qa_overall is not None:
                        print(
                            f"Accuracy: {qa_overall['accuracy']:.4f}  |  "
                            f"Macro-F1: {qa_overall['macro_f1']:.4f}"
                        )
                        for qt, info in qa_summary.get("per_type", {}).items():
                            print(
                                f"type {str(qt):>35s}: "
                                f"acc={info['accuracy']:.4f}  "
                                f"F1={info['macro_f1']:.4f}  "
                                f"n={info['n_samples']}"
                            )
                    print("=" * 80)
            super().log(logs, *args, **kwargs)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            raw_texts = inputs.pop("raw_texts", None)
            answer_label = inputs.pop("answer_label", None)
            question_type = inputs.pop("question_type", None)
            question_type_id = inputs.pop("question_type_id", None)
            inputs.pop("_temp_dir", None)

            try:
                outputs = model(**inputs)
                loss = outputs.loss
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                seq_len = inputs["input_ids"].shape[-1]
                pretty_print_qa(
                    prompt_text=raw_texts[0] if raw_texts else "",
                    model_output="Out of memory",
                    header=f"=== OOM at seq_len={seq_len}, skipping batch ===",
                )
                raise RuntimeError()

            # is_logging_step = (
            #     self.state.global_step % self.args.logging_steps == 0
            # )
            # is_main = not self.args.local_rank or self.args.local_rank in (
            #     -1,
            #     0,
            # )

            # if is_logging_step and is_main:
            #     labels_t = inputs.get("labels")
            #     print(
            #         f"\n{'=' * 80}\nTraining Step {self.state.global_step}  |  "
            #         f"loss={loss.detach().item():.4f}"
            #     )
            #     if (
            #         raw_texts
            #         and labels_t is not None
            #         and outputs.logits is not None
            #     ):
            #         pred_ids = outputs.logits[:, :-1, :].argmax(dim=-1)
            #         mask = labels_t[0, 1:] != -100
            #         if mask.any():
            #             decoded = self.processing_class.decode(
            #                 pred_ids[0][mask].tolist(),
            #                 skip_special_tokens=False,
            #             )
            #             pretty_print_qa(
            #                 prompt_text=raw_texts[0],
            #                 model_output=decoded,
            #                 header=f"Training sample (step {self.state.global_step})",
            #             )
            #     print("=" * 80)

            # Accumulate greedy predictions during eval for QA metrics
            if (
                not self.model.training
                and answer_label is not None
                and outputs.logits is not None
            ):
                labels_t = inputs.get("labels")
                if labels_t is not None:
                    pred_ids = outputs.logits[:, :-1, :].argmax(dim=-1)
                    for i, lbl in enumerate(answer_label):
                        mask = labels_t[i, 1:] != -100
                        decoded = (
                            re.sub(
                                r"<think>.*?</think>",
                                "",
                                self.processing_class.decode(
                                    pred_ids[i][mask].tolist(),
                                    skip_special_tokens=True,
                                ),
                                flags=re.DOTALL,
                            ).strip()
                            if mask.any()
                            else ""
                        )
                        self._eval_preds.append(decoded)
                        self._eval_labels.append(lbl)
                        self._eval_qtypes.append(
                            question_type[i] if question_type else ""
                        )
                        self._eval_qtype_ids.append(
                            question_type_id[i] if question_type_id else -1
                        )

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

        def evaluate(
            self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"
        ):
            self._eval_preds.clear()
            self._eval_labels.clear()
            self._eval_qtypes.clear()
            self._eval_qtype_ids.clear()
            self._eval_qa = None
            metrics = super().evaluate(
                eval_dataset=eval_dataset,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
            # log() already gathered and scored inside super().evaluate(); reuse.
            if self._eval_qa is not None:
                metrics["eval_accuracy"] = self._eval_qa["accuracy"]
                metrics["eval_macro_f1"] = self._eval_qa["macro_f1"]
            _maybe_gc_and_empty_cuda()
            return metrics

    base_output_dir = config.get("save_dir").format(
        dataset_name=config.get("dataset_name")
    )
    output_dir = (
        os.path.join(base_output_dir, fold_tag)
        if fold_tag
        else base_output_dir
    )

    # Select ckpts on metric: macro F1-score.
    has_eval = eval_dataset is not None
    best_metric = "eval_macro_f1" if has_eval else None

    training_args = TrainingArguments(
        output_dir=output_dir,
        seed=config.get("seed", 42),
        data_seed=config.get("seed", 42),
        num_train_epochs=num_training_epoch,
        per_device_train_batch_size=config.get("train_batch_size"),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.get("gradient_accumulation_steps"),
        gradient_checkpointing=config.get("gradient_checkpointing"),
        bf16=config.get("bf16"),
        fp16=config.get("fp16"),
        bf16_full_eval=True,
        learning_rate=config.get("learning_rate"),
        lr_scheduler_type=config.get("lr_scheduler_type"),
        warmup_ratio=config.get("warmup_ratio"),
        weight_decay=config.get("weight_decay"),
        max_grad_norm=config.get("max_grad_norm"),
        optim=config.get("optim"),
        logging_steps=config.get("logging_steps"),
        save_steps=config.get("save_steps"),
        save_strategy=config.get("save_strategy"),
        save_only_model=config.get("save_only_model"),
        # save_total_limit is intentionally omitted here; _CheckpointRetentionCallback manages retention
        eval_strategy="steps" if has_eval else "no",
        eval_steps=config.get("save_steps", 100) if has_eval else None,
        load_best_model_at_end=has_eval,
        metric_for_best_model=best_metric,
        greater_is_better=True if has_eval else None,
        dataloader_num_workers=dataloader_num_workers,
        ddp_find_unused_parameters=config.get(
            "ddp_find_unused_parameters", True
        ),
        label_names=["labels"],
        remove_unused_columns=False,
        report_to="none",  # W&B handled by _FilteredWandbCallback
    )

    if config.get("use_lora", False):
        model.enable_input_require_grads()
    callbacks = [
        _FilteredWandbCallback,
        _CheckpointRetentionCallback(
            k=config.get("save_total_limit", 3),
            strategy=config.get("checkpoint_retention", "last"),
            metric_name=best_metric,
            greater_is_better=True,
        ),
    ]
    if has_eval:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=config.get(
                    "early_stopping_patience", 5
                )
            )
        )
    return QATrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
        callbacks=callbacks,
        processing_class=processor,
        pad_token_id=pad_token_id,
    )
