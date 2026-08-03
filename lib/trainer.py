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
from collections import Counter

import torch
from transformers.integrations import WandbCallback
from torch.utils.data import Dataset, Sampler
from transformers import Trainer, TrainerCallback, TrainingArguments, EarlyStoppingCallback

from lib.model import snapshot_lora_parameters, project_lora_update, lora_subspace_penalty
from lib.prompts import SYSTEM_PROMPT_QA, prompts_list
from utils.io import (
    get_assistant_marker_variants,
    mask_labels_for_assistant,
    pretty_print_qa,
)
from utils.metrics import compute_qa_metrics, compute_clinical_metrics
from utils.video import images_to_video, load_video_with_metadata, select_slices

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
        video_folder: Base directory; per-sample dir is video_folder/<example["id"]>.
        temporal_merge_size: Frame count multiple for video.
        collect_metadata: Decode each written video with decord to build its
            VideoMetadata.  The HF path needs it for processor(video_metadata=...);
            vLLM reads the files itself, so evaluate_vllm.py passes False to skip
            a full re-decode of every volume it just wrote.

    Returns:
        (content_chunks, video_paths, video_metadata)  — video_metadata is empty
        when collect_metadata is False.
    """
    modality_keys, volumes_per_modality = select_slices(sample=example, sample_key=sample_key, num_slice=num_slice)
    if not modality_keys:
        return (
            [{"type": "text", "text": f"{context}\nMRI Study:\n- Available MR sequences: none.\n"}],
            # [{"type": "text", "text": f"MRI Study:\n- Available MR sequences: none.\n"}],
            [],
            [],
        )
    if len(modality_keys) != len(volumes_per_modality):
        min_len = min(len(modality_keys), len(volumes_per_modality))
        modality_keys = modality_keys[:min_len]
        volumes_per_modality = volumes_per_modality[:min_len]

    content_chunks = [
        {"type": "text", "text": f"{context}\nMRI Study:\n- Imaging sequences: {', '.join(modality_keys)}.\n"},
        # {"type": "text", "text": f"MRI Study:\n- Imaging sequences: {', '.join(modality_keys)}.\n"},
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
                if collect_metadata:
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
        self.path_labels = getattr(dataset, "path_labels", None)
        self.num_slice = config.get("num_slice")
        self.img_size = config.get("img_size")
        self.temporal_merge_size = config.get("temporal_merge_size", 8)
        self.video_folder = config.get("video_folder", "/tmp").format(dataset_name=config.get("dataset_name"))
        os.makedirs(self.video_folder, exist_ok=True)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # RadiologyDataset filters on JSON metadata only (non-empty 3Dimage + a modality
        # name in ALL_MODALITIES); it never opens the files.  A record can pass that and
        # still yield zero volumes at load time — every file 4D, missing, unreadable, or
        # all-black slices, all of which aggregate_images skips.  With train_batch_size=1
        # such a sample empties the batch and collate_fn raises, so walk forward to the
        # next usable record instead of returning None.
        n = len(self.dataset)
        for offset in range(n):
            item = self._build((idx + offset) % n)
            if item is not None:
                if offset:
                    print(f"[dataset] index {idx} has no usable volume; substituted index {(idx + offset) % n}")
                return item
        raise RuntimeError("No record in the dataset produced a usable video")

    def _build(self, idx):
        """Build one sample, or None if the record yields no video."""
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
        text = self.processor.apply_chat_template(
            conv, add_generation_prompt=False, tokenize=False, enable_thinking=False
        )
        return {
            "text": text,
            "videos_bytes": videos_bytes,
            "video_metadata": video_metadata,
            "id": example["id"],
            "answer_label": example["qa"]["Answer"],
            # Absolute Normal/Abnormal label from path_labels (not the relative Yes/No answer).
            "path_label": self.path_labels[idx] if self.path_labels else "",
            "question_type": question_type,
            "question_type_id": example["qa"].get("Question Type ID", -1),
        }


# =============================================================================
# Class imbalance utilities
# =============================================================================


def build_class_weights(labels, answer_options=("Normal", "Abnormal"), global_counts=None, t=1):
    """Compute inverse-frequency class weights from dataset labels."""
    clean_labels = [ans if ans in answer_options else answer_options[0] for ans in labels]
    counts = (
        Counter({opt: global_counts.get(opt, 0) for opt in answer_options}) if global_counts else Counter(clean_labels)
    )
    total = sum(counts.values()) or len(clean_labels)
    n_cls = len(answer_options)
    class_weights = {opt: (total / (n_cls * max(counts.get(opt, 1), 1))) ** t for opt in answer_options}
    print("=== Class distribution ===")
    for opt in answer_options:
        print(f"  {opt}: {counts.get(opt, 0):>5}  weight={class_weights[opt]:.3f}")
    print("=" * 26)
    return class_weights, [class_weights[lbl] for lbl in clean_labels]


class DelayedWeightedSampler(Sampler):
    """Weighted sampler that only switches on after warmup_steps optimizer steps.

    The first phase draws indices uniformly, so the model sees the natural label
    distribution while the LoRA adapter settles; once _SamplerWarmupCallback
    reports global_step >= warmup_steps the draws become inverse-frequency
    weighted.  Both phases draw one index per dataset item per epoch, so the
    Trainer's step/epoch accounting is unaffected by the switch.  warmup_steps=0
    skips the uniform phase entirely and is equivalent to a plain
    torch WeightedRandomSampler with replacement.

    Trainer builds the train dataloader once, so the phase has to live inside the
    sampler; the phase is re-checked every check_every indices and the dataloader
    prefetches a few batches ahead, making the boundary accurate to a handful of
    micro-batches rather than exact.
    """

    def __init__(self, sample_weights, warmup_steps=0, check_every=16):
        self.weights = torch.as_tensor(sample_weights, dtype=torch.float64)
        self.num_samples = self.weights.numel()
        self.warmup_steps = int(warmup_steps)
        self.check_every = max(int(check_every), 1)
        self._global_step = 0

    def set_step(self, global_step):
        self._global_step = int(global_step)

    @property
    def weighted_active(self):
        return self._global_step >= self.warmup_steps

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        remaining = self.num_samples
        # Warmup: uniform draws with replacement (same draw count as the weighted
        # phase), re-checking the phase often enough that the switch can land mid-epoch.
        while remaining > 0 and not self.weighted_active:
            chunk = min(remaining, self.check_every)
            yield from torch.randint(high=self.weights.numel(), size=(chunk,)).tolist()
            remaining -= chunk
        if remaining > 0:
            yield from torch.multinomial(self.weights, remaining, replacement=True).tolist()


class _SamplerWarmupCallback(TrainerCallback):
    """Feed the global step to a DelayedWeightedSampler and announce the switch."""

    def __init__(self, sampler):
        self.sampler = sampler
        self._announced = False

    def _sync(self, state):
        self.sampler.set_step(state.global_step)
        if self.sampler.weighted_active and not self._announced:
            if state.is_world_process_zero:
                print(f"[sampler] step {state.global_step}: switching to weighted class sampling")
            self._announced = True

    def on_train_begin(self, args, state, control, **kwargs):
        # Keeps the phase correct when resuming from a checkpoint mid/after warmup.
        self._sync(state)

    def on_step_end(self, args, state, control, **kwargs):
        self._sync(state)


def build_weighted_sampler(sample_weights, warmup_steps=0):
    """Build a weighted sampler from per-sample weights.

    One draw per dataset item per epoch; warmup_steps > 0 delays the weighting
    (see DelayedWeightedSampler).
    """
    return DelayedWeightedSampler(sample_weights, warmup_steps=warmup_steps)


# =============================================================================
# W&B custom callback
# =============================================================================


def wandb_enabled(config):
    return str(config.get("log_save_platform") or "none").lower() == "wandb"


class _FilteredWandbCallback(WandbCallback):
    """WandbCallback that logs only the metrics we care about.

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
                "eval_clinical_balanced_accuracy",
                "eval_clinical_abnormal_accuracy",
                "eval_clinical_normal_accuracy",
                "eval_clinical_mcc",
            ]:
                remapped_logs[key.replace("eval_", "eval/")] = val
            # Mapping training logs
            else:
                remapped_logs[f"train/{key}"] = val

        if remapped_logs:
            remapped_logs["train/global_step"] = state.global_step
            self._wandb.log(remapped_logs)


# =============================================================================
# Gradient projection phase callback
# =============================================================================


class _LoraProjectionPhaseCallback(TrainerCallback):
    """
    Drive projected gradient descent for the LoRA adapters.

    This callback folds the subspace projection into the descent *step* itself: it
    snapshots the LoRA weights just before ``optimizer.step()``
    (on_pre_optimizer_step), then projects the realised optimizer update
    Δ = θ_new − θ_old onto the frozen-W_0 SVD subspace and re-applies only the
    projected step (on_optimizer_step, project_lora_update).  Projecting the step —
    rather than re-projecting the absolute parameters after the fact — keeps
    ΔW = B·A confined exactly under AdamW's per-coordinate preconditioning and
    decoupled weight decay.

    `proj_steps` controls the phase length:
      - None: project for the entire run.
      - N:    project for the first N steps, then free the SVD buffers and continue
              with standard (unprojected) GD.
    """

    def __init__(self, proj_steps: int | None = None):
        self._proj_steps = proj_steps  # None = project for the whole run
        self._removed = False
        self._snapshot: dict = {}

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        # Snapshot θ_old before the optimizer mutates the LoRA weights so the
        # realised update can be projected in on_optimizer_step (true PGD).
        if self._removed:
            return
        model = kwargs.get("model")
        if model is not None:
            self._snapshot = snapshot_lora_parameters(model)

    def on_optimizer_step(self, args, state, control, **kwargs):
        # Project the realised optimizer update Δ = θ_new − θ_old onto the SVD
        # subspace and re-apply only the projected step.
        if self._removed:
            return
        model = kwargs.get("model")
        if model is not None and self._snapshot:
            project_lora_update(model, self._snapshot)
        self._snapshot = {}

    def on_step_end(self, args, state, control, **kwargs):
        # End of the projected phase: free the SVD buffers, switch to standard GD.
        if self._removed or self._proj_steps is None or state.global_step < self._proj_steps:
            return

        # Drop the (CPU-resident) SVD projection tensors held as plain attributes
        # on each LoRA module (see setup_lora_projection) so they are released once
        # the projected phase ends.
        model = kwargs.get("model")
        if model is not None:
            for module, buf_u, buf_vh in getattr(model, "_lora_proj_cleanup", []):
                for buf_name in (buf_u, buf_vh):
                    if hasattr(module, buf_name):
                        delattr(module, buf_name)
            model._lora_proj_cleanup = []

        self._removed = True
        if not args.local_rank or args.local_rank in (-1, 0):
            print(f"[LoRA proj] Ended projection phase at step {state.global_step}; switching to standard GD")


# =============================================================================
# Top-k checkpoint management
# =============================================================================


class _CheckpointRetentionCallback(TrainerCallback):
    """
    Retain a bounded set of checkpoints after each save, deleting the rest.

    strategy="last"  keeps the k most-recent checkpoints (by step).  This is what
                     last-k checkpoint averaging ("soup") needs and is more robust
                     than argmax selection on a noisy small-val metric.
    strategy="best"  keeps the k best-scoring checkpoints by metric_name.

    In both modes the Trainer's current best_model_checkpoint is always protected
    so load_best_model_at_end can still find it, even if it falls outside the
    window (so up to k+1 dirs may remain when the best is older than the last-k).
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
            if os.path.isdir(d) and os.path.basename(d).split("-")[-1].isdigit()
        ]
        return sorted(ckpts, key=lambda p: int(os.path.basename(p).split("-")[-1]))

    def _best_k(self, ckpts: list, state) -> list:
        metric_by_step = {
            int(e["step"]): e[self.metric_name] for e in state.log_history if self.metric_name in e and "step" in e
        }
        ranked = sorted(
            ckpts,
            key=lambda p: metric_by_step.get(int(os.path.basename(p).split("-")[-1]), float("-inf")),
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
                print(f"[ckpt-retention] Removed {os.path.basename(c)} " f"(keep {self.strategy}-{self.k} + best)")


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
    Build a HuggingFace Trainer for QA fine-tuning.

    Args:
        config: Training config dict.
        model: Loaded VLM (optionally with LoRA).
        processor: Corresponding processor.
        dataset: MRIVideoDataset or Subset for training.
        labels: Per-sample answer labels.
        task: Task name string.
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
        batch["raw_texts"] = texts
        batch["answer_label"] = [ex["answer_label"] for ex in examples]
        batch["path_label"] = [ex.get("path_label", "") for ex in examples]
        batch["question_type"] = [ex.get("question_type", "") for ex in examples]
        batch["question_type_id"] = [ex.get("question_type_id", -1) for ex in examples]
        batch["_temp_dir"] = tmpdir
        return batch

    if labels is None:
        labels = getattr(dataset, "path_labels", None)

    answer_options = config.get("answer_options", ["Normal", "Abnormal"])
    # Build weighted class sampler for path labels/answer options
    if answer_options != "None":
        answer_options = tuple(answer_options)
        print(f"Answer options for pathology labels: {answer_options}")
        # When use_multitask is set, compute inverse-frequency weights independently
        # per task so tasks with different Normal/Abnormal ratios don't crowd out each
        # other in the sampler.  Falls back to global weighting for single-task runs.
        if config.get("use_multitask", False) and getattr(dataset, "task_path_labels", None):
            sample_weights = []
            for task_labels in dataset.task_path_labels:
                _, task_w = build_class_weights(
                    task_labels, answer_options=answer_options, t=config.get("class_weight_temp", 1)
                )
                sample_weights.extend(task_w)
        else:
            _, sample_weights = build_class_weights(
                labels, answer_options=answer_options, t=config.get("class_weight_temp", 1)
            )
    # >0 trains on the natural label distribution for this many optimizer steps before
    # the inverse-frequency weighting kicks in.
    sampler_warmup_steps = int(config.get("sampler_warmup_steps", 0) or 0)
    sampler = build_weighted_sampler(sample_weights, warmup_steps=sampler_warmup_steps) if labels else None
    if sampler_warmup_steps > 0 and sampler is not None:
        print(f"Weighted sampling delayed until optimizer step {sampler_warmup_steps}")

    class QATrainer(Trainer):
        """Trainer with GPU cleanup, QA eval metrics, and filtered W&B logging."""

        def __init__(
            self,
            *args,
            sampler=None,
            pad_token_id=None,
            proj_penalty_weight=0.0,
            proj_penalty_normalize=True,
            **kwargs,
        ):
            super().__init__(*args, **kwargs)
            self._sampler = sampler
            self._pad_token_id = pad_token_id
            self._proj_penalty_weight = proj_penalty_weight
            self._proj_penalty_normalize = proj_penalty_normalize
            self._pending_subspace_penalty = None
            self._eval_preds: list = []
            self._eval_labels: list = []
            self._eval_qtypes: list = []
            self._eval_qtype_ids: list = []
            self._eval_path_labels: list = []

        def _get_train_sampler(self, train_dataset=None):
            # Return the precomputed DelayedWeightedSampler and let the base Trainer
            # build + accelerate.prepare the dataloader, so it is correctly sharded
            if self._sampler is not None:
                return self._sampler
            return super()._get_train_sampler(train_dataset)

        def log(self, logs, *args, **kwargs):
            """Augment eval logs with QA metrics and print a readable summary."""
            is_main = not self.args.local_rank or self.args.local_rank in (-1, 0)

            if self._pending_subspace_penalty is not None and "eval_loss" not in logs:
                logs["subspace_penalty"] = self._pending_subspace_penalty
                self._pending_subspace_penalty = None

            if "eval_loss" in logs and is_main:
                eval_loss = logs["eval_loss"]
                if self._eval_preds:
                    qa_overall, qa_summary = compute_qa_metrics(
                        self._eval_labels,
                        self._eval_preds,
                        question_type_ids=self._eval_qtype_ids,
                        question_types=self._eval_qtypes,
                    )
                    per_type_metrics = {
                        f"eval_type_{str(qt).replace(' ', '_').replace('/', '_')}_{m}": info[m]
                        for qt, info in qa_summary.get("per_type", {}).items()
                        for m in ("accuracy", "macro_f1")
                    }
                    clinical = (
                        compute_clinical_metrics(self._eval_labels, self._eval_preds, self._eval_path_labels)
                        if self._eval_path_labels
                        else {}
                    )
                    # Update in-place so the same dict object that super().evaluate()
                    # passes to on_evaluate (and EarlyStoppingCallback) already
                    # contains these metrics when the callback fires.
                    logs.update(
                        {
                            "eval_accuracy": qa_overall["accuracy"],
                            "eval_macro_f1": qa_overall["macro_f1"],
                            # **per_type_metrics,
                            **{f"eval_clinical_{k}": v for k, v in clinical.items() if isinstance(v, float)},
                        }
                    )
                    print(f"\n{'=' * 80}")
                    print(
                        f"Eval @ step {self.state.global_step}  |  epoch {self.state.epoch:.1f}  |  loss={eval_loss:.4f}"
                    )
                    print(f"  Accuracy: {qa_overall['accuracy']:.4f}  |  Macro-F1: {qa_overall['macro_f1']:.4f}")
                    if clinical:
                        print(
                            f"  Balanced accuracy: {clinical.get('balanced_accuracy', 0):.4f}"
                            f"  (Normal acc={clinical.get('normal_accuracy', 0):.4f}"
                            f"  Abnormal acc={clinical.get('abnormal_accuracy', 0):.4f}"
                            f"  n_abn={clinical.get('n_abnormal', 0)})"
                        )
                    for qt, info in qa_summary.get("per_type", {}).items():
                        print(
                            f"  type {str(qt):>35s}: acc={info['accuracy']:.4f}  F1={info['macro_f1']:.4f}  n={info['n_samples']}"
                        )
                    print("=" * 80)
                else:
                    print(f"\n{'=' * 80}")
                    print(
                        f"Eval @ step {self.state.global_step}  |  epoch {self.state.epoch:.1f}  |  loss={eval_loss:.4f}"
                    )
                    print("=" * 80)
            super().log(logs, *args, **kwargs)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            raw_texts = inputs.pop("raw_texts", None)
            answer_label = inputs.pop("answer_label", None)
            path_label = inputs.pop("path_label", None)
            question_type = inputs.pop("question_type", None)
            question_type_id = inputs.pop("question_type_id", None)
            inputs.pop("_temp_dir", None)

            try:
                outputs = model(**inputs)
                loss = outputs.loss
                # Soft subspace-alignment penalty (see lib.model.lora_subspace_penalty).
                if self._proj_penalty_weight > 0:
                    pen = lora_subspace_penalty(self.model, normalize=self._proj_penalty_normalize)
                    loss = loss + self._proj_penalty_weight * pen.to(loss.dtype)
                    # print(f"Adding subspace penalty: {self._proj_penalty_weight * pen.to(loss.dtype)}")
                    if self.state.global_step % self.args.logging_steps == 0 and (self.args.local_rank in (-1, 0)):
                        # Stash it for the next log() flush so it rides along with the
                        # other train scalars instead of needing its own wandb.log call.
                        self._pending_subspace_penalty = float(pen.detach())
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                seq_len = inputs["input_ids"].shape[-1]
                pretty_print_qa(
                    prompt_text=raw_texts[0] if raw_texts else "",
                    model_output="Out of memory",
                    header=f"=== OOM at seq_len={seq_len}, skipping batch ===",
                )
                raise RuntimeError()

            # is_logging_step = self.state.global_step % self.args.logging_steps == 0
            # is_main = not self.args.local_rank or self.args.local_rank in (-1, 0)

            # if is_logging_step and is_main:
            #     labels_t = inputs.get("labels")
            #     print(f"\n{'=' * 80}\nTraining Step {self.state.global_step}  |  loss={loss.detach().item():.4f}")
            #     if raw_texts and labels_t is not None and outputs.logits is not None:
            #         pred_ids = outputs.logits[:, :-1, :].argmax(dim=-1)
            #         mask = labels_t[0, 1:] != -100
            #         if mask.any():
            #             decoded = self.processing_class.decode(pred_ids[0][mask].tolist(), skip_special_tokens=False)
            #             pretty_print_qa(
            #                 prompt_text=raw_texts[0],
            #                 model_output=decoded,
            #                 header=f"Training sample (step {self.state.global_step})",
            #             )
            #     print("=" * 80)

            # Accumulate greedy predictions during eval for QA metrics
            if not self.model.training and answer_label is not None and outputs.logits is not None:
                labels_t = inputs.get("labels")
                if labels_t is not None:
                    pred_ids = outputs.logits[:, :-1, :].argmax(dim=-1)
                    for i, lbl in enumerate(answer_label):
                        mask = labels_t[i, 1:] != -100
                        decoded = (
                            re.sub(
                                r"<think>.*?</think>",
                                "",
                                self.processing_class.decode(pred_ids[i][mask].tolist(), skip_special_tokens=True),
                                flags=re.DOTALL,
                            ).strip()
                            if mask.any()
                            else ""
                        )
                        self._eval_preds.append(decoded)
                        self._eval_labels.append(lbl)
                        self._eval_qtypes.append(question_type[i] if question_type else "")
                        self._eval_qtype_ids.append(question_type_id[i] if question_type_id else -1)
                        self._eval_path_labels.append(path_label[i] if path_label else "")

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
            self._eval_path_labels.clear()
            metrics = super().evaluate(
                eval_dataset=eval_dataset,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
            # Inject QA and clinical metrics into the returned dict so that
            # load_best_model_at_end / metric_for_best_model="eval_accuracy" works
            # correctly (the base Trainer only knows about eval_loss).
            is_main = not self.args.local_rank or self.args.local_rank in (-1, 0)
            if self._eval_preds:
                qa_overall, _ = compute_qa_metrics(
                    self._eval_labels,
                    self._eval_preds,
                    question_type_ids=self._eval_qtype_ids,
                    question_types=self._eval_qtypes,
                )
                metrics["eval_accuracy"] = qa_overall["accuracy"]
                metrics["eval_macro_f1"] = qa_overall["macro_f1"]
                if self._eval_path_labels:
                    clinical = compute_clinical_metrics(self._eval_labels, self._eval_preds, self._eval_path_labels)
                    # Key must match what log() writes to log_history so that
                    # load_best_model_at_end and EarlyStoppingCallback can find it.
                    metrics["eval_clinical_balanced_accuracy"] = clinical["balanced_accuracy"]
                    metrics["eval_abnormal_accuracy"] = clinical["abnormal_accuracy"]
                    metrics["eval_normal_accuracy"] = clinical["normal_accuracy"]
                    metrics["eval_clinical_mcc"] = clinical.get("mcc", 0.0)
            _maybe_gc_and_empty_cuda()
            return metrics

    base_output_dir = config.get("save_dir").format(dataset_name=config.get("dataset_name"))
    output_dir = os.path.join(base_output_dir, fold_tag) if fold_tag else base_output_dir
    has_eval = eval_dataset is not None
    has_clinical = labels is not None and has_eval

    # Select ckpts on MCC: collapse-robust (~0 when the model predicts one class) and less
    # noisy than balanced-accuracy on tiny abnormal counts; falls back to macro F1-score.
    best_metric = "eval_clinical_mcc" if has_clinical else ("eval_macro_f1" if has_eval else None)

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
        ddp_find_unused_parameters=config.get("ddp_find_unused_parameters", True),
        label_names=["labels"],
        remove_unused_columns=False,
        report_to="none",  # W&B handled by _FilteredWandbCallback
    )

    if config.get("use_lora", False):
        model.enable_input_require_grads()

    callbacks = []
    # Only needed while there is a uniform phase to step out of.
    if getattr(sampler, "warmup_steps", 0) > 0:
        callbacks.append(_SamplerWarmupCallback(sampler))
    if wandb_enabled(config):
        callbacks.append(_FilteredWandbCallback())
    if has_eval:
        early_stopping_patience = config.get("early_stopping_patience", 5)
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))
        callbacks.append(
            _CheckpointRetentionCallback(
                k=config.get("save_total_limit", 3),
                strategy=config.get("checkpoint_retention", "last"),
                metric_name=best_metric,
                greater_is_better=True,
            )
        )

    # Projects the realised LoRA update onto the SVD subspace every step through callback
    # while an integer ends the projected phase and frees the SVD buffers at that step.
    proj_steps = config.get("lora_grad_projection_steps", None)
    proj_mode = config.get("lora_proj_mode", "hard")
    proj_penalty_weight = config.get("lora_proj_penalty_weight", 0.0) if proj_mode == "penalty" else 0.0
    proj_penalty_normalize = config.get("lora_proj_penalty_normalize", True)
    if (
        config.get("lora_grad_projection", False)
        and proj_mode == "hard"
        and getattr(model, "_lora_proj_cleanup", None)
    ):
        proj_steps = config.get("lora_grad_projection_steps", None)
        callbacks.append(_LoraProjectionPhaseCallback(proj_steps=int(proj_steps) if proj_steps is not None else None))

    return QATrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
        callbacks=callbacks,
        sampler=sampler,
        processing_class=processor,
        pad_token_id=pad_token_id,
        proj_penalty_weight=proj_penalty_weight,
        proj_penalty_normalize=proj_penalty_normalize,
    )
