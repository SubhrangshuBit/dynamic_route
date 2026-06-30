# coding=utf-8
"""
MRI video dataset wrapper, video content builder, and HuggingFace Trainer setup
for vision-language QA fine-tuning.
"""

import gc
import os
import re
import shutil
import tempfile
from collections import Counter

import torch
import torch.nn.functional as F
from transformers.integrations import WandbCallback
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import Trainer, TrainerCallback, TrainingArguments, EarlyStoppingCallback

from lib.model import snapshot_lora_parameters, project_lora_update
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


def _compute_focal_loss(logits: torch.Tensor, labels: torch.Tensor, gamma: float) -> torch.Tensor:
    """
    Focal cross-entropy loss (Lin et al. 2017).

    Down-weights easy (high-confidence) tokens and focuses gradient on hard
    examples, which helps when the model confidently memorises the majority
    class.  gamma=0 reduces to standard cross-entropy.

    Reuses the logit tensor already materialised by the model forward pass so
    there is no additional memory overhead beyond a single (B*(T-1),) float
    tensor for the per-token CE values.

    Args:
        logits: (B, T, V) model output logits (bfloat16 / float32).
        labels: (B, T) token labels with -100 for ignored positions.
        gamma:  Focusing parameter ≥ 0.  Typical values: 0.5–2.0.
    """
    B, T, V = logits.shape
    shift_logits = logits[..., :-1, :].contiguous().view(-1, V)  # (B*(T-1), V)
    shift_labels = labels[..., 1:].contiguous().view(-1)  # (B*(T-1),)
    ce = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="none")
    p_t = torch.exp(-ce)  # confidence on correct token
    focal_weight = (1.0 - p_t) ** gamma
    valid = (shift_labels != -100).float()
    return (focal_weight * ce * valid).sum() / valid.sum().clamp(min=1)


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


def build_weighted_sampler(sample_weights, num_samples=None):
    """Build a WeightedRandomSampler from per-sample weights.

    num_samples is the number of draws per epoch (defaults to len(sample_weights)).
    Setting it above the dataset size gives the majority class fuller coverage even
    while the minority is oversampled (see ``sampler_oversample_factor``).
    """
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float64),
        num_samples=num_samples or len(sample_weights),
        replacement=True,
    )


# =============================================================================
# W&B custom callback
# =============================================================================
class _FilteredWandbCallback(WandbCallback):
    """WandbCallback that logs only the metrics we care about."""

    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        if self._wandb is None or not state.is_world_process_zero:
            return
        if not self._initialized:
            self.setup(args, state, model)

        remapped_logs = {}
        for key, val in (logs or {}).items():
            # Mapping evaluation logs
            if key.startswith("eval_"):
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

        # Free the SVD projection buffers that were registered on each LoRA
        # module.  Without this they stay in GPU memory for the rest of training.
        model = kwargs.get("model")
        if model is not None:
            for module, buf_u, buf_vh in getattr(model, "_lora_proj_cleanup", []):
                for buf_name in (buf_u, buf_vh):
                    module._buffers.pop(buf_name, None)
                    module._non_persistent_buffers_set.discard(buf_name)
            model._lora_proj_cleanup = []

        self._removed = True
        if not args.local_rank or args.local_rank in (-1, 0):
            print(f"[LoRA proj] Ended projection phase at step {state.global_step}; switching to standard GD")


# =============================================================================
# Top-k checkpoint management
# =============================================================================


class _TopKCheckpointCallback(TrainerCallback):
    """
    Keep only the top-k checkpoints ranked by an evaluation metric.

    The HuggingFace Trainer's built-in save_total_limit retains the *most
    recent* N checkpoints (plus the current best). This callback instead
    retains the *best-scoring* k checkpoints and deletes every checkpoint
    that falls outside that set immediately after it is saved.

    The current best_model_checkpoint (tracked by the Trainer for
    load_best_model_at_end) is never deleted even if it somehow ends up
    outside the top-k window, because by definition the top-1 entry is
    always the best.
    """

    def __init__(self, metric_name: str, k: int = 3, greater_is_better: bool = True):
        self.metric_name = metric_name
        self.k = k
        self.greater_is_better = greater_is_better
        self._tracked: list = []  # [(score, checkpoint_path), ...]

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        # Find the most recent eval log entry that contains the metric.
        metric_val = None
        for entry in reversed(state.log_history):
            if self.metric_name in entry:
                metric_val = entry[self.metric_name]
                break
        if metric_val is None:
            return

        ckpt_path = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_path):
            return

        self._tracked.append((metric_val, ckpt_path))
        # Sort best-first.
        self._tracked.sort(key=lambda x: x[0], reverse=self.greater_is_better)

        while len(self._tracked) > self.k:
            score, worst_path = self._tracked.pop()
            if os.path.isdir(worst_path):
                shutil.rmtree(worst_path)
                print(
                    f"[TopKCheckpoint] Removed {os.path.basename(worst_path)}"
                    f" (score={score:.4f}, outside top-{self.k} for {self.metric_name})"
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
    answer_options = tuple(config.get("answer_options", ["Normal", "Abnormal"]))

    # When use_multitask is set, compute inverse-frequency weights independently
    # per task so tasks with different Normal/Abnormal ratios don't crowd out each
    # other in the sampler.  Falls back to global weighting for single-task runs.
    if config.get("use_multitask", False) and getattr(dataset, "task_path_labels", None):
        sample_weights = []
        for task_labels in dataset.task_path_labels:
            _, task_w = build_class_weights(task_labels, answer_options=answer_options)
            sample_weights.extend(task_w)
    else:
        _, sample_weights = build_class_weights(labels, answer_options=answer_options)
    # Draw more samples per epoch than the dataset size so the undersampled
    # majority class still gets broad coverage while the minority is oversampled.
    oversample_factor = config.get("sampler_oversample_factor", 2.0)
    num_samples = int(len(sample_weights) * oversample_factor) if labels else None
    sampler = build_weighted_sampler(sample_weights, num_samples=num_samples) if labels else None

    class QATrainer(Trainer):
        """Trainer with GPU cleanup, QA eval metrics, and filtered W&B logging."""

        def __init__(self, *args, sampler=None, pad_token_id=None, focal_gamma=0.0, **kwargs):
            super().__init__(*args, **kwargs)
            self._sampler = sampler
            self._pad_token_id = pad_token_id
            self._focal_gamma = focal_gamma
            self._eval_preds: list = []
            self._eval_labels: list = []
            self._eval_qtypes: list = []
            self._eval_qtype_ids: list = []
            self._eval_path_labels: list = []

        def _get_train_sampler(self, train_dataset=None):
            # Return the precomputed WeightedRandomSampler and let the base Trainer
            # build + accelerate.prepare the dataloader, so it is correctly sharded
            # across DDP ranks (overriding get_train_dataloader with a raw DataLoader
            # would skip preparation, duplicating data and inflating step/epoch counts).
            if self._sampler is not None:
                return self._sampler
            return super()._get_train_sampler(train_dataset)

        def log(self, logs, *args, **kwargs):
            """Augment eval logs with QA metrics and print a readable summary."""
            is_main = not self.args.local_rank or self.args.local_rank in (-1, 0)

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
                            **per_type_metrics,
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
                # Focal loss focuses gradient on hard/uncertain tokens, reducing the
                # model's ability to coast on majority-class shortcuts.  Falls back to
                # the model's standard CE loss when focal_gamma == 0 (default).
                if self._focal_gamma > 0 and outputs.logits is not None and inputs.get("labels") is not None:
                    loss = _compute_focal_loss(outputs.logits, inputs["labels"], self._focal_gamma)
                else:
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

            is_logging_step = self.state.global_step % self.args.logging_steps == 0
            is_main = not self.args.local_rank or self.args.local_rank in (-1, 0)

            if is_logging_step and is_main:
                labels_t = inputs.get("labels")
                print(f"\n{'=' * 80}\nTraining Step {self.state.global_step}  |  loss={loss.detach().item():.4f}")
                if raw_texts and labels_t is not None and outputs.logits is not None:
                    pred_ids = outputs.logits[:, :-1, :].argmax(dim=-1)
                    mask = labels_t[0, 1:] != -100
                    if mask.any():
                        decoded = self.processing_class.decode(pred_ids[0][mask].tolist(), skip_special_tokens=False)
                        pretty_print_qa(
                            prompt_text=raw_texts[0],
                            model_output=decoded,
                            header=f"Training sample (step {self.state.global_step})",
                        )
                print("=" * 80)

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
            _maybe_gc_and_empty_cuda()
            return metrics

    base_output_dir = config.get("save_dir").format(dataset_name=config.get("dataset_name"))
    output_dir = os.path.join(base_output_dir, fold_tag) if fold_tag else base_output_dir
    has_eval = eval_dataset is not None
    # Clinical metrics are available when path_labels exist (used for weighted sampling).
    # Prefer balanced_accuracy as the best-model criterion; fall back to eval_accuracy.
    has_clinical = labels is not None and has_eval
    best_metric = "eval_clinical_balanced_accuracy" if has_clinical else ("eval_accuracy" if has_eval else None)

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
        # save_total_limit is intentionally omitted here; _TopKCheckpointCallback
        # manages retention of the best-k checkpoints and deletes the rest
        # immediately after each save.  The Trainer's own limit would instead
        # keep the most-recent N, which is the wrong ordering criterion.
        eval_strategy="steps" if has_eval else "no",
        # Align eval cadence with save cadence so every saved checkpoint has a
        # corresponding eval metric.
        eval_steps=config.get("save_steps", 100) if has_eval else None,
        load_best_model_at_end=has_eval,
        # Prefer balanced_accuracy (catches majority-class collapse) when path_labels
        # are available; fall back to eval_accuracy otherwise.  Both are injected into
        # the metrics dict by the custom evaluate() override.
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

    # Focal loss: gamma=0 → standard CE (off by default).  Enable via
    # focal_loss: True + focal_gamma: 2.0 in train_config.yml.
    focal_gamma = config.get("focal_gamma", 0.0) if config.get("focal_loss", False) else 0.0

    callbacks = [_FilteredWandbCallback()]
    if has_eval:
        early_stopping_patience = config.get("early_stopping_patience", 5)
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))
        top_k = config.get("save_total_limit", 3)
        callbacks.append(
            _TopKCheckpointCallback(
                metric_name=best_metric,
                k=top_k,
                greater_is_better=True,
            )
        )
    # Register the projection-phase callback whenever update projection is on.
    # It projects the realised LoRA update onto the SVD subspace every step (exact
    # confinement under AdamW); proj_steps=None means project for the whole run,
    # while an integer ends the projected phase and frees the SVD buffers at that step.
    proj_steps = config.get("lora_grad_projection_steps", None)
    if config.get("lora_grad_projection", False) and getattr(model, "_lora_proj_cleanup", None):
        proj_steps_int = int(proj_steps) if proj_steps is not None else None
        callbacks.append(_LoraProjectionPhaseCallback(proj_steps=proj_steps_int))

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
        focal_gamma=focal_gamma,
    )
