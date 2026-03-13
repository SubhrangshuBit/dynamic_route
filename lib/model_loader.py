# coding=utf-8
"""
Model loading, video-content building, dataset wrapper, and HuggingFace Trainer
setup for vision-language QA training (e.g. Qwen3-VL with LoRA on radiology
NIfTI → video). Videos are built in dataloader workers via MRIVideoDataset.
"""

import gc
import os
import tempfile
import warnings
from collections import Counter

import torch
import numpy as np
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, Subset, WeightedRandomSampler
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)

from lib.prompt_file import SYSTEM_PROMPT_QA, prompts_list
from utils.utils import (
    compute_token_stats,
    get_assistant_marker_variants,
    images_to_video,
    load_video_with_metadata,
    mask_labels_for_assistant,
    pretty_print_qa,
    select_slices,
)


# =============================================================================
# Warnings
# =============================================================================

def _setup_warnings():
    """Suppress noisy library warnings during training."""
    warnings.filterwarnings("ignore", message=".*torchcodec.*")
    warnings.filterwarnings("ignore", message=".*torchvision.*")
    warnings.filterwarnings("ignore", message=".*TorchCodec.*")
    warnings.filterwarnings("ignore", message=".*torch_dtype.*")
    warnings.filterwarnings("ignore", message=".*TRANSFORMERS_CACHE.*")
    warnings.filterwarnings("ignore", message=".*use_cache.*")
    warnings.filterwarnings("ignore", message=".*video decoding.*")
    warnings.filterwarnings("ignore", message=".*deprecated.*video.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="transformers.video_processing_utils")
    warnings.filterwarnings("ignore", category=UserWarning, module="transformers.video_utils")
    warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.utils.checkpoint")
    warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
    warnings.filterwarnings("ignore", category=DeprecationWarning)


_setup_warnings()


def _maybe_gc_and_empty_cuda():
    """
    Run Python GC and, if CUDA is available, empty the CUDA cache.

    Called after loss/metrics logging to reduce memory fragmentation.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# Model loading
# =============================================================================

def freeze_all(model):
    """Set requires_grad=False for all parameters of `model`."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_vision(model):
    """Set requires_grad=True for the visual encoder, if present."""
    if hasattr(model, "visual"):
        for p in model.visual.parameters():
            p.requires_grad = True


def unfreeze_vision_merger(model):
    """
    Set requires_grad=True for the vision-merging module, if present.

    Handles common attribute names used by vision-language models.
    """
    candidate_attrs = [
        "multi_modal_projector",
        "vision_merger",
        "vision_proj",
        "visual_proj",
    ]
    for name in candidate_attrs:
        module = getattr(model, name, None)
        if module is not None:
            for p in module.parameters():
                p.requires_grad = True
            print(f"[model_loader] Unfroze vision merger module: {name}")
            break


def load_model(config: dict):
    """
    Load a vision-language model and processor from config.

    Supports optional LoRA via PEFT. Sets processor length and padding, and
    aligns pad/eos/bos token ids on model config and generation_config.

    Args:
        config: Dict with at least "model_id", "train_max_len"; optional
            "hf_read_token", "device_map", "use_lora", "lora_r", "lora_alpha",
            "lora_dropout", "lora_target_modules".

    Returns:
        (model, processor): The model (possibly PEFT-wrapped) and processor.
    """
    model_id = config["model_id"]
    train_max_len = config["train_max_len"]
    hf_read_token = config.get("hf_read_token")
    device_map = config.get("device_map", "auto")

    model_kwargs = dict(
        token=hf_read_token,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        ignore_mismatched_sizes=True,
        attn_implementation="flash_attention_2",
    )
    model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
    processor = AutoProcessor.from_pretrained(model_id, token=hf_read_token)

    if config.get("use_lora", False):
        from peft import LoraConfig, get_peft_model
        peft_config = LoraConfig(
            r=config.get("lora_r", 64),
            lora_alpha=config.get("lora_alpha", 128),
            lora_dropout=config.get("lora_dropout", 0.05),
            target_modules=config.get("lora_target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"]),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)
        print("=== MODEL PARAMETERS ===")
        model.print_trainable_parameters()

    # Optionally unfreeze vision components when using LoRA
    if config.get("train_vision_encoder", False):
        unfreeze_vision(model)
        print("[model_loader] Vision encoder set to trainable via config.train_vision_encoder")
    if config.get("train_vision_merger", False):
        unfreeze_vision_merger(model)
        print("[model_loader] Vision merger set to trainable via config.train_vision_merger")

    trainable = [(n, p.shape) for n, p in model.named_parameters() if p.requires_grad]
    # Should only show lora_A and lora_B layers
    print(f"Trainable parameters: {len(trainable)}")
    print("="*50 + "\n")

    processor.model_max_length = train_max_len
    processor.padding_side = "right"
    for cfg in [model.config, getattr(model, "generation_config", None)]:
        if cfg is None:
            continue
        cfg.pad_token_id = processor.tokenizer.pad_token_id
        cfg.eos_token_id = processor.tokenizer.eos_token_id
        cfg.bos_token_id = processor.tokenizer.bos_token_id

    return model, processor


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
):
    """
    Build content chunks (text + video placeholders) and write videos to disk.

    Used both for one-off batch building and for pre-caching. For each modality
    and volume, slices are converted to a single video file and metadata is
    loaded; content_chunks follow the template: context → MRI study → sequences
    → question.

    Args:
        example: Sample dict with "id", "qa" (with "Question"), and key
            `sample_key` mapping to modality -> list of volume (list of PIL).
        sample_key: Key in example for modality images (e.g. "full_modality_images").
        context: Clinical/text context string.
        num_slice: Max slices per volume (passed to select_slices).
        img_size: Target spatial size for video frames.
        video_folder: Base directory; per-sample dir is video_folder + "/" + example["id"].
        temporal_merge_size: Frame count multiple for video (see images_to_video).

    Returns:
        (content_chunks, video_paths, video_metadata): Lists of chunk dicts,
        paths to .mp4 files, and VideoMetadata objects.
    """
    modality_keys, volumes_per_modality = select_slices(
        sample=example, sample_key=sample_key, num_slice=num_slice
    )
    if not modality_keys:
        return (
            [{"type": "text", "text": f"{context}\n"
            f"MRI Study:\n"
            f"- Available MR sequences: none.\n"}],
            [],
            [],
        )
    if len(modality_keys) != len(volumes_per_modality):
        min_len = min(len(modality_keys), len(volumes_per_modality))
        modality_keys = modality_keys[:min_len]
        volumes_per_modality = volumes_per_modality[:min_len]

    modality_list_str = ", ".join(modality_keys)
    content_chunks = [
            {
                "type": "text",
                "text": (
                    f"{context}\n"
                    f"MRI Study:\n"
                    f"- Imaging sequences: {modality_list_str}.\n"
                ),
            },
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
# MRI Video Dataset (videos built in __getitem__, parallelized by DataLoader)
# =============================================================================

class MRIVideoDataset(Dataset):
    """
    Wraps a RadiologyDataset and builds videos in __getitem__.

    Uses a tempfile.TemporaryDirectory() per sample; videos are written there,
    then read into memory as bytes before the tmpdir is deleted (OS cleanup).
    Returns {"text", "videos_bytes", "video_metadata", "id"}. Collate_fn writes
    bytes back to a batch TemporaryDirectory for the processor, then attaches
    that tmpdir to the batch so it is cleaned when the batch is GC'd.
    """

    def __init__(self, dataset, config, processor):
        self.dataset = dataset
        self.config = config
        self.processor = processor
        # Per-sample labels and global label counts precomputed in RadiologyDataset
        self.labels = getattr(dataset, "sample_labels", None)
        self.global_answer_counts = getattr(dataset, "global_answer_counts", None)
        self.num_slice = config.get("num_slice")
        self.img_size = config.get("img_size")
        self.temporal_merge_size = config.get("temporal_merge_size", 8)
        self.video_folder = config.get("video_folder", "/scratch/1043864.1.h200").format(dataset_name=config.get("dataset_name"))
        os.makedirs(self.video_folder, exist_ok=True)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        with tempfile.TemporaryDirectory(dir=self.video_folder) as tmpdir:
            content_chunks, videos, video_metadata = build_video_content(
                example,
                sample_key="full_modality_images",
                context=example["context"],
                num_slice=self.num_slice,
                img_size=self.img_size,
                video_folder=tmpdir,
                temporal_merge_size=self.temporal_merge_size,
            )
            if not videos:
                return None
            # Load video bytes into memory before tmpdir is deleted
            videos_bytes = [open(p, "rb").read() for p in videos]

        system_prompt = SYSTEM_PROMPT_QA + "\n\n" + prompts_list["Multiple Choice QA"]
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_chunks},
            {"role": "assistant", "content": example["qa"]["Answer"]},
        ]
        text = self.processor.apply_chat_template(
            conv, add_generation_prompt=False, tokenize=False
        )
        return {
            "text": text,
            "videos_bytes": videos_bytes,
            "video_metadata": video_metadata,
            "id": example["id"],
            "answer_label": example["qa"]["Answer"],   # e.g. "A", "B", "C"
        }


# =============================================================================
# Imbalance utilities: weighted sampler + class loss weights
# =============================================================================

def build_class_weights(labels, answer_options=("A", "B", "C"), global_counts=None):
    """
    Compute inverse-frequency class weights from dataset labels.

    Args:
        labels: Iterable of per-sample labels (aligned with dataset indices).
        answer_options: Ordered tuple of valid answer letters.
        global_counts: Optional dict mapping class -> count, e.g. aggregated
            over all QAs. If not provided, counts are computed from labels.

    Returns:
        class_weights (dict[str, float]): e.g. {"A": 12.2, "B": 0.52, "C": 4.1}
        sample_weights (list[float]): per-sample weight aligned with labels.
    """
    # Normalize labels to known options (fallback to first option)
    clean_labels = []
    for ans in labels:
        if ans in answer_options:
            clean_labels.append(ans)
        else:
            clean_labels.append(answer_options[0])

    if global_counts is not None:
        counts = Counter({opt: global_counts.get(opt, 0) for opt in answer_options})
    else:
        counts = Counter(clean_labels)

    total = sum(counts.values()) or len(clean_labels)
    n_cls = len(answer_options)
    print("=== Class distribution ===")
    for opt in answer_options:
        print(f"  {opt}: {counts.get(opt, 0):>5}  "
              f"weight={total / (n_cls * max(counts.get(opt, 1), 1)):.3f}")
    print("=" * 26)

    class_weights = {
        opt: total / (n_cls * max(counts.get(opt, 1), 1))
        for opt in answer_options
    }
    sample_weights = [class_weights[lbl] for lbl in clean_labels]
    return class_weights, sample_weights


def build_weighted_sampler(sample_weights):
    """
    Build a WeightedRandomSampler from pre-computed per-sample weights.

    With replacement=True, minority-class samples are drawn more frequently
    which compensates for imbalance at batch_size=1.
    """
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float64),
        num_samples=len(sample_weights),
        replacement=True,
    )


# =============================================================================
# Trainer: collate, trainer class, and loader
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
    Build a HuggingFace Trainer for QA training with the given model, processor,
    and dataset.

    Args:
        config: Training config (save_dir, batch size, LR, logging, etc.).
        model: Loaded VLM (e.g. Qwen3-VL, optionally with LoRA).
        processor: Corresponding processor (tokenizer + image/video handling).
        dataset: MRIVideoDataset or Subset for training.
        labels: Per-sample labels aligned with dataset indices.
        task: Task name (e.g. "QA"); reserved for future use.
        num_training_epoch: Number of training epochs.
        eval_dataset: Optional dataset/Subset for validation. When provided,
            eval loss is computed each epoch and logged to TensorBoard.
        fold_tag: Optional string appended to output_dir (e.g. "fold_1") so
            each fold writes to its own subdirectory.

    Returns:
        Trainer (QATrainer) instance, ready for .train().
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
        # Write in-memory video bytes to a batch temp dir so processor can read paths
        tmpdir = tempfile.TemporaryDirectory(dir=config.get("video_folder").format(dataset_name=config.get("dataset_name")))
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
        batch["raw_texts"]    = texts
        batch["answer_label"] = [ex["answer_label"] for ex in examples]
        # Keep tmpdir alive until batch is discarded (then OS cleans up)
        batch["_temp_dir"] = tmpdir
        return batch

    # ------------------------------------------------------------------
    # Build class weights + sampler from dataset labels (once, upfront)
    # ------------------------------------------------------------------
    # Prefer labels/global counts precomputed in MRIVideoDataset/RadiologyDataset.
    if labels is None:
        labels = getattr(dataset, "labels", None)
    global_counts = getattr(dataset, "global_answer_counts", None)
    answer_options = tuple(config.get("answer_options", list(set(labels))))
    # class_weights, sample_weights = build_class_weights(labels, answer_options, global_counts)
    # weighted_sampler = build_weighted_sampler(sample_weights)

    # Token IDs for each answer option letter (used for prob extraction)
    option_token_ids = {
        opt: processor.tokenizer.encode(opt, add_special_tokens=False)[0]
        for opt in answer_options
    }

    class QATrainer(Trainer):
        """
        Trainer with:
          Prediction probability storage — softmax over option tokens,
          flushed to <output_dir>/pred_probs.jsonl each epoch.
        """

        def __init__(self, *args, pad_token_id=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._pad_token_id  = pad_token_id

        # ----------------------------------------------------------
        # inject WeightedRandomSampler
        # ----------------------------------------------------------
        # def _get_train_sampler(self, *args, **kwargs):
        #     return weighted_sampler

        # ----------------------------------------------------------
        # compute loss and log
        # ----------------------------------------------------------
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            raw_texts    = inputs.pop("raw_texts",    None)
            inputs.pop("answer_label", None)   # not a model input — must be removed
            inputs.pop("_temp_dir",    None)

            try:
                outputs = model(**inputs)
                loss    = outputs.loss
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

            # ── Token stats + logging ──────────────────────────────────────
            input_ids = inputs.get("input_ids")
            labels_t  = inputs.get("labels")
            if input_ids is not None and labels_t is not None and self._pad_token_id is not None:
                token_stats = compute_token_stats(input_ids, labels_t, self._pad_token_id)
            else:
                token_stats = None

            is_logging_step = (self.state.global_step % self.args.logging_steps == 0)
            is_main = (not self.args.local_rank or self.args.local_rank in (-1, 0))

            tb_metrics = {
                # "loss/train" and "loss/eval" share the same TensorBoard plot
                # because TensorBoard groups scalars by their tag prefix (before "/")
                "loss/train": orig_loss,
            }

            if token_stats is not None:
                actual, answer, prompt, padded, bs = token_stats
                tb_metrics["qa/total_tokens"]  = actual
                tb_metrics["qa/answer_tokens"] = answer
                tb_metrics["qa/prompt_tokens"] = prompt

            if is_logging_step and is_main:
                self.log(tb_metrics)
                print("\n" + "=" * 80)
                print(f"Training Step {self.state.global_step}")
                print("-" * 80)
                if token_stats is not None:
                    actual, answer, prompt, padded, bs = token_stats
                    print(f"Token Counts (batch_size={bs}):")
                    print(f"  QA: {actual:>6} total | {answer:>5} answer | {prompt:>6} prompt")
                print("-" * 80)
                print(f"Loss: {orig_loss:.4f}  ")
                if raw_texts and labels_t is not None and outputs.logits is not None:
                    pred_ids = outputs.logits[:, :-1, :].argmax(dim=-1)
                    mask = labels_t[0, 1:] != -100
                    if mask.any():
                        decoded = self.tokenizer.decode(
                            pred_ids[0][mask].tolist(), skip_special_tokens=False
                        )
                        pretty_print_qa(
                            prompt_text=raw_texts[0],
                            model_output=decoded,
                            header=f"Training sample (step {self.state.global_step})",
                        )

            if return_outputs:
                return (loss, outputs)
            del outputs
            _maybe_gc_and_empty_cuda()
            return loss

        # ----------------------------------------------------------
        # Memory cleanup + GPU stats after each epoch
        # ----------------------------------------------------------
        def on_epoch_end(self, args, state, control, **kwargs):
            _maybe_gc_and_empty_cuda()
            print(f"\n=== GPU memory after epoch {state.epoch} ===")
            print(f"  Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            print(f"  Reserved:  {torch.cuda.memory_reserved() / 1e9:.2f} GB")

        # ----------------------------------------------------------
        # Evaluation: log eval loss explicitly to TensorBoard
        # ----------------------------------------------------------
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            # Run the standard HF evaluation loop
            metrics = super().evaluate(
                eval_dataset=eval_dataset,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
            # super().evaluate already calls self.log(metrics), which routes to
            # TensorBoard via the report_to backend. We additionally print a
            # clean summary so eval loss is visible in stdout alongside train loss.
            eval_loss = metrics.get(f"{metric_key_prefix}_loss")
            if eval_loss is not None:
                # Log under "loss/eval" so TensorBoard groups it with "loss/train"
                # on the same plot (TensorBoard groups scalars sharing the same prefix)
                self.log({"loss/eval": eval_loss})
                print(f"\n{'='*80}")
                print(f"Eval @ step {self.state.global_step}  |  "
                      f"epoch {self.state.epoch:.1f}  |  "
                      f"eval_loss={eval_loss:.4f}")
                print("="*80)
            _maybe_gc_and_empty_cuda()
            return metrics

    # ==========================================
    # Training Configuration
    # ==========================================
    # output_dir is per-fold when fold_tag is set (e.g. "fold_1")
    base_output_dir = config.get("logs_save_dir").format(dataset_name=config.get("dataset_name"))
    output_dir = os.path.join(base_output_dir, fold_tag) if fold_tag else base_output_dir

    # eval_strategy: run evaluation every 50 steps when an eval dataset is provided
    has_eval = eval_dataset is not None
    eval_strategy = "steps" if has_eval else "no"

    ddp_find_unused = config.get("ddp_find_unused_parameters", True)
    args = TrainingArguments(
        # Save / log directories
        logging_steps=config.get("logging_steps"),
        report_to=config.get("log_save_platform"),
        label_names=["labels"],
        remove_unused_columns=False,
        save_steps=config.get("save_steps"),
        save_strategy=config.get("save_strategy"),
        save_only_model=config.get("save_only_model"),
        save_total_limit=config.get("save_total_limit"),
        output_dir=output_dir,
        # Train
        bf16=config.get("bf16"),
        fp16=config.get("fp16"),
        num_train_epochs=num_training_epoch,
        ddp_find_unused_parameters=ddp_find_unused,
        dataloader_num_workers=dataloader_num_workers,
        per_device_train_batch_size=config.get("train_batch_size"),
        # Grad
        optim=config.get("optim"),
        weight_decay=config.get("weight_decay"),
        warmup_ratio=config.get("warmup_ratio"),
        max_grad_norm=config.get("max_grad_norm"),
        learning_rate=config.get("learning_rate"),
        lr_scheduler_type=config.get("lr_scheduler_type"),
        gradient_checkpointing=config.get("gradient_checkpointing"),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps"),
        # Eval — active only when eval_dataset is provided; runs every 50 steps
        eval_strategy=eval_strategy,
        eval_steps=20 if has_eval else None,
        bf16_full_eval=True,
        per_device_eval_batch_size=1,
        # Keep best checkpoint by eval loss when doing eval
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss" if has_eval else None,
        greater_is_better=False if has_eval else None,
    )
    if config.get("use_lora", False):
        model.enable_input_require_grads()

    trainer = QATrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,       # None → no eval; Subset → fold val set
        data_collator=collate_fn,
        tokenizer=processor,
        pad_token_id=pad_token_id,
    )
    return trainer


# =============================================================================
# K-Fold cross validation entry point
# =============================================================================

def kfold_trainer_loader(
    config,
    processor,
    dataset,
    labels,
    task,
    num_training_epoch,
    n_splits: int = 5,
):
    """
    Run k-fold cross validation, training a fresh model per fold.

    Patient-level grouping prevents data leakage: all samples from the same
    patient always land in the same fold. Stratification on answer labels
    preserves the class distribution in each fold's val split.

    Each fold writes checkpoints and TensorBoard logs to a separate
    subdirectory: <logs_save_dir>/fold_<k>/

    Args:
        config: Training config dict (same as trainer_loader).
        processor: Tokenizer + image/video processor (shared across folds).
        dataset: MRIVideoDataset wrapping the full training set.
        labels: Per-sample answer labels aligned with dataset indices.
        task: Task name string.
        num_training_epoch: Epochs per fold.
        n_splits: Number of folds (default 5).

    Returns:
        fold_metrics (list[dict]): Per-fold {"fold", "eval_loss"} records.
    """
    # Stratified k-fold on answer labels to preserve class distribution per fold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    label_array = np.array(labels)
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), label_array)):
        fold_num = fold + 1
        print(f"\n{'#'*80}")
        print(f"  K-FOLD: fold {fold_num}/{n_splits}")
        print(f"  train={len(train_idx)} samples  val={len(val_idx)} samples")
        print(f"{'#'*80}\n")

        # ── Fresh model for every fold — never reuse weights across folds
        model, _ = load_model(config)

        train_subset = Subset(dataset, train_idx.tolist())
        val_subset   = Subset(dataset, val_idx.tolist())

        # Per-fold labels for the training subset (used by weighted sampler if re-enabled)
        fold_train_labels = label_array[train_idx].tolist()

        trainer = trainer_loader(
            config=config,
            model=model,
            processor=processor,
            dataset=train_subset,
            labels=fold_train_labels,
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

        # ── Release GPU memory before next fold
        del model, trainer
        _maybe_gc_and_empty_cuda()

    # ── Summary across all folds
    losses = [m["eval_loss"] for m in fold_metrics]
    print(f"\n{'='*80}")
    print(f"K-Fold complete ({n_splits} folds)")
    print(f"  Per-fold eval_loss: {[f'{l:.4f}' for l in losses]}")
    print(f"  Mean: {np.mean(losses):.4f}  Std: {np.std(losses):.4f}")
    print("="*80)

    return fold_metrics