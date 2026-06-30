# coding=utf-8
"""Config loading, logging, and training token helpers."""

import os
import json
import random
import warnings
import argparse
import yaml

import torch

# =============================================================================
# LoRA config printer
# =============================================================================


def print_lora_eval_config(config: dict, target_modules: list) -> None:
    """
    Print the resolved LoRA configuration as a YAML block that can be
    copy-pasted directly into eval_config.yml → lora_target_modules.
    """
    bar = "=" * 70
    lines = [
        f"\n{bar}",
        "  LORA CONFIG — copy-paste into eval_config.yml",
        bar,
        f"lora_r: {config.get('lora_r', 8)}",
        f"lora_alpha: {config.get('lora_alpha', 16)}",
        f"lora_dropout: {config.get('lora_dropout', 0.05)}",
    ]

    rank_pattern = config.get("lora_rank_pattern")
    if rank_pattern:
        lines.append("lora_rank_pattern:")
        for k, v in rank_pattern.items():
            lines.append(f"  '{k}': {v}")

    alpha_pattern = config.get("lora_alpha_pattern")
    if alpha_pattern:
        lines.append("lora_alpha_pattern:")
        for k, v in alpha_pattern.items():
            lines.append(f"  '{k}': {v}")

    lines.append(f"lora_target_modules:  # {len(target_modules)} resolved modules")
    for m in target_modules:
        lines.append(f'  - "{m}"')

    lines.append(bar + "\n")
    print("\n".join(lines))


# =============================================================================
# Reproducibility
# =============================================================================


def seed_everything(seed: int = 42) -> None:
    """Seed all relevant RNGs for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Required for deterministic cuBLAS matmuls on CUDA >= 10.2
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only=True: log non-deterministic ops instead of crashing
    # (flash_attention_2 is inherently non-deterministic; swap to
    #  attn_implementation="sdpa" if bit-exact reproducibility is required)
    torch.use_deterministic_algorithms(True, warn_only=True)
    print(f"Seed set to {seed}")


# =============================================================================
# Config
# =============================================================================


def load_dataset(path: str, config, processor, augment: bool = False):
    """Load a RadiologyDataset from a JSON file or directory of JSONs, wrapped in MRIVideoDataset.

    augment enables train-time volume augmentation (keep False for val/test).
    """
    from lib.dataset import RadiologyDataset
    from lib.trainer import MRIVideoDataset

    aug_params = config.get("augment_params")
    if os.path.isdir(path):
        import glob

        json_paths = sorted(glob.glob(os.path.join(path, "*.json")))
        if not json_paths:
            raise FileNotFoundError(f"No JSON files found under {path}")
        raw = RadiologyDataset(file_path=json_paths, augment=augment, aug_params=aug_params)
    else:
        raw = RadiologyDataset(file_path=path, augment=augment, aug_params=aug_params)
    print(f"Loaded {len(raw)} samples from {path}" + ("  [augmented]" if augment else ""))
    return MRIVideoDataset(raw, config, processor)


def load_config(file_name, overrides=None):
    """Load and resolve variable substitutions in a YAML config file.

    overrides: optional dict of key/value pairs applied to the raw config
    *before* ``${...}`` template substitution, so path templates like
    ``save_dir: "save_folder/checkpoints/${experiment_name}/..."`` pick up the
    overridden values.
    """
    from string import Template

    with open(file_name, "r") as fopen:
        config = yaml.load(fopen, Loader=yaml.FullLoader)

    if overrides:
        config.update(overrides)

    def _resolve(obj, mapping):
        if isinstance(obj, dict):
            return {k: _resolve(v, mapping) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_resolve(v, mapping) for v in obj]
        if isinstance(obj, str):
            s = Template(obj).safe_substitute({**os.environ, **mapping})
            return os.path.expandvars(os.path.expanduser(s))
        return obj

    mapping = dict(config) if isinstance(config, dict) else {}
    return _resolve(config, mapping)


# =============================================================================
# Logging
# =============================================================================


class CustomStream:
    """Dual output stream: writes to both a log file and the console."""

    def __init__(self, filename, console_stream):
        self.filename = filename
        self.console_stream = console_stream

    def write(self, text):
        with open(self.filename, "a") as f:
            f.write(text)
        self.console_stream.write(text)

    def flush(self):
        pass


def pretty_print_qa(
    prompt_text=None,
    model_output=None,
    prediction=None,
    header=None,
    *,
    tokenizer=None,
    input_ids=None,
    output_ids=None,
    labels=None,
    tag="MODEL I/O",
    max_chars=10000,
):
    """Pretty-print a QA example showing input conversation, output, and prediction."""
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return
    except Exception:
        pass

    bar = "═" * 50
    banner = f"  {header if header else tag}  "
    print(f"\n╔{bar}╗")
    print(f"║{banner:^50}║")
    print(f"╚{bar}╝")

    if tokenizer is not None and input_ids is not None:
        try:
            if input_ids.numel():
                txt = tokenizer.decode(input_ids[0], skip_special_tokens=False)
                n_tok = int(input_ids[0].shape[0])
                print(f"\n  INPUT [{n_tok} tokens]")
                print(f"  {'─' * 48}")
                print(f"  ...{txt[-max_chars:]}")
        except Exception:
            pass
    elif prompt_text is not None:
        parsed = None
        try:
            parsed = json.loads(prompt_text)
        except (json.JSONDecodeError, TypeError):
            pass
        if isinstance(parsed, list):
            print(f"\n  INPUT [conversation]")
            print(_render_conversation(parsed, max_chars))
        else:
            txt = str(prompt_text)
            print(f"\n  INPUT [text]")
            print(f"  {'─' * 48}")
            print(f"  ...{txt[-max_chars:]}")

    print(f"\n  OUTPUT")
    print(f"  {'─' * 50}")

    if tokenizer is not None and output_ids is not None:
        try:
            if output_ids.numel():
                txt = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
                n_tok = int(output_ids[0].shape[0])
                print(f"  [{n_tok} tokens]: {txt[:max_chars]}")
        except Exception:
            pass
    elif model_output is not None:
        print(f"  {str(model_output).strip()[:max_chars]}")

    if labels is not None and tokenizer is not None:
        try:
            m = labels[0] != -100
            txt = tokenizer.decode(labels[0][m][:200].tolist(), skip_special_tokens=False)
            n_sup = int(m.sum())
            n_tot = labels[0].numel()
            print(f"\n  LABELS [{n_sup}/{n_tot} supervised]")
            print(f"  {'─' * 48}")
            print(f"  {txt[:max_chars]}")
        except Exception:
            pass

    if prediction is not None:
        print(f"\n  EXTRACTED ANSWER: {prediction}")

    print(f"{'═' * 102}\n")


def _probe_video(url: str):
    """Return (n_frames, duration_s) for a local video file path or file:// URL, or (None, None) on failure."""
    try:
        import cv2

        path = url.replace("file://", "")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None, None
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
        cap.release()
        return n, n / fps
    except Exception:
        return None, None


def _render_conversation(conversation: list, max_chars: int) -> str:
    """Render chat messages into a human-readable display block."""
    lines = []
    current_modality = None
    for msg in conversation:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        lines.append(f"\n  ╔══ [{role}]")
        if isinstance(content, str):
            for ln in content.strip().splitlines():
                lines.append(f"  ║  {ln}")
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "text":
                text = item.get("text", "").rstrip()
                for ln in text.splitlines():
                    stripped = ln.strip()
                    if stripped.lower().startswith("sequence:"):
                        current_modality = stripped.split(":", 1)[-1].strip()
                        lines.append(f"  ║")
                        lines.append(f"  ║  {stripped}")
                    elif stripped:
                        lines.append(f"  ║  {stripped}")
            elif itype == "video_url":
                url = (item.get("video_url") or {}).get("url", "")
                n_frames, dur_s = _probe_video(url)
                mod = current_modality or "video"
                if n_frames is not None:
                    tag = f"<video> ×{n_frames} frames [{dur_s:.0f}s @ 1fps]"
                else:
                    fname = os.path.basename(url.replace("file://", ""))
                    tag = f"<video> [{fname}]"
                lines.append(f"  ║    {mod}: {tag}")
            elif itype == "video":
                path = item.get("_path", "")
                n_frames, dur_s = _probe_video(path) if path else (None, None)
                mod = current_modality or "video"
                if n_frames is not None:
                    tag = f"<video> ×{n_frames} frames [{dur_s:.0f}s @ 1fps]"
                else:
                    fname = os.path.basename(path) if path else ""
                    tag = f"<video> [{fname}]" if fname else "<video>"
                lines.append(f"  ║    {mod}: {tag}")
        lines.append(f"  ╚{'═' * 48}")
    return "\n".join(lines)[:max_chars]


# =============================================================================
# Training helpers
# =============================================================================


def get_assistant_marker_variants(tokenizer, markers=None):
    """Get token-id variants for assistant turn markers (for label masking)."""
    if markers is None:
        markers = ("<|im_start|>assistant\n", "<|im_start|>assistant")
    variants = []
    for s in markers:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if ids:
            variants.append((tuple(ids), len(ids)))
    return variants


def mask_labels_for_assistant(batch, texts, pad_token_id, marker_variants):
    """
    Mask prompt tokens in labels so only the assistant reply is supervised.

    Sets labels to -100 for all tokens before the assistant marker and for padding.
    Modifies batch in place, setting batch["labels"].
    """
    labels = batch["input_ids"].clone()
    for i in range(len(texts)):
        ids_list = batch["input_ids"][i].tolist()
        found = False
        for token_tuple, marker_len in marker_variants:
            for j in range(len(ids_list) - marker_len + 1):
                if tuple(ids_list[j : j + marker_len]) == token_tuple:
                    labels[i, : j + marker_len] = -100
                    found = True
                    break
            if found:
                break
        if not found:
            warnings.warn(f"Sample {i}: assistant marker not found; training on full sequence.")
        labels[i][batch["input_ids"][i] == pad_token_id] = -100
        valid = (labels[i] != -100).sum().item()
        if valid == 0:
            for k in range(len(labels[i]) - 1, max(len(labels[i]) - 11, -1), -1):
                if batch["input_ids"][i][k] != pad_token_id:
                    labels[i][k] = batch["input_ids"][i][k]
                    if (labels[i] != -100).sum() >= 5:
                        break
    batch["labels"] = labels
    return batch


def compute_token_stats(input_ids, labels, pad_token_id):
    """Compute (actual, answer, prompt, seq_len, batch_size) token counts for logging."""
    pad_mask = input_ids != pad_token_id
    actual_tokens = pad_mask.sum().item()
    answer_tokens = (labels != -100).sum().item()
    prompt_tokens = actual_tokens - answer_tokens
    return actual_tokens, answer_tokens, prompt_tokens, input_ids.shape[-1], input_ids.shape[0]


def print_parameters(model):
    """Print trainable vs. total parameter counts."""
    params = list(model.named_parameters())
    all_param = sum(p.numel() for _, p in params)
    trainable = sum(p.numel() for _, p in params if p.requires_grad)
    print(
        f"Trainable params: {trainable:,} | "
        f"All params: {all_param:,} | "
        f"Trainable%: {100 * trainable / all_param:.2f}%"
    )
    print("Trainable modules:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print("  ", name)


def str2bool(v):
    """Convert string or bool to bool (for argparse)."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")
