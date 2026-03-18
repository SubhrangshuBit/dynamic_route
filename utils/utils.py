# coding=utf-8

import uuid
import random
import os, re, io
from datetime import datetime
import json, yaml, base64, argparse

import cv2
import torch
import imageio
import numpy as np
from PIL import Image
from decord import VideoReader, cpu
from transformers.video_utils import VideoMetadata


def normalize_and_resize_frame(frame, target_size=(448, 448)):
    # Convert to RGB PIL first
    frame = normalize_frame(frame)

    # Resize to fixed resolution
    frame = frame.resize(target_size, resample=Image.BILINEAR)

    return frame


def normalize_frame(frame):
    """
    Convert any input frame to PIL RGB image
    """
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")

    if isinstance(frame, np.ndarray):
        if frame.ndim == 2:
            # (H, W) -> (H, W, 3)
            frame = np.stack([frame]*3, axis=-1)

        elif frame.ndim == 3:
            if frame.shape[0] == 1:
                # (1, H, W) -> (H, W, 3)
                frame = np.repeat(frame, 3, axis=0).transpose(1,2,0)
            elif frame.shape[0] == 3:
                # (3, H, W) -> (H, W, 3)
                frame = frame.transpose(1,2,0)
            elif frame.shape[2] == 1:
                # (H, W, 1) -> (H, W, 3)
                frame = np.repeat(frame, 3, axis=2)

        frame = frame.astype(np.uint8)
        return Image.fromarray(frame).convert("RGB")

    # Torch tensor
    try:
        import torch
        if torch.is_tensor(frame):
            frame = frame.detach().cpu().numpy()
            return normalize_frame(frame)
    except:
        pass

    raise ValueError(f"Unsupported frame type: {type(frame)}, shape: {getattr(frame, 'shape', None)}")


def generate_unique_video_path(video_folder, prefix="T1", ext=".mp4"):
    os.makedirs(video_folder, exist_ok=True)
    while True:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        rand = uuid.uuid4().hex  # 32 hex chars (~128 bits)
        filename = f"{prefix}_{timestamp}_{rand}{ext}"
        path = os.path.join(video_folder, filename)

        if not os.path.exists(path):
            return path


def ensure_temporal_multiple(frames, temporal_merge_size):
    """
    Ensure number of frames is divisible by temporal_merge_size.
    Repeats frames cyclically ONLY if needed.
    """
    n = len(frames)

    if n == 0:
        raise ValueError("No frames provided.")

    if n % temporal_merge_size == 0:
        return frames

    target = ((n // temporal_merge_size) + 1) * temporal_merge_size

    out = list(frames)
    idx = 0
    while len(out) < target:
        out.append(frames[idx % n].copy())
        idx += 1

    return out


def images_to_video(
    images,
    image_size=384,
    temporal_merge_size=2,
    modality_key="T1",
    video_folder="/scratch/1043864.1.h200",
    fps=1,
    overwrite=False,
):
    """
    Converts a list of PIL images (MRI slices) into a Qwen3-VL-safe video.
    Ensures:
      - RGB format
      - uniform spatial size
      - temporal dimension divisible by temporal_merge_size
    """

    if not images:
        raise ValueError("Empty image list provided.")

    os.makedirs(video_folder, exist_ok=True)

    # -----------------------------
    # Check if video already exists
    # -----------------------------
    if not overwrite:
        video_path = generate_unique_video_path(video_folder=video_folder, prefix=modality_key)
        if os.path.exists(video_path):
            return video_path

    # -----------------------------
    # Convert to RGB + resize
    # -----------------------------
    processed = []
    try:
        for img in images:
        
            if img.mode != "RGB":
                img = img.convert("RGB")

            if img.size != (image_size, image_size):
                img = img.resize((image_size, image_size), Image.BICUBIC)

            processed.append(img)
    
    except Exception as e:
        print(f"Images: {images} \n Image type: {type(images)}")
        raise RuntimeError(f"Error converting image to RGB: {e} in images_to_video function")

    # -----------------------------
    # Fix temporal dimension
    # -----------------------------
    processed = ensure_temporal_multiple(
        processed,
        temporal_merge_size=temporal_merge_size
    )

    # -----------------------------
    # Write video (OpenCV fast)
    # -----------------------------
    video_path = generate_unique_video_path(video_folder=video_folder, prefix=modality_key)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        video_path,
        fourcc,
        fps,
        (image_size, image_size)
    )

    for img in processed:
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        writer.write(frame)

    writer.release()

    # -----------------------------
    # Verify frame count
    # -----------------------------
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if frame_count != len(processed):
        # Fallback to imageio (more reliable in some envs)
        frames = [np.array(img) for img in processed]
        imageio.mimsave(video_path, frames, fps=fps)

    if frame_count < temporal_merge_size:
        raise RuntimeError(
            f"Video has {frame_count} frames, "
            f"less than temporal_merge_size={temporal_merge_size}"
        )

    return video_path


# def images_to_video(images, image_size=384, video_folder="/scratch/1043864.1.h200"):
#     """
#     Convert a list of PIL images to a video file using all images as frames.
#     Ensures Qwen3-VL minimum frame and size requirements.
#     Tries OpenCV first; if it produces only one frame, falls back to imageio.
#     """
#     if not images:
#         return None

#     os.makedirs(video_folder, exist_ok=True)

#     # --- Convert and ensure consistent RGB + minimum size ---
#     safe_images = []
#     for img in images:
#         if img.mode != "RGB":
#             img = img.convert("RGB")
#         w, h = img.size
#         if w < 32 or h < 32:
#             img = img.resize((max(32, w), max(32, h)), Image.BICUBIC)
#         safe_images.append(img)

#     # --- Determine target (uniform) size ---
#     # Use the largest width/height to avoid cropping or padding mismatches
#     # max_w = max(img.width for img in safe_images)
#     # max_h = max(img.height for img in safe_images)
#     max_w = image_size
#     max_h = image_size

#     # --- Resize all images to same size (if needed) ---
#     uniform_images = [img.resize((max_w, max_h), Image.BICUBIC) for img in safe_images]

#     # --- Ensure ≥ 2 frames ---
#     if len(uniform_images) == 1:
#         # print("⚠️ Only one image provided — duplicating it for video creation.")
#         uniform_images.append(uniform_images[0].copy())

#     # --- Unique video filename ---
#     video_path = generate_unique_video_path(video_folder)
#     # print(f"Saving video to: {video_path}")

#     # --- Try OpenCV first ---
#     fps = 1
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     out = cv2.VideoWriter(video_path, fourcc, fps, (max_w, max_h))
#     for img in uniform_images:
#         frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
#         out.write(frame)
#     out.release()

#     # --- Check frame count ---
#     cap = cv2.VideoCapture(video_path)
#     frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     cap.release()

#     # --- Fallback to imageio if OpenCV failed ---
#     if frame_count < 2:
#         print(f"⚠️ OpenCV video has only {frame_count} frame(s); falling back to imageio...")
#         frames = [np.array(img) for img in uniform_images]
#         imageio.mimsave(video_path, frames, format="FFMPEG", fps=2)

#         # Verify again
#         try:
#             reader = imageio.get_reader(video_path)
#             frame_count = reader.count_frames()
#             reader.close()
#         except Exception:
#             frame_count = len(uniform_images)

#     if frame_count < 2:
#         raise ValueError(f"❌ Video file only contains {frame_count} frame(s); at least 2 required by Qwen3-VL.")

#     # print(f"✅ Saved valid video ({frame_count} frames, {max_w}×{max_h}) to: {video_path}")
#     return video_path


def load_video_with_metadata(video_path):
    """Load video metadata using decord"""
    vr = VideoReader(video_path, ctx=cpu(0))

    total_frames = len(vr)
    fps = vr.get_avg_fps()

    # Decode one frame to get resolution
    first_frame = vr[0]  # shape: (H, W, C)
    height, width = first_frame.shape[:2]

    metadata = VideoMetadata(
        total_num_frames=total_frames,
        fps=fps,
        width=width,
        height=height,
        duration=total_frames / fps if fps > 0 else None,
        video_backend=type(vr).__name__,   # e.g., "VideoReader"
        frames_indices=list(range(total_frames))
    )

    return metadata


def pil_to_base64_url(pil_img):
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    base64_img = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{base64_img}"


def select_slices(sample, sample_key="full_modality_images", num_slice=256):
    """
    Select a fixed number of slices from each volume in each modality.

    Args:
        sample (dict): Sample containing modality images.
        sample_key (str): Key in sample where modality images are stored.
        num_slice (int): Number of slices to select per volume.

    Returns:
        modality_keys (list): List of modality names.
        volumes_per_modality (list): List of lists of sampled volumes per modality.
                                     Each volume is a list of slices.
    """
    modality_keys = list(sample[sample_key].keys())
    volumes_per_modality = []

    for modality in modality_keys:
        volumes = sample[sample_key][modality]
        sampled_volumes = []

        for vol in volumes:
            total_slices = len(vol)
            if total_slices == 0:
                sampled_volumes.append([])
            elif total_slices <= num_slice:
                sampled_volumes.append(list(vol))
            else:
                # Pick evenly spaced slices
                indices = np.linspace(0, total_slices - 1, num_slice, dtype=int)
                sampled_volumes.append([vol[i] for i in indices])

        volumes_per_modality.append(sampled_volumes)

    return modality_keys, volumes_per_modality


def load_config(file_name):
    """
    Load parameters and path from the YAML file
    :param file_name: the name of the YAML file
    :return config: The configuration info
    """
    from string import Template

    with open(file_name, "r") as fopen:
        config = yaml.load(fopen, Loader=yaml.FullLoader)

    def _resolve(obj, mapping):
        if isinstance(obj, dict):
            return {k: _resolve(v, mapping) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_resolve(v, mapping) for v in obj]
        if isinstance(obj, str):
            s = Template(obj).safe_substitute({**os.environ, **mapping})
            return os.path.expandvars(os.path.expanduser(s))
        return obj

    # Allow "${key}" references to other top-level config keys (e.g. dataset_name)
    mapping = dict(config) if isinstance(config, dict) else {}
    config = _resolve(config, mapping)
    return config


# ---------------------------------------------------------------------------
# Training / tokenization helpers
# ---------------------------------------------------------------------------


def get_assistant_marker_variants(tokenizer, markers=None):
    """
    Get token-id variants for assistant turn markers (e.g. chat templates).

    Used to mask prompt tokens in labels so only the assistant reply is trained.

    Args:
        tokenizer: HuggingFace tokenizer (or processor.tokenizer).
        markers: Optional list of marker strings. Defaults to common Qwen-style markers.

    Returns:
        List of (token_id_tuple, length) for each marker variant.
    """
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
    Set labels to -100 for all tokens before the assistant reply (and for padding).

    Modifies batch in place and sets batch["labels"]. Ensures at least some tokens
    remain unmasked (fallback for missing marker).

    Args:
        batch: Dict with "input_ids" (and optionally "labels"); will get "labels" set.
        texts: List of raw text strings (one per sequence) for fallback/warnings.
        pad_token_id: Token id to treat as padding (masked with -100).
        marker_variants: From get_assistant_marker_variants(tokenizer).

    Returns:
        The same batch dict with batch["labels"] set.
    """
    import warnings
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
            warnings.warn(
                f"Sample {i}: assistant marker not found; training on full sequence."
            )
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
    """
    Compute token counts for logging (total, answer, prompt, sequence shape).

    Args:
        input_ids: (batch, seq_len) token ids.
        labels: (batch, seq_len); -100 is masked.
        pad_token_id: Padding token id.

    Returns:
        Tuple (actual_tokens, answer_tokens, prompt_tokens, seq_len, batch_size).
    """
    pad_mask = input_ids != pad_token_id
    actual_tokens = pad_mask.sum().item()
    answer_tokens = (labels != -100).sum().item()
    prompt_tokens = actual_tokens - answer_tokens
    return (
        actual_tokens,
        answer_tokens,
        prompt_tokens,
        input_ids.shape[-1],
        input_ids.shape[0],
    )


class CustomStream:
    """
    Save all the running logs
    """

    def __init__(self, filename, console_stream):
        self.filename = filename
        self.console_stream = console_stream

    def write(self, text):
        with open(self.filename, 'a') as file:
            file.write(text)
        self.console_stream.write(text)

    def flush(self):
        pass


def str2bool(v):
    """
    Convert a string or boolean input into a boolean value.

    This function is useful when parsing command-line arguments where
    boolean flags might be passed as strings (e.g., "true", "false").

    :param v: The input value to be converted. Can be a string or boolean.
    :return: A boolean value corresponding to the input.
    :raises argparse.ArgumentTypeError: If the input string does not match any valid boolean representations.
    """
    # Check if the input is already a boolean, and return it as-is
    if isinstance(v, bool):
        return v

    # Convert string input to lowercase and check for "truthy" values
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    # Check for "falsy" values
    elif v.lower() in ("no", "false", "f", "0"):
        return False
    # Raise an error for invalid boolean representations
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def print_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    # Retrieve a list of all named parameters in the model
    model_parameters = list(model.named_parameters())

    # Calculate the total number of parameters using a generator expression
    all_param = sum(p.numel() for _, p in model_parameters)

    # Calculate the total number of trainable parameters using a generator expression
    # that filters parameters which require gradients
    trainable_params = sum(p.numel() for _, p in model_parameters if p.requires_grad)

    # Print out the number of trainable parameters, total parameters,
    # and the percentage of parameters that are trainable
    # The percentage is formatted to two decimal places
    print(
        f"Trainable params: {trainable_params:,} | "
        f"All params: {all_param:,} | "
        f"Trainable%: {100 * trainable_params / all_param:.2f}%"
    )

    print("Trainable modules:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print("  ", name)


# ── Question-type family lookup (kept here to avoid circular imports) ──────

_QTYPE_ID_TO_FAMILY = {
    0:  "letter_choice",    1:  "open_ended",      2:  "yes_no",
    3:  "letter_choice",    4:  "classification",   5:  "true_false",
    6:  "open_ended",       7:  "yes_no",           8:  "open_ended",
    9:  "open_ended",       10: "open_ended",       11: "letter_choice",
    12: "letter_choice",
}
_QTYPE_NAME_TO_FAMILY = {
    "Multiple Choice QA":               "letter_choice",
    "Minimal Pair Discrimination":      "letter_choice",
    "Choice Verification":              "letter_choice",
    "True/False":                       "true_false",
    "Opposite Statement (Contradiction)": "yes_no",
    "Yes/No QA":                        "yes_no",
    "Classification":                   "classification",
    "Factual QA":                       "open_ended",
    "Extraction":                       "open_ended",
    "Fill-in-the-Blank":                "open_ended",
    "Cloze (Masked Word)":              "open_ended",
    "Sentence Completion":              "open_ended",
}


def _answer_family(question_type_id=None, question_type=None):
    """Resolve the evaluation family for a question type ID or name."""
    if question_type_id is not None:
        return _QTYPE_ID_TO_FAMILY.get(int(question_type_id), "letter_choice")
    if question_type is not None:
        return _QTYPE_NAME_TO_FAMILY.get(str(question_type), "letter_choice")
    return "letter_choice"


# ── Type-specific answer extractors ───────────────────────────────────────────

def extract_true_false(completion):
    """Extract True / False from a free-form model response."""
    if not completion:
        return None
    low = completion.strip().lower()

    if re.match(r'^true\b', low):
        return "True"
    if re.match(r'^false\b', low):
        return "False"

    m = re.search(r'\b(?:answer|statement|finding)\s+is\s+(true|false)\b', low)
    if m:
        return "True" if m.group(1) == "true" else "False"

    has_true  = bool(re.search(r'\btrue\b', low))
    has_false = bool(re.search(r'\bfalse\b', low))
    if has_true and not has_false:
        return "True"
    if has_false and not has_true:
        return "False"
    return None


def extract_yes_no(completion):
    """Extract Yes / No from a free-form model response."""
    if not completion:
        return None
    low = completion.strip().lower()

    if re.match(r'^yes\b', low):
        return "Yes"
    if re.match(r'^no\b', low):
        return "No"

    m = re.search(r'\b(?:answer|response)\s+is\s+(yes|no)\b', low)
    if m:
        return "Yes" if m.group(1) == "yes" else "No"

    has_yes = bool(re.search(r'\byes\b', low))
    has_no  = bool(re.search(r'\bno\b', low))
    if has_yes and not has_no:
        return "Yes"
    if has_no and not has_yes:
        return "No"
    return None


def extract_classification(completion):
    """Extract classification label from a free-form model response."""
    if not completion:
        return None
    text = completion.strip()
    text = re.sub(
        r'^(the\s+)?(answer|classification|category|label)\s*(is|:)\s*',
        '', text, flags=re.IGNORECASE,
    )
    text = text.strip().rstrip(".")
    return text if text else None


def extract_answer_by_type(completion, question_type_id=None, question_type=None):
    """
    Dispatch answer extraction to the appropriate method based on question type.

    Falls back to the existing MCQ letter extractor when type info is absent.
    """
    family = _answer_family(question_type_id, question_type)

    if family == "letter_choice":
        if question_type_id == 3:
            option_range = "a-dA-D"
        elif question_type_id in (11, 12):
            option_range = "a-bA-B"
        else:
            option_range = "a-cA-C"
        return extract_answer(completion, option_range=option_range)

    if family == "true_false":
        return extract_true_false(completion)

    if family == "yes_no":
        return extract_yes_no(completion)

    if family == "classification":
        return extract_classification(completion)

    # open_ended — return cleaned text
    return completion.strip() if completion else None


def extract_answer(completion, option_range="a-eA-E"):
    """
    Extract answer ("A", "B", "C", "D", etc.) from the response.
    :param completion: model's response
    :param option_range: range of options to look for (default is 'a-eA-E')
    :return: the best option to the multi-option problem
    """
    # The range of letters to look for (default is '\u4e00-\u9fffa-zA-ZÀ-ÖØ-öø-ÿÁÉÍÓÚÜáéíóúüÑñ\u0900-\u097F')
    potential_letters = "\u4e00-\u9fffa-zA-ZÀ-ÖØ-öø-ÿÁÉÍÓÚÜáéíóúüÑñ\u0900-\u097F"

    # Replace asterisks with newlines for better processing
    completion = completion.replace("*", "\n")

    # Determine the last letter in the option range
    last_letter = option_range[-1]

    # Adjust the option range for patterns excluding 'A'
    if last_letter.lower() == 'b':
        opt_wo_a = "bA-B"
    else:
        opt_wo_a = "b-" + last_letter.lower() + "A-" + last_letter.upper()

    # Extend potential letters to include numbers
    letter_and_num = potential_letters + "0-9"

    # Define patterns to match the correct answer format
    patterns = [
        # Matches "A.", "B.", etc. at the beginning of a line
        re.compile(rf'^([{option_range}])\.'),

        # Matches "correct answer is (A)" and similar formats
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*([{option_range}])$'),

        # Matches "best answer is (A)" and similar formats
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*([{option_range}])$'),

        # Matches "correct option is (A)" and similar formats
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*([{option_range}])$'),

        # Matches "best option is (A)" and similar formats
        re.compile(rf'[bB]est option is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*([{option_range}])$'),

        # Matches "correct choice is (A)" and similar formats
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*([{option_range}])$'),

        # Matches "best choice is (A)" and similar formats
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*([{option_range}])$'),

        # Matches "answer is (A)" and similar formats
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*([{option_range}])$'),

        # Matches "option is (A)" and similar formats
        re.compile(rf'[oO]ption is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*([{option_range}])$'),

        # Matches "choice is (A)" and similar formats
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*([{option_range}])$'),

        # Matches "is: (A)" and similar formats
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'),
        # Matches "would be (A)" and similar formats
        re.compile(rf'would be[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'would be[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'would be[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'would be[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(
            rf'would be[^{letter_and_num}]*([{opt_wo_a}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'would be[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'would be[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'would be[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'would be[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'would be[^{potential_letters}]*([{option_range}])$'),

        # Matches "is (A)" and similar formats
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*\(([{option_range}])\)'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*\[([{option_range}])\]'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*\{{([{option_range}])\}}'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'),

        # Matches "be (A)" and similar formats
        re.compile(rf'is[^{letter_and_num}]+([{option_range}])\)'),
        re.compile(rf'be[^{letter_and_num}]+([{option_range}])\)'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*is'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*would'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*could'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*will'),

        # Matches "(A)" followed by any other characters
        re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)$'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]'),
    ]

    # Check for matches with defined patterns
    for pattern in patterns:
        match = pattern.search(completion)
        if match:
            return match.group(1).upper()

    # Count occurrences of left and right parentheses
    count_left_paren = completion.count('(')
    count_right_paren = completion.count(')')

    # Adjust patterns if right parentheses are more frequent
    if count_right_paren > count_left_paren:
        patterns = [
            # Matches "(A)" followed by any other characters, adjusted for more right parentheses
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*is'),
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*would'),
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*could'),
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*will'),
            re.compile(rf'^[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)'),
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)'),
            re.compile(rf':+[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*is'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*would'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*could'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*will'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)$'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)'),
            re.compile(rf'is[^{letter_and_num}]+([{option_range}])\)'),
            re.compile(rf'be[^{letter_and_num}]+([{option_range}])\)'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*is'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*would'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*could'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*will'),
            re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]'),
            re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)$'),
            re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)$'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]'),
        ]

        # Check for matches with the adjusted patterns
        for pattern in patterns:
            match = pattern.search(completion)
            if match:
                return match.group(1).upper()

    # Define additional patterns to match correct answers
    additional_patterns = [
        # Matches "A"
        re.compile(rf"^[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]*$"),

        # Matches "(A) is", "[A] is", "{A} is", and similar formats
        re.compile(rf'\(([{option_range}])\)[^{potential_letters}]*is'),
        re.compile(rf'\[([{option_range}])\][^{potential_letters}]*is'),
        re.compile(rf'\{{([{option_range}])\}}[^{potential_letters}]*is'),
        re.compile(rf'[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*is'),
        re.compile(
            rf'[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^'
            rf'{potential_letters}]*is'
        ),
        re.compile(rf'^([{option_range}])\)[^{potential_letters}]*is'),
        re.compile(rf'^([{option_range}])[^{letter_and_num}][^{potential_letters}]*is'),

        # Matches "(A) would", "[A] would", "{A} would", and similar formats
        re.compile(rf'\(([{option_range}])\)[^{potential_letters}]*would'),
        re.compile(rf'\[([{option_range}])\][^{potential_letters}]*would'),
        re.compile(rf'\{{([{option_range}])\}}[^{potential_letters}]*would'),
        re.compile(rf'[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*would'),
        re.compile(
            rf'[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^'
            rf'{potential_letters}]*would'
        ),
        re.compile(rf'^([{option_range}])\)[^{potential_letters}]*would'),
        re.compile(rf'^([{option_range}])[^{letter_and_num}][^{potential_letters}]*would'),

        # Matches "(A) could", "[A] could", "{A} could", and similar formats
        re.compile(rf'\(([{option_range}])\)[^{potential_letters}]*could'),
        re.compile(rf'\[([{option_range}])\][^{potential_letters}]*could'),
        re.compile(rf'\{{([{option_range}])\}}[^{potential_letters}]*could'),
        re.compile(rf'[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*could'),
        re.compile(
            rf'[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^'
            rf'{potential_letters}]*could'
        ),
        re.compile(rf'^([{option_range}])\)[^{potential_letters}]*could'),
        re.compile(rf'^([{option_range}])[^{letter_and_num}][^{potential_letters}]*could'),

        # Matches "(A) will", "[A] will", "{A} will", and similar formats
        re.compile(rf'\(([{option_range}])\)[^{potential_letters}]*will'),
        re.compile(rf'\[([{option_range}])\][^{potential_letters}]*will'),
        re.compile(rf'\{{([{option_range}])\}}[^{potential_letters}]*will'),
        re.compile(rf'[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*will'),
        re.compile(
            rf'[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^'
            rf'{potential_letters}]*will'
        ),
        re.compile(rf'^([{option_range}])\)[^{potential_letters}]*will'),
        re.compile(rf'^([{option_range}])[^{letter_and_num}][^{potential_letters}]*will'),

        # Matches "option: (A)" and similar formats
        re.compile(rf'[oO]ption:+[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[oO]ption:+[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[oO]ption:+[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[oO]ption:+[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[oO]ption:+[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[oO]ption:+[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'
        ),
        re.compile(rf'[oO]ption:+[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),

        # Matches "choice: (A)" and similar formats
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[cC]hoice:+[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice:+[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[cC]hoice:+[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice:+[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),

        # Matches "answer: (A)" and similar formats
        re.compile(rf' is[^{potential_letters}]+\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf' is[^{potential_letters}]+\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf' is[^{potential_letters}]+\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(
            rf' is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]'
        ),
        re.compile(rf' is[^{potential_letters}]+\(([{option_range}])\)$'),
        re.compile(rf' is[^{potential_letters}]+\[([{option_range}])\]$'),
        re.compile(rf' is[^{potential_letters}]+\{{([{option_range}])\}}$'),
        re.compile(rf' is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(rf' is([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf' is([{option_range}])\)$'),
        re.compile(
            rf' is[^{potential_letters}]*[^{letter_and_num}]([{opt_wo_a}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf' is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),
        re.compile(rf' is([{opt_wo_a}])[^{letter_and_num}]'),
        re.compile(rf' is([{option_range}])$'),
        re.compile(rf' is[^{potential_letters}]+\(([{option_range}])\)'),
        re.compile(rf' is[^{potential_letters}]+\[([{option_range}])\]'),
        re.compile(rf' is[^{potential_letters}]+\{{([{option_range}])\}}'),
        re.compile(rf' is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)'),
        re.compile(rf' is[^{letter_and_num}]*([{option_range}])\)'),

        # Matches "choice (A)" and similar formats
        re.compile(rf'[cC]hoice[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]hoice[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]hoice[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[cC]hoice[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[cC]hoice[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),

        # Matches "answer (A)" and similar formats
        re.compile(rf'[aA]nswer[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[aA]nswer[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[aA]nswer[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[aA]nswer[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[aA]nswer[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[aA]nswer[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[aA]nswer[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),

        # Matches "option (A)" and similar formats
        re.compile(rf'[Oo]ption[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[Oo]ption[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[Oo]ption[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[Oo]ption[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[Oo]ption[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[Oo]ption[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'
        ),
        re.compile(rf'[Oo]ption[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),
    ]

    # Check for matches with additional patterns
    for pattern in additional_patterns:
        match = pattern.search(completion)
        if match:
            return match.group(1).upper()

    # Define a pattern to identify multiple options in a sequence
    multi_pattern = re.compile(
        rf'[aA][^{potential_letters}]*[bB][^{potential_letters}]*[cC][^{potential_letters}]*[dD]')
    match_multi = multi_pattern.search(completion)
    if match_multi:
        return None

    # Define sliding window patterns to match correct answers within a short text window
    sliding_window_patterns = [
        re.compile(rf'\(([{option_range}])\)'),
        re.compile(rf'\[([{option_range}])\]'),
        re.compile(rf'\{{([{option_range}])\}}'),
        re.compile(
            rf'[^{letter_and_num}]([{opt_wo_a}])[^{letter_and_num}]'),
    ]

    # Use sliding window approach to find matches within the completion text
    for i in range(len(completion) - 2):
        window = completion[i:i + 3]
        for pattern in sliding_window_patterns:
            match = pattern.search(window)
            if match:
                return match.group(1).upper()

    # If no patterns match, return None
    return None


# =============================================================================
# LOGGING UTILS
# =============================================================================
def _probe_video(url: str):
    """
    Return (n_frames, duration_s) for a local video file URL.
    Falls back to (None, None) if cv2 is unavailable or file unreadable.
    """
    try:
        import cv2
        path = url.replace("file://", "")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None, None
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
        dur = n / fps
        cap.release()
        return n, dur
    except Exception:
        return None, None
        
def _render_conversation(conversation: list, max_chars: int) -> str:
    """
    Render a list of {role, content} chat messages into a human-readable block
    that mirrors what Qwen3-VL actually receives: system text, user text chunks,
    and video tokens shown as  T1: <video> x57 frames [57s].
    """
    lines = []
    current_modality = None

    for msg in conversation:
        role = msg.get("role", "?")
        content = msg.get("content", "")

        lines.append(f"\n  ╔══ [{role}]")

        # String content (system prompt is usually a plain string)
        if isinstance(content, str):
            for ln in content.strip().splitlines():
                lines.append(f"  ║  {ln}")
            continue

        # List content (user turn: text + video_url items)
        for item in content:
            if not isinstance(item, dict):
                continue

            itype = item.get("type")

            if itype == "text":
                text = item.get("text", "").rstrip()
                # Detect modality header lines like "\nSequence: T1\n"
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

        lines.append(f"  ╚{'═' * 48}")

    return "\n".join(lines)[:max_chars]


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
    """
    Pretty-print a single QA example in Qwen3-VL input format.

    When prompt_text is a JSON-serialised conversation list (as produced by
    build_prompts_for_batch), the output shows:

        ╔══ [system]
        ║  You are an expert neuroradiologist ...
        ╚════...
        ╔══ [user]
        ║  Clinical context: 81-year-old white female ...
        ║  Sequence: T1
        ║    T1: <video> ×57 frames [57s @ 1fps]
        ║    T1: <video> ×43 frames [43s @ 1fps]
        ║  Sequence: FLAIR
        ║    FLAIR: <video> ×57 frames [57s @ 1fps]
        ║  Question: Is there evidence of cystic infarction?
        ╚════...

    Falls back to raw text display if prompt_text is not valid JSON.
    """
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

    # ── INPUT ──────────────────────────────────────────────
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
        # Try to parse as a JSON conversation list first
        parsed = None
        try:
            parsed = json.loads(prompt_text)
        except (json.JSONDecodeError, TypeError):
            pass

        if isinstance(parsed, list):
            print(f"\n  INPUT [conversation]")
            print(_render_conversation(parsed, max_chars))
        else:
            # Raw text fallback (prompt_text is already a string)
            txt = str(prompt_text)
            print(f"\n  INPUT [text]")
            print(f"  {'─' * 48}")
            print(f"  ...{txt[-max_chars:]}")

    # ── OUTPUT ─────────────────────────────────────────────
    print(f"\n  OUTPUT")
    print(f"  {'─' * 48}")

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

    # ── LABELS ─────────────────────────────────────────────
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

    # ── PREDICTION ─────────────────────────────────────────
    if prediction is not None:
        print(f"\n  EXTRACTED ANSWER: {prediction}")

    print(f"{'═' * 102}\n")

# =============================================================================
# DATASET UTILS
# =============================================================================
# =============================================================================
# Per-variable slice window configuration for NACC neuroimaging tasks.
#
# slice_window : (lo, hi) fractional range along the slicing axis of the
#                PRIMARY sequence after any reformatting. 0.0 = first slice
#                (inferior for axial, posterior for coronal), 1.0 = last.
# max_frames   : hard cap after uniform downsampling within the window.
# plane        : acquisition plane assumed. "coronal_reformat" means reformat
#                an isotropic axial MPRAGE to coronal before windowing.
# sequences    : ordered by diagnostic priority. Only listed sequences should
#                be passed for this variable — others waste token budget.
# notes        : neuroradiology rationale for the window choice.
# =============================================================================

SLICE_CONFIG = {

    # -------------------------------------------------------------------------
    # HAEMORRHAGE
    # -------------------------------------------------------------------------

    "IMAGMICH": {
        # Microhaemorrhage — SWI blooming artefact
        # CAA pattern: lobar/cortical (superior brain)
        # Hypertensive pattern: deep nuclei + posterior fossa
        # → Full brain needed to capture both distributions
        "sequences":    ["SWI", "T2_STAR", "GRE", "SWAN"],
        "plane":        "axial",
        "slice_window": (0.08, 0.92),
        "max_frames":   48,
        "anatomical_target": "whole brain — cortical + deep nuclei",
        "notes": (
            "Lobar microbleeds (CAA) cluster in cortical/subcortical regions "
            "(superior window); hypertensive microbleeds cluster in basal "
            "ganglia, thalamus, pons, cerebellum (inferior window). "
            "Full brain coverage is mandatory. Exclude skull base artefact "
            "(<0.08) and vertex susceptibility artefact (>0.92)."
        ),
    },

    "IMAGMACH": {
        # Macrohemorrhage — parenchymal haematoma, visible on T2*/SWI and T1
        # Large lesion — visible on any sequence but SWI most sensitive
        # T1 shows subacute blood as T1-hyperintense (methaemoglobin)
        "sequences":    ["SWI", "T2_STAR", "T1", "T2"],
        "plane":        "axial",
        "slice_window": (0.08, 0.92),
        "max_frames":   48,
        "anatomical_target": "whole brain",
        "notes": (
            "Macrohemorrhage is large (>10mm) and can occupy any parenchymal "
            "compartment. Full brain required. T1 is valuable here (unlike "
            "microhemorrhage) because subacute haematoma shows T1 "
            "hyperintensity from methaemoglobin."
        ),
    },

    # -------------------------------------------------------------------------
    # ATROPHY
    # -------------------------------------------------------------------------

    "HIPPATR": {
        # Hippocampal / medial temporal atrophy — Scheltens MTA scale
        # Gold standard plane: coronal perpendicular to hippocampal long axis
        # Relevant anatomy: hippocampus, entorhinal cortex, parahippocampal
        # gyrus, choroid fissure, temporal horn width
        # In a 256-slice coronal T1: hippocampi sit at ~35–65% (posterior body
        # to head), entorhinal cortex slightly anterior
        "sequences":    ["T1", "MPRAGE", "SPGR", "IR-FSPGR", "T1W"],
        "plane":        "coronal_reformat",   # reformat isotropic axial MPRAGE
        "slice_window": (0.32, 0.62),
        "max_frames":   32,
        "anatomical_target": "medial temporal lobe — hippocampus, entorhinal cortex",
        "notes": (
            "MTA grading requires coronal plane. Reformat isotropic MPRAGE "
            "to coronal before windowing. Window captures hippocampal head "
            "(anterior, ~0.32) through body/tail (~0.62). Choroid fissure and "
            "temporal horn are the key landmarks — widen if not visible. "
            "32 focused coronal frames outperforms 176 axial frames."
        ),
    },

    "MRFTLD": {
        # Frontotemporal lobar degeneration — frontal + anterior temporal atrophy
        # Knife-blade gyri in frontal/temporal poles, asymmetric sulcal widening
        # Coronal: anterior slices capture frontal poles and anterior temporal
        # In 256-slice coronal: frontal poles at ~0.05–0.15,
        #   anterior temporal ~0.10–0.35, perisylvian ~0.25–0.50
        "sequences":    ["T1", "MPRAGE", "SPGR", "T1W"],
        "plane":        "coronal_reformat",
        "slice_window": (0.05, 0.48),
        "max_frames":   32,
        "anatomical_target": "frontal lobes, anterior temporal lobes, perisylvian",
        "notes": (
            "FTLD pattern: disproportionate anterior > posterior atrophy. "
            "Coronal plane shows frontal pole and anterior temporal volume "
            "loss most clearly. Sagittal T1 is a useful secondary plane to "
            "show knife-blade gyri in frontal cortex — add if available. "
            "Window deliberately cut at 0.48 to exclude posterior parietal "
            "regions where FTLD sparing is diagnostically informative."
        ),
    },

    # -------------------------------------------------------------------------
    # INFARCTS
    # -------------------------------------------------------------------------

    "CVDIMAG1": {
        # Cortical vascular disease / territorial infarct
        # Acute: DWI+ADC. Chronic: FLAIR + T1 (encephalomalacia)
        # Territorial infarcts follow vascular territories (MCA/ACA/PCA)
        # → full brain needed, no windowing possible without territory info
        "sequences":    ["DWI", "ADC", "FLAIR", "T2", "T1", "Diffusion"],
        "plane":        "axial",
        "slice_window": (0.08, 0.92),
        "max_frames":   48,
        "anatomical_target": "whole brain — cortical and subcortical territories",
        "notes": (
            "Territorial cortical infarcts can occupy MCA (sylvian territory, "
            "~0.35–0.80), ACA (parasagittal, ~0.55–0.90), or PCA (occipital/"
            "thalamic, ~0.20–0.55) distributions. Full brain window is "
            "required. DWI+ADC together are mandatory for acute cases — "
            "never pass DWI without ADC."
        ),
    },

    "CVDIMAG2": {
        # Subcortical vascular disease (deep white matter / lacunar)
        # Often co-annotated with CVDIMAG1 — include both sequences
        # Subcortical = basal ganglia, thalamus, internal capsule, WM
        "sequences":    ["FLAIR", "DWI", "ADC", "T2", "T1", "Diffusion"],
        "plane":        "axial",
        "slice_window": (0.20, 0.80),
        "max_frames":   40,
        "anatomical_target": "basal ganglia, thalamus, internal capsule, periventricular WM",
        "notes": (
            "Subcortical vascular disease concentrates in the basal ganglia / "
            "thalamic band (axial ~0.30–0.58) and periventricular WM "
            "(~0.35–0.68). Extending window to 0.20–0.80 also captures "
            "posterior fossa small vessel disease in pons/cerebellum. "
            "Exclude vertex (>0.80) and skull base (<0.20)."
        ),
    },

    "IMAGLAC": {
        # Lacunar infarcts — small (<15mm) perforating artery territory infarcts
        # Sites: putamen, caudate, thalamus, internal capsule, pons, deep WM
        # FLAIR is primary — suppresses CSF making small periventricular
        # lacunes visible that T2 misses due to adjacent ventricular signal
        "sequences":    ["FLAIR", "T2", "T1", "DWI", "Diffusion"],
        "plane":        "axial",
        "slice_window": (0.18, 0.72),
        "max_frames":   36,
        "anatomical_target": "basal ganglia, thalamus, internal capsule, pons, periventricular WM",
        "notes": (
            "Window lower bound at 0.18 captures pontine lacunes (common in "
            "hypertension). Upper bound 0.72 reaches periventricular WM and "
            "corona radiata. Centrum semiovale lacunes sit at ~0.60–0.72. "
            "No need to include cortex (>0.72) — true lacunes are by "
            "definition subcortical (<15mm in perforator territory)."
        ),
    },

    "INFNETW": {
        # Cystic infarction in cognitive networks (chronic)
        # Network-specific: default mode, salience, executive control networks
        # Anatomically maps to: thalamus, hippocampus, cingulate, prefrontal,
        # angular gyrus, posterior parietal — broad distribution
        # Chronic: FLAIR gliotic rim + T1 cavitation
        "sequences":    ["FLAIR", "T1", "T2"],
        "plane":        "axial",
        "slice_window": (0.25, 0.88),
        "max_frames":   44,
        "anatomical_target": "thalamus, hippocampus, cingulate, prefrontal, posterior parietal",
        "notes": (
            "Cognitive network hubs span a large axial range: thalamus at "
            "~0.35–0.50, hippocampus at ~0.38–0.52, cingulate at ~0.55–0.80, "
            "posterior parietal / angular gyrus at ~0.65–0.82, prefrontal at "
            "~0.65–0.88. Wide window required. FLAIR primary — cavitated "
            "chronic infarcts show as FLAIR-hyperintense rim with dark centre."
        ),
    },

    # -------------------------------------------------------------------------
    # STROKE
    # -------------------------------------------------------------------------

    "STKIMAG": {
        # Stroke imaging — NACC cohort is predominantly chronic
        # Chronic: encephalomalacia (T1 dark / FLAIR rim), wallerian degeneration
        # Acute (if captured): DWI restriction
        # Haemorrhagic transformation: SWI blooming
        # → full brain required, territorial distribution unknown a priori
        "sequences":    ["FLAIR", "DWI", "ADC", "T1", "SWI", "T2", "Diffusion"],
        "plane":        "axial",
        "slice_window": (0.08, 0.92),
        "max_frames":   48,
        "anatomical_target": "whole brain — any vascular territory",
        "notes": (
            "Stroke can affect any vascular territory. Full brain window "
            "mandatory. For NACC (chronic cohort), FLAIR + T1 are highest "
            "yield. DWI should be included if available to catch incidental "
            "acute infarcts. SWI for haemorrhagic transformation. "
            "Sequence priority order: FLAIR > DWI+ADC > T1 > SWI > T2."
        ),
    },

    # -------------------------------------------------------------------------
    # WHITE MATTER HYPERINTENSITIES
    # -------------------------------------------------------------------------

    "INFWMH": {
        # Infratentorial WMH — brainstem and cerebellar white matter
        # Fazekas infratentorial scale: pons, middle cerebellar peduncles,
        # cerebellum
        # FLAIR is primary; note FLAIR has known artefact in posterior fossa
        # due to pulsation — T2 is sometimes cleaner in this region
        "sequences":    ["FLAIR", "T2", "T1"],
        "plane":        "axial",
        "slice_window": (0.05, 0.32),
        "max_frames":   24,
        "anatomical_target": "brainstem, middle cerebellar peduncles, cerebellum",
        "notes": (
            "Infratentorial WMH occupy the posterior fossa: pons (~0.08–0.22), "
            "middle cerebellar peduncles (~0.10–0.25), cerebellar WM "
            "(~0.05–0.28). Upper bound 0.32 captures midbrain and inferior "
            "thalamic radiation. FLAIR artefact in posterior fossa is "
            "common — include T2 as backup. 24 frames sufficient."
        ),
    },

    "IMAGEWMH": {
        # Supratentorial WMH — periventricular and deep white matter
        # Fazekas supratentorial scale: periventricular caps/bands + deep WMH
        # This is the standard WMH variable in NACC
        # FLAIR is definitive — suppresses CSF so periventricular caps are
        # unambiguously separated from ventricular signal
        "sequences":    ["FLAIR", "T2", "T1"],
        "plane":        "axial",
        "slice_window": (0.30, 0.82),
        "max_frames":   40,
        "anatomical_target": "periventricular WM, deep WM, corona radiata, centrum semiovale",
        "notes": (
            "Periventricular WMH sit immediately adjacent to lateral "
            "ventricles (~0.38–0.62 axially). Deep/subcortical WMH extend "
            "into corona radiata and centrum semiovale (~0.55–0.78). "
            "Lower bound 0.30 captures temporal/occipital periventricular "
            "caps. Upper bound 0.82 captures high convexity subcortical WMH. "
            "Fazekas grading requires both periventricular and deep scores — "
            "do not crop too tightly."
        ),
    },
}


# =============================================================================
# Utility: retrieve config for a variable, with sequence filtering
# =============================================================================

def get_slice_config(source_variable: str, available_sequences: list[str]) -> dict:
    """
    Return the slice config for source_variable, filtering sequences to those
    actually present in the sample.

    Args:
        source_variable  : NACC variable name (e.g. "HIPPATR")
        available_sequences: sequence keys present in sample["full_modality_images"]

    Returns dict with:
        sequences_to_use  : ordered list of available sequences matching config
        slice_window      : (lo, hi)
        max_frames        : int
        plane             : str
        has_primary       : bool — True if at least one primary sequence present
    """
    cfg = SLICE_CONFIG.get(source_variable)
    if cfg is None:
        return {
            "sequences_to_use": available_sequences,
            "slice_window":     (0.0, 1.0),
            "max_frames":       48,
            "plane":            "axial",
            "has_primary":      True,
        }

    avail_upper = {s.upper(): s for s in available_sequences}
    sequences_to_use = []
    for preferred in cfg["sequences"]:
        match = avail_upper.get(preferred.upper())
        if match:
            sequences_to_use.append(match)

    # Primary sequence = first entry in config list
    primary_upper = cfg["sequences"][0].upper()
    has_primary = any(
        s.upper() == primary_upper or primary_upper in s.upper()
        for s in available_sequences
    )

    return {
        "sequences_to_use": sequences_to_use,
        "slice_window":     cfg["slice_window"],
        "max_frames":       cfg["max_frames"],
        "plane":            cfg["plane"],
        "has_primary":      has_primary,
        "anatomical_target": cfg["anatomical_target"],
    }


# =============================================================================
# Utility: apply window + downsample to a volume array
# =============================================================================

def apply_slice_window(
    volume: "np.ndarray",
    source_variable: str,
    available_sequences: list[str],
) -> "np.ndarray":
    """
    Crop and uniformly downsample a volume to the configured slice window.

    Args:
        volume           : np.ndarray of shape (H, W, N_slices)
        source_variable  : NACC variable name
        available_sequences: sequences present in this sample

    Returns:
        np.ndarray of shape (H, W, max_frames)
    """
    import numpy as np

    cfg_out = get_slice_config(source_variable, available_sequences)
    lo, hi  = cfg_out["slice_window"]
    n       = volume.shape[-1]
    start   = int(n * lo)
    end     = max(int(n * hi), start + 1)

    cropped = volume[..., start:end]
    n_crop  = cropped.shape[-1]
    k       = min(cfg_out["max_frames"], n_crop)
    indices = np.linspace(0, n_crop - 1, k, dtype=int)
    return cropped[..., indices]