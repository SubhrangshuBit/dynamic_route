# coding=utf-8

import os
import re
import io
import base64
from datetime import datetime
import yaml
import argparse

import numpy as np
from PIL import Image
import tempfile
import uuid
import imageio
import cv2
import random
import torch
from decord import VideoReader, cpu
from transformers.video_utils import VideoMetadata


import os
import uuid
import numpy as np
import cv2
import imageio
from PIL import Image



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


def pretty_print_qa(prompt_text, model_output, prediction=None, header=None):
    """
    Nicely print a single QA example: prompt + model output (+ optional prediction).
    """
    sep = "=" * 80
    if header:
        print(f"\n{sep}\n{header}\n{sep}")
    else:
        print(f"\n{sep}")
    print("Prompt:\n")
    print(prompt_text)
    print("\n" + "-" * 80)
    print("Model output:\n")
    print(model_output)
    if prediction is not None:
        print("\nPredicted answer:", prediction)
    print(sep + "\n")
