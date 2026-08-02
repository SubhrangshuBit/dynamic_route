# coding=utf-8
"""Video creation, frame handling, and MRI slice selection utilities."""

import os
import uuid
from datetime import datetime

import cv2
import imageio
import numpy as np
from PIL import Image
from decord import VideoReader, cpu
from transformers.video_utils import VideoMetadata

# =============================================================================
# Frame normalization
# =============================================================================


def normalize_frame(frame):
    """Convert any input frame (PIL, numpy, torch) to PIL RGB image."""
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, np.ndarray):
        if frame.ndim == 2:
            frame = np.stack([frame] * 3, axis=-1)
        elif frame.ndim == 3:
            if frame.shape[0] == 1:
                frame = np.repeat(frame, 3, axis=0).transpose(1, 2, 0)
            elif frame.shape[0] == 3:
                frame = frame.transpose(1, 2, 0)
            elif frame.shape[2] == 1:
                frame = np.repeat(frame, 3, axis=2)
        frame = frame.astype(np.uint8)
        return Image.fromarray(frame).convert("RGB")
    try:
        import torch

        if torch.is_tensor(frame):
            return normalize_frame(frame.detach().cpu().numpy())
    except Exception:
        pass
    raise ValueError(f"Unsupported frame type: {type(frame)}, shape: {getattr(frame, 'shape', None)}")


# =============================================================================
# Video writing
# =============================================================================


def generate_unique_video_path(video_folder, prefix="T1", ext=".mp4"):
    """Return a unique video path under video_folder (creates dir if needed)."""
    os.makedirs(video_folder, exist_ok=True)
    while True:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        rand = uuid.uuid4().hex
        path = os.path.join(video_folder, f"{prefix}_{timestamp}_{rand}{ext}")
        if not os.path.exists(path):
            return path


def ensure_temporal_multiple(frames, temporal_merge_size):
    """Pad frames cyclically so count is divisible by temporal_merge_size."""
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
    video_folder="/tmp",
    fps=1,
    overwrite=False,
):
    """
    Convert a list of PIL images (MRI slices) into a Qwen3-VL-safe .mp4 video.

    Ensures RGB format, uniform spatial size, and frame count divisible by
    temporal_merge_size. Writes via OpenCV with imageio fallback.
    """
    if not images:
        raise ValueError("Empty image list provided.")
    os.makedirs(video_folder, exist_ok=True)

    video_path = generate_unique_video_path(video_folder=video_folder, prefix=modality_key)
    if not overwrite and os.path.exists(video_path):
        return video_path

    processed = []
    for img in images:
        if img.mode != "RGB":
            img = img.convert("RGB")
        if img.size != (image_size, image_size):
            img = img.resize((image_size, image_size), Image.BICUBIC)
        processed.append(img)

    processed = ensure_temporal_multiple(processed, temporal_merge_size=temporal_merge_size)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, fps, (image_size, image_size))
    for img in processed:
        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    writer.release()

    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if frame_count != len(processed):
        imageio.mimsave(video_path, [np.array(img) for img in processed], fps=fps)

    if frame_count < temporal_merge_size:
        raise RuntimeError(f"Video has {frame_count} frames, less than temporal_merge_size={temporal_merge_size}")
    return video_path


def load_video_with_metadata(video_path):
    """Load video and return a VideoMetadata object (using decord)."""
    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    fps = vr.get_avg_fps()
    first_frame = vr[0]
    height, width = first_frame.shape[:2]
    return VideoMetadata(
        total_num_frames=total_frames,
        fps=fps,
        width=width,
        height=height,
        duration=total_frames / fps if fps > 0 else None,
        video_backend=type(vr).__name__,
        frames_indices=list(range(total_frames)),
    )


# =============================================================================
# Slice selection
# =============================================================================


def select_slices(sample, sample_key="full_modality_images", num_slice=256):
    """
    Select evenly spaced slices from each volume in each modality.

    Args:
        sample: Dict with sample_key mapping modality -> list of volumes (PIL lists).
        sample_key: Key in sample for modality images.
        num_slice: Max slices to keep per volume.

    Returns:
        (modality_keys, volumes_per_modality): Lists of modality names and sampled volumes.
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
                indices = np.linspace(0, total_slices - 1, num_slice, dtype=int)
                sampled_volumes.append([vol[i] for i in indices])
        volumes_per_modality.append(sampled_volumes)
    return modality_keys, volumes_per_modality
