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
        raise RuntimeError(
            f"Video has {frame_count} frames, less than temporal_merge_size={temporal_merge_size}"
        )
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


# =============================================================================
# Per-variable slice window configuration
# =============================================================================

SLICE_CONFIG = {
    "IMAGMICH": {
        "sequences":    ["SWI", "T2_STAR", "GRE", "SWAN"],
        "plane":        "axial",
        "slice_window": (0.08, 0.92),
        "max_frames":   48,
        "anatomical_target": "whole brain — cortical + deep nuclei",
    },
    "IMAGMACH": {
        "sequences":    ["SWI", "T2_STAR", "T1", "T2"],
        "plane":        "axial",
        "slice_window": (0.08, 0.92),
        "max_frames":   48,
        "anatomical_target": "whole brain",
    },
    "HIPPATR": {
        "sequences":    ["T1", "MPRAGE", "SPGR", "IR-FSPGR", "T1W"],
        "plane":        "coronal_reformat",
        "slice_window": (0.32, 0.62),
        "max_frames":   32,
        "anatomical_target": "medial temporal lobe — hippocampus, entorhinal cortex",
    },
    "MRFTLD": {
        "sequences":    ["T1", "MPRAGE", "SPGR", "T1W"],
        "plane":        "coronal_reformat",
        "slice_window": (0.05, 0.48),
        "max_frames":   32,
        "anatomical_target": "frontal lobes, anterior temporal lobes, perisylvian",
    },
    "CVDIMAG1": {
        "sequences":    ["DWI", "ADC", "FLAIR", "T2", "T1", "Diffusion"],
        "plane":        "axial",
        "slice_window": (0.08, 0.92),
        "max_frames":   48,
        "anatomical_target": "whole brain — cortical and subcortical territories",
    },
    "CVDIMAG2": {
        "sequences":    ["FLAIR", "DWI", "ADC", "T2", "T1", "Diffusion"],
        "plane":        "axial",
        "slice_window": (0.20, 0.80),
        "max_frames":   40,
        "anatomical_target": "basal ganglia, thalamus, internal capsule, periventricular WM",
    },
    "IMAGLAC": {
        "sequences":    ["FLAIR", "T2", "T1", "DWI", "Diffusion"],
        "plane":        "axial",
        "slice_window": (0.18, 0.72),
        "max_frames":   36,
        "anatomical_target": "basal ganglia, thalamus, internal capsule, pons, periventricular WM",
    },
    "INFNETW": {
        "sequences":    ["FLAIR", "T1", "T2"],
        "plane":        "axial",
        "slice_window": (0.25, 0.88),
        "max_frames":   44,
        "anatomical_target": "thalamus, hippocampus, cingulate, prefrontal, posterior parietal",
    },
    "STKIMAG": {
        "sequences":    ["FLAIR", "DWI", "ADC", "T1", "SWI", "T2", "Diffusion"],
        "plane":        "axial",
        "slice_window": (0.08, 0.92),
        "max_frames":   48,
        "anatomical_target": "whole brain — any vascular territory",
    },
    "INFWMH": {
        "sequences":    ["FLAIR", "T2", "T1"],
        "plane":        "axial",
        "slice_window": (0.05, 0.32),
        "max_frames":   24,
        "anatomical_target": "brainstem, middle cerebellar peduncles, cerebellum",
    },
    "IMAGEWMH": {
        "sequences":    ["FLAIR", "T2", "T1"],
        "plane":        "axial",
        "slice_window": (0.30, 0.82),
        "max_frames":   40,
        "anatomical_target": "periventricular WM, deep WM, corona radiata, centrum semiovale",
    },
}


def get_slice_config(source_variable: str, available_sequences: list) -> dict:
    """
    Return slice config for a NACC variable, filtering to available sequences.

    Returns a dict with: sequences_to_use, slice_window, max_frames, plane, has_primary.
    Falls back to full-brain defaults for unknown variables.
    """
    cfg = SLICE_CONFIG.get(source_variable)
    if cfg is None:
        return {
            "sequences_to_use": available_sequences,
            "slice_window": (0.0, 1.0),
            "max_frames": 48,
            "plane": "axial",
            "has_primary": True,
        }
    avail_upper = {s.upper(): s for s in available_sequences}
    sequences_to_use = [
        avail_upper[p.upper()] for p in cfg["sequences"] if p.upper() in avail_upper
    ]
    primary_upper = cfg["sequences"][0].upper()
    has_primary = any(
        s.upper() == primary_upper or primary_upper in s.upper()
        for s in available_sequences
    )
    return {
        "sequences_to_use": sequences_to_use,
        "slice_window": cfg["slice_window"],
        "max_frames": cfg["max_frames"],
        "plane": cfg["plane"],
        "has_primary": has_primary,
        "anatomical_target": cfg.get("anatomical_target"),
    }


def apply_slice_window(volume, source_variable: str, available_sequences: list):
    """
    Crop and uniformly downsample a volume (H, W, N_slices) to the configured window.

    Returns np.ndarray of shape (H, W, max_frames).
    """
    cfg = get_slice_config(source_variable, available_sequences)
    lo, hi = cfg["slice_window"]
    n = volume.shape[-1]
    start = int(n * lo)
    end = max(int(n * hi), start + 1)
    cropped = volume[..., start:end]
    n_crop = cropped.shape[-1]
    k = min(cfg["max_frames"], n_crop)
    indices = np.linspace(0, n_crop - 1, k, dtype=int)
    return cropped[..., indices]
