# coding=utf-8
"""
Step 5 — Patch-space ROI masks.

Converts 2D frame binary masks (128×128) into the patch token grid used by
Qwen3.5-4B's vision encoder blocks.

Architecture facts (Qwen3.5-4B):
    - patch_size = 16  →  8×8 patches per 128×128 frame
    - Each block processes a packed 1D sequence of shape (total_tokens, 1024)
    - Token layout: frame-major, row-major within each frame
      token_idx = frame_idx * H_patches * W_patches + row * W_patches + col
    - For a 32-frame video: total_tokens = 32 × 8 × 8 = 2048

Outputs:
    For each sample, a dict is built and saved:
        dataset/roi_videos/{NACCID}/patch_masks.npz
          keys per region_name: (T, H_patches, W_patches) binary uint8 array
          + "token_indices_{region}": flat int32 array of token positions

    These are consumed directly by step6_gradient.py.
"""

import json
import os
import sys

import numpy as np

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _ROOT)

PATCH_SIZE: int = 16       # pixels per patch (Qwen3.5 vision encoder)
H_PATCHES: int = 8         # 128 / 16
W_PATCHES: int = 8         # 128 / 16


# ---------------------------------------------------------------------------
# Core patch conversion
# ---------------------------------------------------------------------------

def frame_mask_to_patch_mask(
    frame_mask: np.ndarray,
    patch_size: int = PATCH_SIZE,
    threshold: float = 0.25,
) -> np.ndarray:
    """
    Downsample a 128×128 binary frame mask to an 8×8 patch-level binary mask.

    A patch is considered active (=1) if more than `threshold` fraction of its
    pixels are inside the ROI.

    Args:
        frame_mask: (H, W) uint8 binary array (values 0 or 1).
        patch_size: Spatial size of each patch in pixels.
        threshold:  Fraction of active pixels required to activate a patch.

    Returns:
        (H//patch_size, W//patch_size) uint8 binary array.
    """
    H, W = frame_mask.shape
    H_p = H // patch_size
    W_p = W // patch_size

    # Reshape to (H_p, patch_size, W_p, patch_size)
    tiled = frame_mask[:H_p * patch_size, :W_p * patch_size].reshape(
        H_p, patch_size, W_p, patch_size
    )
    # Mean over spatial dims of each patch → fraction of active pixels
    frac = tiled.mean(axis=(1, 3))  # (H_p, W_p) float
    return (frac > threshold).astype(np.uint8)


def build_patch_roi_masks(
    frame_masks: np.ndarray,
    patch_size: int = PATCH_SIZE,
    threshold: float = 0.25,
) -> np.ndarray:
    """
    Apply frame_mask_to_patch_mask across all frames.

    Args:
        frame_masks: (T, H, W) uint8 binary array.
        patch_size:  Pixels per patch.
        threshold:   Active-pixel threshold per patch.

    Returns:
        (T, H_p, W_p) uint8 binary patch mask array.
    """
    T = len(frame_masks)
    H_p = frame_masks.shape[1] // patch_size
    W_p = frame_masks.shape[2] // patch_size
    out = np.zeros((T, H_p, W_p), dtype=np.uint8)
    for t in range(T):
        out[t] = frame_mask_to_patch_mask(frame_masks[t], patch_size, threshold)
    return out


def patch_mask_to_token_indices(patch_masks: np.ndarray) -> np.ndarray:
    """
    Convert a (T, H_p, W_p) binary patch mask to a flat array of token indices
    in the packed sequence processed by vision encoder blocks.

    Token ordering (Qwen3.5-4B):
        token_idx = frame_idx * (H_p * W_p) + row * W_p + col

    Args:
        patch_masks: (T, H_p, W_p) binary uint8 array.

    Returns:
        1D int32 array of token indices where patch_masks == 1.
    """
    T, H_p, W_p = patch_masks.shape
    tokens_per_frame = H_p * W_p

    indices = []
    for t in range(T):
        rows, cols = np.where(patch_masks[t] > 0)
        for r, c in zip(rows, cols):
            indices.append(t * tokens_per_frame + r * W_p + c)

    return np.array(indices, dtype=np.int32)


# ---------------------------------------------------------------------------
# Per-sample patch mask builder
# ---------------------------------------------------------------------------

def build_patch_masks_for_sample(
    naccid: str,
    roi_video_dir: str = "dataset/roi_videos",
    patch_size: int = PATCH_SIZE,
    threshold: float = 0.25,
    skip_existing: bool = True,
) -> dict[str, np.ndarray]:
    """
    Load all per-region frame masks for a sample and compute patch-level masks.

    Scans roi_video_dir/{naccid}/ for *_mask.npz files, loads each, computes the
    patch mask across frames, and aggregates by region name (OR across all
    modalities and volumes for that region — union of patches across modalities).

    Returns:
        Dict: region_name -> (T_max, H_p, W_p) binary uint8 patch mask
              where T_max is the maximum frame count seen across volumes
              for that region.
    """
    sample_dir = os.path.join(roi_video_dir, naccid)
    if not os.path.isdir(sample_dir):
        print(f"[step5] WARNING: No directory {sample_dir}")
        return {}

    out_npz = os.path.join(sample_dir, "patch_masks.npz")
    if skip_existing and os.path.exists(out_npz):
        print(f"[step5] Loading existing patch masks: {out_npz}")
        data = np.load(out_npz, allow_pickle=False)
        return {k: data[k] for k in data.files}

    # Collect per-region frame masks across all modality/vol files
    # region_name -> list of (T, 8, 8) patch masks
    region_patch_masks: dict[str, list[np.ndarray]] = {}

    for fname in sorted(os.listdir(sample_dir)):
        if not fname.endswith("_mask.npz"):
            continue
        npz_path = os.path.join(sample_dir, fname)
        try:
            data = np.load(npz_path)
        except Exception as e:
            print(f"[step5] WARNING: Cannot load {npz_path}: {e}")
            continue

        frames = data["frames"]  # (T, 128, 128) uint8
        if len(frames) == 0:
            continue

        # Parse region name from filename: {region}_{modality}_{vol_idx}_mask.npz
        # region name may contain underscores, so strip the last 3 parts
        parts = fname.replace("_mask.npz", "").rsplit("_", 2)
        if len(parts) < 3:
            continue
        region_name = parts[0]

        patch_mask = build_patch_roi_masks(frames, patch_size=patch_size, threshold=threshold)
        region_patch_masks.setdefault(region_name, []).append(patch_mask)

    if not region_patch_masks:
        print(f"[step5] WARNING: No frame masks found for {naccid}")
        return {}

    # Union across volumes: for each region, OR all patch masks
    # (a patch is active if it is active in ANY modality/volume)
    # Use the T from the longest/first mask; pad shorter ones if needed
    region_final: dict[str, np.ndarray] = {}
    for region_name, mask_list in region_patch_masks.items():
        # Find the representative T (use T from the primary modality — longest)
        T_ref = max(m.shape[0] for m in mask_list)
        H_p, W_p = mask_list[0].shape[1], mask_list[0].shape[2]
        combined = np.zeros((T_ref, H_p, W_p), dtype=np.uint8)
        for pm in mask_list:
            T_pm = pm.shape[0]
            T_use = min(T_pm, T_ref)
            combined[:T_use] |= pm[:T_use]
        region_final[region_name] = combined

    # Save compressed
    np.savez_compressed(out_npz, **region_final)
    print(f"[step5] {naccid}: saved patch masks for {len(region_final)} regions → {out_npz}")
    return region_final


def build_all_patch_masks(
    eval_data: list[dict],
    roi_video_dir: str = "dataset/roi_videos",
    patch_size: int = PATCH_SIZE,
    threshold: float = 0.25,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Build patch-level ROI masks for all eval samples.

    Returns:
        Dict: naccid -> region_name -> (T, H_p, W_p) uint8 array.
    """
    all_patch_masks = {}
    for record in eval_data:
        naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
        masks = build_patch_masks_for_sample(
            naccid=naccid,
            roi_video_dir=roi_video_dir,
            patch_size=patch_size,
            threshold=threshold,
        )
        all_patch_masks[naccid] = masks
    return all_patch_masks


def load_patch_masks_for_sample(
    naccid: str,
    roi_video_dir: str = "dataset/roi_videos",
) -> dict[str, np.ndarray]:
    """Load pre-computed patch masks from disk for one sample."""
    npz_path = os.path.join(roi_video_dir, naccid, "patch_masks.npz")
    if not os.path.exists(npz_path):
        return {}
    data = np.load(npz_path, allow_pickle=False)
    return {k: data[k] for k in data.files}


if __name__ == "__main__":
    eval_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/naccqa/NACC_ATTR_DATA.json"
    roi_video_dir = sys.argv[2] if len(sys.argv) > 2 else "dataset/roi_videos"

    with open(eval_path) as f:
        eval_data = json.load(f)

    build_all_patch_masks(eval_data, roi_video_dir=roi_video_dir)
