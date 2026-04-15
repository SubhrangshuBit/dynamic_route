# coding=utf-8
"""
Step 4 — Video ROI masks.

Projects 3D binary ROI masks (from step3) into 2D per-frame space to match the
video frames fed to the model. The projection replicates the exact slice-selection
logic from lib/dataset.aggregate_images() and utils/video.select_slices() so that
mask frame N corresponds exactly to video frame N.

For modalities other than the parcellation input (T1/FLAIR), the mask is first
resampled into the target volume's voxel space before projection.

Output per sample × volume × region:
    dataset/roi_videos/{NACCID}/{region}_{modality}_{vol_idx}_mask.npz
      keys:
        "frames"        : (T, img_size, img_size) uint8 binary mask frames
        "slice_indices" : (T,) int array of the original volume slice indices used

Design note:
    This file imports aggregate_images and pad_slice_to_square directly from
    lib/dataset to guarantee identical preprocessing.
"""

import json
import os
import sys

import nibabel as nib
import nibabel.processing as nib_proc
import numpy as np
from PIL import Image
from scipy.ndimage import zoom

# Ensure project root is importable
_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _ROOT)

from lib.dataset import load_nii_image_safe, pad_slice_to_square, is_black_slice


# ---------------------------------------------------------------------------
# Helpers that mirror aggregate_images() slice-selection logic exactly
# ---------------------------------------------------------------------------

def _get_valid_slice_indices(vol_arr: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Replicate the 3D branch of aggregate_images() to find which slice indices
    survive the black-slice filter, after the same normalization and axis transposition.

    Returns:
        (valid_indices, slice_axis): array of original slice indices that are
        non-black, and the axis used as the slice dimension.
    """
    assert vol_arr.ndim == 3, f"Expected 3D volume, got shape {vol_arr.shape}"

    slice_axis = int(np.argmin(vol_arr.shape))

    # Transpose: move slice_axis to last (same as aggregate_images)
    new_order = [i for i in range(3) if i != slice_axis] + [slice_axis]
    vol_t = np.transpose(vol_arr, new_order)  # (H, W, n_slices)

    # Normalize to [0,255] (same as aggregate_images)
    vmin, vmax = vol_t.min(), vol_t.max()
    if vmax > vmin:
        norm = 255 * (vol_t - vmin) / (vmax - vmin)
    else:
        norm = np.zeros_like(vol_t, dtype=np.float32)

    n_slices = vol_t.shape[-1]
    valid = []
    for k in range(n_slices):
        sl = norm[..., k].astype(np.uint8)
        sl = pad_slice_to_square(sl, pad_value=0)
        if not is_black_slice(sl):
            valid.append(k)

    return np.array(valid, dtype=np.int32), slice_axis


def _select_evenly(valid_indices: np.ndarray, num_slice: int) -> np.ndarray:
    """
    Apply the same evenly-spaced selection as select_slices():
        np.linspace(0, total-1, num_slice, dtype=int)
    on the positions within valid_indices, then look up the actual slice indices.
    """
    total = len(valid_indices)
    if total == 0:
        return np.array([], dtype=np.int32)
    if total <= num_slice:
        return valid_indices.copy()
    positions = np.linspace(0, total - 1, num_slice, dtype=int)
    return valid_indices[positions]


def _ensure_temporal_multiple(frames: np.ndarray, temporal_merge_size: int) -> np.ndarray:
    """
    Cyclically pad frames so count is divisible by temporal_merge_size,
    mirroring ensure_temporal_multiple() in utils/video.py.
    """
    n = len(frames)
    if n == 0:
        raise ValueError("Empty frames array")
    if n % temporal_merge_size == 0:
        return frames
    target = ((n // temporal_merge_size) + 1) * temporal_merge_size
    pad = np.concatenate([frames, frames[:target - n]], axis=0)
    return pad


# ---------------------------------------------------------------------------
# Mask resampling
# ---------------------------------------------------------------------------

def resample_mask_to_volume_space(
    mask_nii: nib.Nifti1Image,
    target_nii_path: str,
) -> np.ndarray:
    """
    Resample a binary mask from parcellation space to the voxel grid of a
    different NIfTI volume (e.g., SWI, T2) using nearest-neighbour interpolation.

    Args:
        mask_nii:        Loaded nibabel image of the binary mask.
        target_nii_path: Path to the target-space NIfTI volume.

    Returns:
        Binary numpy array in target voxel space, same shape as the target.
    """
    try:
        # Load target in canonical space to match load_nii_image_safe()
        target_img = nib.as_closest_canonical(nib.load(target_nii_path))
        resampled = nib_proc.resample_from_to(mask_nii, target_img, order=0)
        return np.asarray(resampled.dataobj, dtype=np.uint8)
    except Exception as e:
        # Fallback: zoom-based resize if nibabel resampling fails
        mask_arr = np.asarray(mask_nii.dataobj, dtype=np.uint8)
        target_img = nib.as_closest_canonical(nib.load(target_nii_path))
        target_shape = target_img.header.get_data_shape()[:3]
        zoom_factors = [t / s for t, s in zip(target_shape, mask_arr.shape[:3])]
        resampled = zoom(mask_arr, zoom_factors, order=0)
        return resampled.astype(np.uint8)


# ---------------------------------------------------------------------------
# Core projection function
# ---------------------------------------------------------------------------

def project_mask_to_frames(
    mask_arr: np.ndarray,
    ref_vol_arr: np.ndarray,
    img_size: int = 128,
    num_slice: int = 32,
    temporal_merge_size: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project a 3D binary mask to 2D per-frame space, replicating the exact
    slice selection used in aggregate_images() + select_slices().

    Args:
        mask_arr:    3D binary mask in the same voxel space as ref_vol_arr.
        ref_vol_arr: 3D reference intensity volume (used to determine slice
                     axis and black-slice filtering).
        img_size:    Output frame spatial size (default 128).
        num_slice:   Maximum frames to produce (default 32).
        temporal_merge_size: Pad frame count to be divisible by this (default 2).

    Returns:
        (frames, selected_indices):
            frames:           (T, img_size, img_size) uint8 binary mask array
            selected_indices: (T,) int32 array of original volume slice indices
    """
    if ref_vol_arr.ndim == 4:
        # 4D volume: use first channel as reference
        ref_vol_arr = ref_vol_arr[..., 0]

    valid_indices, slice_axis = _get_valid_slice_indices(ref_vol_arr)
    if len(valid_indices) == 0:
        # All slices are black — return empty
        return np.zeros((0, img_size, img_size), dtype=np.uint8), np.array([], dtype=np.int32)

    selected_indices = _select_evenly(valid_indices, num_slice)

    # Reorder mask the same way aggregate_images() reorders the volume
    new_order = [i for i in range(3) if i != slice_axis] + [slice_axis]
    mask_t = np.transpose(mask_arr, new_order)  # (H, W, n_slices)

    frames = []
    for idx in selected_indices:
        sl = mask_t[..., idx].astype(np.uint8)
        sl = pad_slice_to_square(sl, pad_value=0)  # (max(H,W), max(H,W))

        # Resize to img_size × img_size using nearest-neighbour (preserve binary)
        pil_mask = Image.fromarray(sl * 255)
        pil_mask = pil_mask.resize((img_size, img_size), Image.NEAREST)
        frame = (np.array(pil_mask) > 127).astype(np.uint8)
        frames.append(frame)

    frames_arr = np.stack(frames, axis=0)  # (T, img_size, img_size)

    # Pad to temporal multiple (mirror ensure_temporal_multiple in video.py)
    frames_arr = _ensure_temporal_multiple(frames_arr, temporal_merge_size)
    # Extend selected_indices with cyclic repetition to match
    n_orig = len(selected_indices)
    n_padded = len(frames_arr)
    if n_padded > n_orig:
        ext = selected_indices[np.arange(n_padded - n_orig) % n_orig]
        selected_indices = np.concatenate([selected_indices, ext])

    return frames_arr, selected_indices.astype(np.int32)


# ---------------------------------------------------------------------------
# Per-sample pipeline
# ---------------------------------------------------------------------------

def build_video_roi_masks_for_sample(
    record: dict,
    roi_mask_dir: str,
    parcellation_nii_path: str,
    out_dir: str = "dataset/roi_videos",
    img_size: int = 128,
    num_slice: int = 32,
    temporal_merge_size: int = 2,
) -> dict:
    """
    For one eval sample, project every ROI mask for every volume into frame space.

    Returns:
        Nested dict: region_name -> modality -> vol_idx -> {
            "npz_path": str,
            "n_frames": int,
        }
    """
    naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
    modality_map: dict[str, str] = record.get("modality_map", {})
    image_paths: list[str] = record.get("3Dimage", [])

    # Group paths by modality
    mod_to_paths: dict[str, list[str]] = {}
    for path in image_paths:
        mod = modality_map.get(path, "UNKNOWN")
        mod_to_paths.setdefault(mod, []).append(path)

    # Load all region masks (already in parcellation space)
    roi_mask_sample_dir = os.path.join(roi_mask_dir, naccid)
    if not os.path.isdir(roi_mask_sample_dir):
        print(f"[step4] WARNING: No ROI masks found at {roi_mask_sample_dir}")
        return {}

    region_mask_niis: dict[str, nib.Nifti1Image] = {}
    for mask_file in os.listdir(roi_mask_sample_dir):
        if mask_file.endswith(".nii.gz"):
            region_name = mask_file.replace(".nii.gz", "")
            # Canonicalize to match load_nii_image_safe() which calls
            # nib.as_closest_canonical() — axis ordering must be identical.
            region_mask_niis[region_name] = nib.as_closest_canonical(
                nib.load(os.path.join(roi_mask_sample_dir, mask_file))
            )

    if not region_mask_niis:
        print(f"[step4] WARNING: No .nii.gz masks in {roi_mask_sample_dir}")
        return {}

    sample_out_dir = os.path.join(out_dir, naccid)
    os.makedirs(sample_out_dir, exist_ok=True)

    parc_nii = nib.load(parcellation_nii_path)
    parc_affine = parc_nii.affine

    results: dict = {}

    for modality, vol_paths in mod_to_paths.items():
        for vol_idx, vol_path in enumerate(vol_paths):
            if not os.path.exists(vol_path):
                continue

            # Load reference intensity volume for slice-axis detection
            try:
                ref_arr = load_nii_image_safe(vol_path)
            except Exception as e:
                print(f"[step4] WARNING: Cannot load {vol_path}: {e}")
                continue

            for region_name, mask_nii in region_mask_niis.items():
                safe_mod = modality.replace("/", "_").replace(" ", "_")
                npz_path = os.path.join(
                    sample_out_dir,
                    f"{region_name}_{safe_mod}_{vol_idx}_mask.npz",
                )

                if os.path.exists(npz_path):
                    results.setdefault(region_name, {}).setdefault(modality, {})[vol_idx] = {
                        "npz_path": npz_path,
                    }
                    continue

                # Resample mask to this volume's voxel space if different from
                # parcellation space (check by comparing shapes + affines)
                ref_shape = ref_arr.shape[:3]
                mask_arr = np.asarray(mask_nii.dataobj, dtype=np.uint8)

                # Compare canonical affines — ref_arr is already canonical
                # (load_nii_image_safe applies as_closest_canonical), and
                # mask_nii was canonicalized at load time above.
                ref_can_affine = nib.as_closest_canonical(nib.load(vol_path)).affine
                same_space = (mask_arr.shape[:3] == ref_shape) and np.allclose(
                    mask_nii.affine, ref_can_affine, atol=1e-3
                )

                if not same_space:
                    try:
                        mask_arr = resample_mask_to_volume_space(mask_nii, vol_path)
                    except Exception as e:
                        print(f"[step4] WARNING: Resampling failed for {region_name}/{modality}: {e}")
                        continue

                try:
                    frames, indices = project_mask_to_frames(
                        mask_arr=mask_arr,
                        ref_vol_arr=ref_arr,
                        img_size=img_size,
                        num_slice=num_slice,
                        temporal_merge_size=temporal_merge_size,
                    )
                except Exception as e:
                    print(f"[step4] WARNING: Projection failed for {region_name}/{modality}/{vol_idx}: {e}")
                    continue

                if len(frames) == 0:
                    continue

                np.savez_compressed(npz_path, frames=frames, slice_indices=indices)
                results.setdefault(region_name, {}).setdefault(modality, {})[vol_idx] = {
                    "npz_path": npz_path,
                    "n_frames": len(frames),
                }

    print(f"[step4] {naccid}: processed {len(results)} regions × {sum(len(m) for m in results.values())} modalities")
    return results


def build_all_video_roi_masks(
    eval_data: list[dict],
    roi_mask_dir: str = "dataset/roi_masks",
    parcellation_dir: str = "dataset/parcellations",
    out_dir: str = "dataset/roi_videos",
    img_size: int = 128,
    num_slice: int = 32,
    temporal_merge_size: int = 2,
) -> dict:
    """
    Project ROI masks to video frame space for all eval samples.

    Returns:
        Dict: naccid -> region_name -> modality -> vol_idx -> {"npz_path": ...}
    """
    all_results = {}

    for record in eval_data:
        naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
        modality = record.get("parcellation_input", {}).get("modality", "unknown")
        safe_mod = modality.replace("/", "_").replace(" ", "_")
        parc_path = os.path.join(
            parcellation_dir, f"{naccid}_{safe_mod}_parcellation.nii.gz"
        )

        if not os.path.exists(parc_path):
            print(f"[step4] WARNING: parcellation not found for {naccid}: {parc_path}")
            continue

        result = build_video_roi_masks_for_sample(
            record=record,
            roi_mask_dir=roi_mask_dir,
            parcellation_nii_path=parc_path,
            out_dir=out_dir,
            img_size=img_size,
            num_slice=num_slice,
            temporal_merge_size=temporal_merge_size,
        )
        all_results[naccid] = result

    return all_results


if __name__ == "__main__":
    eval_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/naccqa/NACC_ATTR_DATA.json"
    with open(eval_path) as f:
        eval_data = json.load(f)
    build_all_video_roi_masks(eval_data)
