# coding=utf-8
"""
Step 7 — ROI attribution: map brain region masks onto saved gradient maps.

Loads the raw (n_layers, T, H_p, W_p) gradient norm maps from step 6 and
aggregates them over brain region patches derived directly from the
mri_synthseg parcellation volume.

The mapping avoids all NIfTI coordinate-system issues by applying the exact
same slice-selection logic that aggregate_images() uses to build the video:
  1. Load the parcellation input volume (T1/FLAIR) with nib.as_closest_canonical
     to determine slice_axis and non-black frame selection.
  2. Apply the identical transposition and linspace selection to the parcellation
     volume (which is in the same voxel space as the input T1/FLAIR).
  3. Resize each parcellation slice to (img_size, img_size) nearest-neighbor.
  4. For each (frame, patch_row, patch_col): check which SYNTHSEG labels are
     present and accumulate the gradient score for matching regions.

Output per sample:
    results/attribution/scores_raw/{NACCID}.npz   (same format as before step 8)
      key "result": dict with
        naccid, disease, layer_scores {region: [L0..LN]}, n_layers
"""

import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _ROOT)

from lib.dataset import load_nii_image_safe, pad_slice_to_square, is_black_slice
from analysis.brain_region_map import SYNTHSEG_LABELS


# ---------------------------------------------------------------------------
# Slice-selection helpers (mirror aggregate_images logic exactly)
# ---------------------------------------------------------------------------

def _compute_slice_selection(
    ref_arr: np.ndarray,
    num_slice: int,
    temporal_merge_size: int,
) -> tuple[int, np.ndarray]:
    """
    Replicate the slice-selection logic from aggregate_images().

    Args:
        ref_arr:  3D canonical reference volume (from load_nii_image_safe).
        num_slice: target number of frames.
        temporal_merge_size: frame count padded to multiple of this.

    Returns:
        (slice_axis, selected_indices):
            slice_axis:       which axis is the slice dimension.
            selected_indices: (T,) int32 array of selected slice indices
                              (with cyclic padding to temporal_merge_size multiple).
    """
    if ref_arr.ndim == 4:
        ref_arr = ref_arr[..., 0]

    slice_axis = int(np.argmin(ref_arr.shape))
    new_order = [i for i in range(3) if i != slice_axis] + [slice_axis]
    ref_t = np.transpose(ref_arr, new_order)   # (H, W, n_slices)

    vmin, vmax = float(ref_t.min()), float(ref_t.max())
    if vmax > vmin:
        norm = 255.0 * (ref_t - vmin) / (vmax - vmin)
    else:
        norm = np.zeros_like(ref_t, dtype=np.float32)

    n_slices = ref_t.shape[-1]
    valid = []
    for k in range(n_slices):
        sl = norm[..., k].astype(np.uint8)
        sl = pad_slice_to_square(sl, pad_value=0)
        if not is_black_slice(sl):
            valid.append(k)

    if not valid:
        return slice_axis, np.array([], dtype=np.int32)

    valid_arr = np.array(valid, dtype=np.int32)
    n_valid = len(valid_arr)

    if n_valid <= num_slice:
        selected = valid_arr.copy()
    else:
        positions = np.linspace(0, n_valid - 1, num_slice, dtype=int)
        selected = valid_arr[positions]

    # Cyclic padding to temporal_merge_size multiple (mirrors ensure_temporal_multiple)
    n = len(selected)
    if n % temporal_merge_size != 0:
        target = ((n // temporal_merge_size) + 1) * temporal_merge_size
        pad = selected[np.arange(target - n) % n]
        selected = np.concatenate([selected, pad])

    return slice_axis, selected.astype(np.int32)


# ---------------------------------------------------------------------------
# Parcellation slice → patch-level region presence
# ---------------------------------------------------------------------------

def _parc_slice_to_patch_presence(
    parc_t: np.ndarray,
    slice_idx: int,
    img_size: int,
    H_p: int,
    W_p: int,
) -> dict[str, np.ndarray]:
    """
    Extract one parcellation slice and return a per-region boolean patch mask.

    Args:
        parc_t:     Transposed parcellation array (H, W, n_slices), int32.
        slice_idx:  Which slice to extract.
        img_size:   Target spatial size (e.g. 128).
        H_p, W_p:  Patch grid dimensions (e.g. 8, 8).

    Returns:
        Dict: region_name -> (H_p, W_p) bool array.
              True where the patch contains at least one voxel of that region.
    """
    sl = parc_t[..., slice_idx].astype(np.int32)       # (H, W) labels
    sl = pad_slice_to_square(sl, pad_value=0)           # (max(H,W), max(H,W))

    # Resize to (img_size, img_size) nearest-neighbor preserving label integers
    if sl.shape[0] != img_size or sl.shape[1] != img_size:
        zh = img_size / sl.shape[0]
        zw = img_size / sl.shape[1]
        sl = zoom(sl.astype(np.float32), (zh, zw), order=0).astype(np.int32)

    # Split into (H_p, patch_h, W_p, patch_w) — row-major reshape is correct here
    patch_h = img_size // H_p
    patch_w = img_size // W_p
    patches = sl.reshape(H_p, patch_h, W_p, patch_w)  # (H_p, patch_h, W_p, patch_w)

    region_presence: dict[str, np.ndarray] = {}
    for region_name, label_ids in SYNTHSEG_LABELS.items():
        label_ids_arr = np.array(label_ids, dtype=np.int32)
        present = np.isin(patches, label_ids_arr).any(axis=(1, 3))  # (H_p, W_p) bool
        if present.any():
            region_presence[region_name] = present
    return region_presence


# ---------------------------------------------------------------------------
# Core ROI attribution for one sample
# ---------------------------------------------------------------------------

def compute_roi_scores_for_sample(
    gradmaps_path: str,
    parc_path: str,
    ref_vol_path: str,
    img_size: int = 128,
    num_slice: int = 32,
    temporal_merge_size: int = 2,
) -> dict[str, list[float]]:
    """
    Aggregate saved gradient maps over brain region patches from the parcellation.

    Args:
        gradmaps_path: Path to {NACCID}_gradmaps.npz from step 6.
        parc_path:     Path to the mri_synthseg parcellation .nii.gz.
        ref_vol_path:  Path to the NIfTI volume used as input to SynthSeg
                       (the parcellation_input from step 1 annotation).
        img_size:      Frame spatial size (must match step 6 config).
        num_slice:     Target frame count (must match step 6 config).
        temporal_merge_size: Temporal padding multiple (must match step 6 config).

    Returns:
        Dict: region_name -> [score_L0, score_L1, ..., score_LN]
    """
    # Load gradient maps
    data = np.load(gradmaps_path, allow_pickle=False)
    grad_maps = data["grad_maps"].astype(np.float32)   # (n_layers, T, H_p, W_p)
    parc_frame_start = int(data["parc_frame_start"])
    parc_n_frames = int(data["parc_n_frames"])
    n_layers = int(data["n_layers"])
    H_p = int(data["H_p"])
    W_p = int(data["W_p"])

    T_total = grad_maps.shape[1]

    # Identify the frame window corresponding to the parcellation input volume
    if parc_n_frames > 0:
        frame_start = parc_frame_start
        frame_end = min(parc_frame_start + parc_n_frames, T_total)
    else:
        # Fallback: use all frames if tracking was not available
        frame_start = 0
        frame_end = T_total

    parc_grad = grad_maps[:, frame_start:frame_end]    # (n_layers, T_parc, H_p, W_p)
    T_parc = parc_grad.shape[1]

    if T_parc == 0:
        return {}

    # Load reference volume to determine slice selection (same as aggregate_images)
    try:
        ref_arr = load_nii_image_safe(ref_vol_path)    # canonical (H, W, D)
    except Exception as e:
        print(f"[step7] WARNING: Cannot load ref vol {ref_vol_path}: {e}")
        return {}

    slice_axis, selected_indices = _compute_slice_selection(
        ref_arr, num_slice, temporal_merge_size
    )

    if len(selected_indices) == 0:
        print(f"[step7] WARNING: All slices black for {ref_vol_path}")
        return {}

    # Load parcellation in canonical orientation (same as ref vol)
    try:
        parc_img = nib.as_closest_canonical(nib.load(parc_path))
        parc_arr = np.asarray(parc_img.dataobj, dtype=np.int32)
    except Exception as e:
        print(f"[step7] WARNING: Cannot load parcellation {parc_path}: {e}")
        return {}

    # Transpose parcellation the same way as the reference volume
    new_order = [i for i in range(3) if i != slice_axis] + [slice_axis]
    parc_t = np.transpose(parc_arr, new_order)         # (H, W, n_slices)
    n_parc_slices = parc_t.shape[-1]

    # Accumulate layer scores per region
    layer_scores: dict[str, np.ndarray] = {
        r: np.zeros(n_layers, dtype=np.float64) for r in SYNTHSEG_LABELS
    }

    T_use = min(T_parc, len(selected_indices))

    for t in range(T_use):
        slice_idx = int(selected_indices[t])
        if slice_idx >= n_parc_slices:
            continue

        region_presence = _parc_slice_to_patch_presence(
            parc_t, slice_idx, img_size, H_p, W_p
        )

        for region_name, present in region_presence.items():
            # parc_grad[:, t, :, :] shape: (n_layers, H_p, W_p)
            # Sum gradient norms over patches where this region is present
            layer_scores[region_name] += (
                parc_grad[:, t] * present[np.newaxis]
            ).sum(axis=(1, 2))

    # Return only regions with at least one non-zero score
    return {
        r: scores.tolist()
        for r, scores in layer_scores.items()
        if scores.any()
    }


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_roi_attribution(
    eval_data: list[dict],
    gradmaps_dir: str = "results/attribution/gradmaps",
    parcellation_dir: str = "dataset/parcellations",
    out_dir: str = "results/attribution/scores_raw",
    img_size: int = 128,
    num_slice: int = 32,
    temporal_merge_size: int = 2,
    skip_existing: bool = True,
) -> list[dict]:
    """
    Apply brain region masks to gradient maps for all eval samples.

    Reads grad maps from gradmaps_dir, writes per-sample result dicts
    to out_dir/{NACCID}.npz (same format expected by step 8).
    """
    os.makedirs(out_dir, exist_ok=True)
    results = []

    for record in eval_data:
        naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
        out_path = os.path.join(out_dir, f"{naccid}.npz")

        if skip_existing and os.path.exists(out_path):
            print(f"[step7] Skipping (exists): {out_path}")
            results.append({"naccid": naccid, "skipped": True})
            continue

        gradmaps_path = os.path.join(gradmaps_dir, f"{naccid}_gradmaps.npz")
        if not os.path.exists(gradmaps_path):
            print(f"[step7] WARNING: grad maps not found for {naccid}: {gradmaps_path}")
            continue

        parc_input = record.get("parcellation_input", {})
        ref_vol_path = parc_input.get("path", "")
        modality = parc_input.get("modality", "unknown")
        safe_mod = modality.replace("/", "_").replace(" ", "_")
        parc_path = os.path.join(
            parcellation_dir, f"{naccid}_{safe_mod}_parcellation.nii.gz"
        )

        if not os.path.exists(parc_path):
            print(f"[step7] WARNING: parcellation not found for {naccid}: {parc_path}")
            continue

        if not os.path.exists(ref_vol_path):
            print(f"[step7] WARNING: reference volume not found: {ref_vol_path}")
            continue

        print(f"[step7] Processing {naccid} ({record.get('disease', '?')})...")

        try:
            layer_scores = compute_roi_scores_for_sample(
                gradmaps_path=gradmaps_path,
                parc_path=parc_path,
                ref_vol_path=ref_vol_path,
                img_size=img_size,
                num_slice=num_slice,
                temporal_merge_size=temporal_merge_size,
            )
        except Exception as e:
            print(f"[step7] ERROR for {naccid}: {e}")
            continue

        if not layer_scores:
            print(f"[step7] WARNING: empty scores for {naccid}")
            continue

        n_layers = len(next(iter(layer_scores.values())))
        result = {
            "naccid": naccid,
            "disease": record.get("disease", ""),
            "layer_scores": layer_scores,
            "n_layers": n_layers,
        }
        np.savez_compressed(out_path, result=np.array(result, dtype=object))
        print(f"[step7] Saved: {out_path}  ({len(layer_scores)} regions, {n_layers} layers)")
        results.append(result)

    print(f"[step7] Completed {len(results)} samples.")
    return results


if __name__ == "__main__":
    eval_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/naccqa/NACC_ATTR_DATA.json"
    gradmaps_dir = sys.argv[2] if len(sys.argv) > 2 else "results/attribution/gradmaps"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "results/attribution/scores_raw"

    with open(eval_path) as f:
        eval_data = json.load(f)

    run_roi_attribution(eval_data, gradmaps_dir=gradmaps_dir, out_dir=out_dir)
