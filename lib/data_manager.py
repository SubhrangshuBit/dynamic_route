# coding=utf-8
"""
Radiology QA dataset: NIfTI loading, slice extraction, and PyTorch Dataset.

Loads conversation-style JSON (NACC-style) with 3Dimage paths and modality_map,
produces samples with full_modality_images (PIL lists per modality), context,
and qa (Question/Answer). Supports optional text normalization for
mostly-uppercase reports.
"""

import json
import os
import re
from typing import List, Tuple, Union
from collections import Counter

import nibabel as nib
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


# =============================================================================
# Text helpers (clinical report normalization)
# =============================================================================

def is_mostly_uppercase(text: str, threshold: float = 0.6) -> bool:
    """
    Return True if the proportion of uppercase letters among all alphabetic
    characters exceeds the given threshold.

    Used to detect all-caps radiology reports before case normalization.

    Args:
        text: Input string (e.g. clinical context).
        threshold: Fraction of letters that must be uppercase (default 0.6).

    Returns:
        True if uppercase ratio >= threshold, False otherwise.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    uppercase_count = sum(1 for c in letters if c.isupper())
    return uppercase_count / len(letters) >= threshold


def smart_case_report(text: str) -> str:
    """
    Normalize mostly-uppercase report text: lowercase body, preserve FINDINGS/
    IMPRESSION headers, and capitalize sentence starts.

    Leaves text unchanged if it is not mostly uppercase.

    Args:
        text: Raw report string.

    Returns:
        Normalized string.
    """
    if not is_mostly_uppercase(text):
        return text

    # Step 1: lowercase everything
    text = text.lower()
    text = re.sub(r"\bfindings\b", "FINDINGS", text)
    text = re.sub(r"\bimpression\b", "IMPRESSION", text)

    def capitalize_sentence(match):
        return match.group(1) + match.group(2).upper()

    text = re.sub(r"(^|[\.:\n]\s*)([a-z])", capitalize_sentence, text)
    return text


# =============================================================================
# NIfTI loading
# =============================================================================

def _get_unscaled_array(img: nib.spatialimages.SpatialImage) -> np.ndarray:
    """
    Return the unscaled ndarray behind img.dataobj without triggering
    ArrayProxy scaling (for structured RGB dtypes where scaling breaks).

    Prefers public get_unscaled(); falls back to _get_unscaled() on older nibabel.
    """
    ap = img.dataobj  # ArrayProxy
    # Nibabel >=3.2 exposes get_unscaled(); older versions only have _get_unscaled().
    if hasattr(ap, "get_unscaled"):
        return ap.get_unscaled()               # type: ignore[attr-defined]
    if hasattr(ap, "_get_unscaled"):
        return ap._get_unscaled()              # type: ignore[attr-defined]
    # Last resort: this will scale (undesired), but keeps function working.
    return np.asanyarray(ap)


def load_nii_image_safe(
    file_path: str,
    *,
    rgb_mode: str = "grayscale",
    out_dtype=np.float32,
    scale_rgb_to_0_1: bool = True,
    return_affine: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Load a NIfTI file with correct handling of scalar and RGB volumes.

    - Scalar volumes: uses get_fdata(dtype=out_dtype) and header scaling.
    - RGB (structured or trailing channel): uses unscaled buffer and converts
      to float grayscale (ITU-R BT.601 luma) or RGB.

    Orientation is normalized to closest canonical when possible.

    Args:
        file_path: Path to .nii or .nii.gz.
        rgb_mode: "grayscale" or "rgb" for multi-channel data.
        out_dtype: Output dtype for scalar/grayscale.
        scale_rgb_to_0_1: Scale RGB [0,255] to [0,1].
        return_affine: If True, return (array, affine).

    Returns:
        Array (and optionally affine). Grayscale/scalar shape (H,W,D) or similar;
        RGB shape (..., 3).
    """
    try:
        img = nib.as_closest_canonical(nib.load(file_path))
    except Exception:
        img = nib.load(file_path)

    hdr = img.header
    dtype = hdr.get_data_dtype()
    shape = hdr.get_data_shape()

    def finish(x: np.ndarray):
        if return_affine:
            return x, img.affine
        return x

    # Detect structured RGB (e.g., DT_RGB24 → dtype with fields 'R','G','B')
    is_struct_rgb = (dtype.fields is not None) and {"R", "G", "B"}.issubset(dtype.fields.keys())
    # Detect trailing-channel RGB (e.g., shape (..., 3) with uint8)
    is_trailing_rgb = (len(shape) >= 1) and (shape[-1] == 3) and (dtype == np.uint8)

    if is_struct_rgb or is_trailing_rgb:
        raw = _get_unscaled_array(img)
        if is_struct_rgb:
            # raw is structured with fields 'R','G','B'
            R = np.asarray(raw["R"], dtype=np.float32)
            G = np.asarray(raw["G"], dtype=np.float32)
            B = np.asarray(raw["B"], dtype=np.float32)
        else:
            # trailing-channel last dim = 3 uint8
            R = raw[..., 0].astype(np.float32, copy=False)
            G = raw[..., 1].astype(np.float32, copy=False)
            B = raw[..., 2].astype(np.float32, copy=False)
        if rgb_mode == "rgb":
            rgb = np.stack([R, G, B], axis=-1)
            if scale_rgb_to_0_1:
                rgb /= 255.0
            return finish(rgb.astype(np.float32, copy=False))

        if rgb_mode == "grayscale":
            # ITU-R BT.601 luma coefficients
            gray = 0.2989 * R + 0.5870 * G + 0.1140 * B
            if scale_rgb_to_0_1:
                gray /= 255.0
            return finish(gray.astype(out_dtype, copy=False))
        raise ValueError(f"rgb_mode must be 'grayscale' or 'rgb', got {rgb_mode!r}")

    vol = img.get_fdata(dtype=out_dtype)
    return finish(vol)


# =============================================================================
# Slice helpers
# =============================================================================

def is_black_slice(arr: np.ndarray, threshold: int = 1) -> bool:
    """Return True if the 2D slice has max value <= threshold (skip for aggregation)."""
    return arr.max() <= threshold


def pad_slice_to_square(slice2d: np.ndarray, pad_value: float = 0) -> np.ndarray:
    """
    Pad the smaller dimension symmetrically so the result is square.

    Args:
        slice2d: 2D array (e.g. one slice from a volume).
        pad_value: Constant value for padding.

    Returns:
        Square array of shape (max(H,W), max(H,W)).
    """
    h, w = slice2d.shape
    if h == w:
        return slice2d
    if h < w:
        total_pad = w - h
        pad_top, pad_bottom = total_pad // 2, total_pad - total_pad // 2
        pad_left = pad_right = 0
    else:
        total_pad = h - w
        pad_left, pad_right = total_pad // 2, total_pad - total_pad // 2
        pad_top = pad_bottom = 0
    return np.pad(
        slice2d,
        pad_width=((pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
        constant_values=pad_value,
    )


# =============================================================================
# Image aggregation (NIfTI → list of PIL)
# =============================================================================

def aggregate_images(file_list: List[str]) -> List[Image.Image]:
    """
    Load one or more NIfTI files and return a single list of PIL Images (one per
    non-black slice), normalized and padded to square.

    Handles 3D (one volume) and 4D (multi-channel) NIfTIs. Smallest dimension is
    treated as the slice dimension; slices are min-max normalized to [0,255],
    padded to square, and converted to PIL. Black slices are skipped.

    Args:
        file_list: Paths to NIfTI files (e.g. one path per modality file).

    Returns:
        List of PIL.Image (RGB not required; grayscale images).
    """
    images = []
    for path in file_list:
        if not os.path.exists(path):
            continue
        try:
            img = load_nii_image_safe(path)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            continue
        if img.ndim == 3:
            smallest_dim_index = np.argmin(img.shape)
            
            # Build new axes: move smallest to the end
            new_axes_order = [i for i in range(img.ndim) if i != smallest_dim_index] + [smallest_dim_index]
            
            # Transpose the array as per new axes order
            img = np.transpose(img, axes=new_axes_order)
            
            # Normalize the image
            img_min, img_max = img.min(), img.max()
            if img_max > img_min:
                img = 255 * (img - img_min) / (img_max - img_min)
            else:
                img = img * 0
            
            for k in range(img.shape[-1]):
                slice_ = img[..., k].astype(np.uint8)
                slice_ = pad_slice_to_square(slice_, pad_value=0)
                # Skip black slices
                if is_black_slice(slice_):
                    continue
                images.append(Image.fromarray(slice_))
        
        elif img.ndim == 4:
            H, W, D, C = img.shape

            # Iterate over channels
            for c in range(C):
                channel_img = img[..., c]

                # Find the smallest dimension
                smallest_dim_index = np.argmin(channel_img.shape)
                
                # Move the smallest dimension to the end
                new_axes_order = [i for i in range(channel_img.ndim) if i != smallest_dim_index] + [smallest_dim_index]
                channel_img = np.transpose(channel_img, axes=new_axes_order)
                
                # Normalize each channel
                img_min, img_max = channel_img.min(), channel_img.max()
                if img_max > img_min:
                    channel_img = 255 * (channel_img - img_min) / (img_max - img_min)
                else:
                    channel_img = channel_img * 0
                
                # Append slices to list
                for k in range(channel_img.shape[-1]):
                    slice_ = channel_img[..., k].astype(np.uint8)
                    
                    # We pad slice to square
                    slice_ = pad_slice_to_square(slice_, pad_value=0)
                    
                    # Skip black slices
                    if is_black_slice(slice_):
                        continue
                    images.append(Image.fromarray(slice_))
        else:
            slice_ = img.astype(np.uint8)
            if not is_black_slice(slice_):
                images.append(Image.fromarray(slice_))
    return images


# =============================================================================
# Dataset
# =============================================================================

class RadiologyDataset(Dataset):
    """
    PyTorch Dataset for radiology QA from NACC-style JSON.

    Expects JSON (or list of JSON paths) with records containing:
    - ID, conversations (with "value" for context), QAs (list of {Question, Answer, ...}),
    - 3Dimage (list of paths), modality_map (path -> modality name).

    Filters to records that have at least one 3D image and at least one modality
    in ALL_MODALITIES. Each __getitem__ loads NIfTIs for all allowed modalities,
    builds full_modality_images (modality name -> list of lists of PIL Images)
    and grounded_modality_images (subset used by the QA), plus context and qa.
    """

    def __init__(self, file_path: Union[str, List[str]]):
        """
        Load and filter records from one or more JSON files.

        Args:
            file_path: Single path to a JSON file, or list of paths. Each JSON
                should be a list of record dicts with ID, conversations, QAs,
                3Dimage, modality_map.
        """
        # Define all possible modalities once
        self.ALL_MODALITIES = [
            "T1", "T1CE", "T2", "FLAIR", "T2_STAR", "SWI", 
            "DWI", "DTI", "Diffusion", "ADC",
            # "BSSFP", "DCE_PITUITARY", "FIELDMAP",
            # "MRA", "MRV", "PD",
            # "REFORMAT", "UNKNOWN_DIAGNOSTIC"
        ]
        
        paths = [file_path] if isinstance(file_path, str) else list(file_path)
        self.all_data = []
        for p in paths:
            with open(p, "r", encoding="utf-8") as f:
                self.all_data.extend(json.load(f))

        self.data = []
        answer_counter = Counter()
        self.sample_labels: List[Union[str, None]] = []
        skipped = set()
        for idx, record in enumerate(self.all_data):
            record_id = record["ID"]
            if len(record.get("3Dimage", [])) == 0:
                skipped.add(record_id)
                continue
            modality_map = record.get("modality_map", {})
            if not set(modality_map.values()).intersection(self.ALL_MODALITIES):
                skipped.add(record_id)
                continue
            record["_orig_json_idx_"] = idx
            self.data.append(record)

            # Collect labels without triggering expensive NIfTI loading.
            qas = record.get("QAs", []) or []
            first_ans = None
            if qas:
                first_ans = qas[0].get("Answer")
                for qa in qas:
                    ans = qa.get("Answer")
                    if ans is not None:
                        answer_counter[str(ans)] += 1
            self.sample_labels.append(f"Answer: {first_ans}")

        print(f"Skipped {len(skipped)} records out of {len(self.all_data)} total.")
        if skipped:
            with open("skipped_records.json", "w") as f:
                json.dump(list(skipped), f, ensure_ascii=False, indent=2)
            print(f"Skipped records have been written to skipped_records.json")

        # Global answer distribution aggregated over all QAs for kept records.
        self.global_answer_counts = dict(answer_counter)

    def __len__(self) -> int:
        return len(self.data)

    def _build_modality_map(self, modality_map: dict) -> dict:
        """Convert file -> modality mapping to modality -> list of files."""
        out = {}
        for file_name, modality in modality_map.items():
            out.setdefault(modality, []).append(file_name)
        return out

    def _load_images_for_modality(self, file_list: List[str]) -> List[List[Image.Image]]:
        """Load NIfTIs for a modality and return list of volume (list of PIL) per file."""
        imgs = []
        for path in file_list:
            vol_images = aggregate_images([path])
            if vol_images:
                imgs.append(vol_images)
        return imgs

    def __getitem__(self, idx: int) -> dict:
        """
        Return one sample: id, context, full_modality_images, grounded_modality_images,
        clinical_context, qa (with Question, Answer, etc.).
        """
        row = self.data[idx]

        patient_id = row["ID"]

        # ---------- Build modality → files ----------
        modality_map = self._build_modality_map(
            row.get("modality_map", {})
        )

        # ---------- Context ----------
        context = row["conversations"][0]["value"]
        context = re.sub(r"\s+", " ", context).strip()

        # ---------- Q&A ----------
        qa_pair = row["QAs"][0]

        # Clean clinical context
        clinical_context = row["conversations"][0]["value"]
        if is_mostly_uppercase(clinical_context):
            clinical_context = smart_case_report(clinical_context)
        clinical_context = clinical_context.strip()

        # MRI modalities     
        grounded_modalities = set(qa_pair.get("grounded", []))

        # ======================================================
        # 1. FULL MODALITY IMAGES (load once)
        # ======================================================
        full_modality_images = {}
        for modality in self.ALL_MODALITIES:
            if modality in modality_map:
                imgs = self._load_images_for_modality(modality_map[modality])
                if imgs:
                    full_modality_images[modality.replace("_", " ")] = imgs

        # ======================================================
        # 2. GROUNDED MODALITY IMAGES (subset of full)
        # ======================================================
        grounded_modality_images = {}
        for modality in grounded_modalities:
            key = modality.replace("_", " ")
            if key in full_modality_images:
                grounded_modality_images[key] = full_modality_images[key]

        # ======================================================
        # Debug: print modality keys for each branch
        # ======================================================
        # print(f"\n[{patient_id}] Modality Keys:")
        # print(f"  Full:        {sorted(full_modality_images.keys())}")
        # print(f"  Grounded:    {sorted(grounded_modality_images.keys())}")

        return {
            "id": patient_id,
            "context": context,
            "full_modality_images": full_modality_images,
            "grounded_modality_images": grounded_modality_images,
            "clinical_context": clinical_context,
            "qa": qa_pair,
        }
