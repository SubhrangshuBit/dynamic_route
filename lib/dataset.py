import os
import re
import json
import warnings
from typing import Dict, List, Optional, Tuple, Union

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.filters import threshold_otsu
from torch.utils.data import Dataset


# Text helpers
# =============================================================================
def is_mostly_uppercase(text: str, threshold: float = 0.6) -> bool:
    """
    Return True if the proportion of uppercase letters among all alphabetic
    characters exceeds the given threshold.

    Used to detect all-caps radiology reports before case normalization.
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
    """
    if not is_mostly_uppercase(text):
        return text

    text = text.lower()
    text = re.sub(r"\bfindings\b", "FINDINGS", text)
    text = re.sub(r"\bimpression\b", "IMPRESSION", text)

    def capitalize_sentence(match):
        return match.group(1) + match.group(2).upper()

    text = re.sub(r"(^|[\.:\n]\s*)([a-z])", capitalize_sentence, text)
    return text


# NIfTI loading
# =============================================================================
def _get_unscaled_array(img: nib.spatialimages.SpatialImage) -> np.ndarray:
    """
    Return the unscaled ndarray behind img.dataobj without triggering
    ArrayProxy scaling (for structured RGB dtypes where scaling breaks).
    """
    ap = img.dataobj  # ArrayProxy
    if hasattr(ap, "get_unscaled"):
        return ap.get_unscaled()  # type: ignore[attr-defined]
    if hasattr(ap, "_get_unscaled"):
        return ap._get_unscaled()  # type: ignore[attr-defined]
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

    Orientation is normalized to closest canonical (RAS+) when possible, so
    axis 2 of the returned array runs inferior -> superior.

    Returns:
        The array, or (array, affine) if return_affine=True. The return type
        is now the same for scalar and RGB files (previously the scalar branch
        returned (img, array), which broke callers expecting an array).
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

    is_struct_rgb = (dtype.fields is not None) and {"R", "G", "B"}.issubset(
        dtype.fields.keys()
    )
    is_trailing_rgb = (
        (len(shape) >= 1) and (shape[-1] == 3) and (dtype == np.uint8)
    )

    if is_struct_rgb or is_trailing_rgb:
        raw = _get_unscaled_array(img)
        if is_struct_rgb:
            R = np.asarray(raw["R"], dtype=np.float32)
            G = np.asarray(raw["G"], dtype=np.float32)
            B = np.asarray(raw["B"], dtype=np.float32)
        else:
            R = raw[..., 0].astype(np.float32, copy=False)
            G = raw[..., 1].astype(np.float32, copy=False)
            B = raw[..., 2].astype(np.float32, copy=False)
        if rgb_mode == "rgb":
            rgb = np.stack([R, G, B], axis=-1)
            if scale_rgb_to_0_1:
                rgb /= 255.0
            return finish(rgb.astype(np.float32, copy=False))
        if rgb_mode == "grayscale":
            gray = 0.2989 * R + 0.5870 * G + 0.1140 * B
            if scale_rgb_to_0_1:
                gray /= 255.0
            return finish(gray.astype(out_dtype, copy=False))
        raise ValueError(
            f"rgb_mode must be 'grayscale' or 'rgb', got {rgb_mode!r}"
        )

    vol = img.get_fdata(dtype=out_dtype)
    return finish(vol)


# Slice helpers
# =============================================================================
def is_black_slice(arr: np.ndarray, threshold: int = 1) -> bool:
    """Return True if the 2D slice has max value <= threshold."""
    return arr.max() <= threshold


def pad_slice_to_square(
    slice2d: np.ndarray, pad_value: float = 0
) -> np.ndarray:
    """Pad the smaller dimension symmetrically so the result is square."""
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


# Preprocessing
# =============================================================================
RAYLEIGH_STD_FACTOR = np.sqrt(2 - np.pi / 2)  # ~0.655


def head_mask(vol: np.ndarray) -> np.ndarray:
    """
    Foreground (head) mask
    """
    vol = np.nan_to_num(vol, copy=False)
    if vol.size == 0 or vol.max() == vol.min():
        return np.zeros(vol.shape, dtype=bool)
    mask = vol > threshold_otsu(vol, nbins=512)
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        mask = labels == (np.argmax(sizes) + 1)
    return ndimage.binary_fill_holes(mask)


def volume_snr(
    vol: np.ndarray,
    mask: np.ndarray,
    spacing=(1.0, 1.0, 1.0),
    bg_margin_mm: float = 10.0,
) -> float:
    """
    SNR = mean(foreground) / sigma_noise, with sigma estimated from background
    voxels
    """
    if mask.sum() == 0:
        return np.nan
    dist = ndimage.distance_transform_edt(~mask, sampling=spacing)
    bg = (dist > bg_margin_mm) & (vol > 0)
    if bg.sum() < 100:
        return np.nan
    sigma = vol[bg].std() / RAYLEIGH_STD_FACTOR
    if sigma <= 0:
        return np.nan
    return float(vol[mask].mean() / sigma)


def preprocess_volume(
    vol: np.ndarray,
    affine: np.ndarray,
    slice_mm: float = 1.0,
    inplane_mm: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    NeuroVFM-style preprocessing of a RAS+ volume:
    resample to inplane_mm x inplane_mm x slice_mm,
    clip to the 0.5-99.5th percentile, quantize to uint8, zero the background.

    Returns:
        (uint8 volume, boolean head mask, updated affine)
    """
    vol = np.nan_to_num(vol.astype(np.float32, copy=False))
    spacing = nib.affines.voxel_sizes(affine)
    target = np.array([inplane_mm, inplane_mm, slice_mm], dtype=float)

    vol = ndimage.zoom(vol, spacing / target, order=1)
    new_affine = affine.copy()
    new_affine[:3, :3] = affine[:3, :3] @ np.diag(target / spacing)

    mask = head_mask(vol)
    lo, hi = np.percentile(vol, [0.1, 99.9])
    if hi > lo:
        scaled = np.clip((vol - lo) / (hi - lo), 0, 1)
    else:
        scaled = np.zeros_like(vol)
    out = np.round(scaled * 255).astype(np.uint8)
    # out[~mask] = 0
    return out, mask, new_affine


def volume_to_axial_images(
    vol: np.ndarray,
    mask: np.ndarray,
    min_fg: float = 0.01,
    pad_square: bool = True,
) -> Tuple[List[Image.Image], List[int]]:
    """
    Convert a preprocessed RAS+ uint8 volume into axial PIL slices ordered
    inferior -> superior. Slices whose head-mask fraction is below min_fg
    (or that are fully black) are skipped.

    Slices are rotated so anterior is at the top and the patient's left is on
    the image's left (neurological convention).

    Returns:
        (list of PIL.Image, list of kept slice indices)
    """
    images, kept = [], []
    for k in range(vol.shape[2]):
        slice_ = vol[:, :, k]
        if mask[:, :, k].mean() < min_fg or is_black_slice(slice_):
            continue
        slice_ = np.ascontiguousarray(np.rot90(slice_))
        if pad_square:
            slice_ = pad_slice_to_square(slice_, pad_value=0)
        images.append(Image.fromarray(slice_))
        kept.append(k)
    return images, kept


# Candidate selection
# =============================================================================
def iter_candidates(paths: List[str]):
    for path in paths:
        if not os.path.exists(path):
            warnings.warn(f"Missing file, skipping: {path}")
            continue
        try:
            vol, affine = load_nii_image_safe(path, return_affine=True)
        except Exception as e:
            warnings.warn(f"Error loading {path}: {e}")
            continue
        if vol.ndim != 3:
            warnings.warn(
                f"Skipping {path}: expected a 3D volume, got {vol.ndim}D"
            )
            continue
        yield path, vol, affine


def select_best_volume(
    paths: List[str], per_mm3: bool = True
) -> Tuple[
    Optional[dict], Optional[np.ndarray], Optional[np.ndarray], List[dict]
]:
    """
    Score every candidate by SNR and keep the best.

    With per_mm3=True the score is SNR / voxel volume, which removes the bias
    toward thick-slice acquisitions when candidates differ in resolution.

    Returns:
        (best candidate dict, best volume, best affine, all candidate dicts)
    """
    best, best_vol, best_affine, best_rank = None, None, None, -np.inf
    candidates = []
    for path, vol, affine in iter_candidates(paths):
        spacing = nib.affines.voxel_sizes(affine)
        snr = volume_snr(vol, head_mask(vol), spacing=spacing)
        voxel_mm3 = float(np.prod(spacing))
        score = snr / voxel_mm3 if per_mm3 else snr
        cand = {
            "path": path,
            "snr": snr,
            "voxel_mm3": voxel_mm3,
            "score": score,
        }
        candidates.append(cand)
        rank = score if np.isfinite(score) else -np.inf
        if best is None or rank > best_rank:
            best, best_vol, best_affine, best_rank = cand, vol, affine, rank
    return best, best_vol, best_affine, candidates


# Dataset
# =============================================================================
class RadiologyDataset(Dataset):
    """
    PyTorch Dataset for radiology QA from conversations JSON.

    Expects JSON (or list of JSON paths) with records containing:
    - ID, conversations (with "value" for context), QAs (list of {Q, A, ...}),
    - 3Dimage (list of paths), modality_map (path -> modality name).

    For each modality in ALL_MODALITIES, the highest-SNR candidate volume is
    selected, preprocessed, and returned as axial slices:
    full_modality_images[modality] = [[PIL, PIL, ...]]  (one selected volume).
    """

    def __init__(
        self,
        file_path: Union[str, List[str]],
        slice_mm: float = 1.0,
        min_fg: float = 0.10,
        per_mm3: bool = True,
        pad_square: bool = True,
        selection_cache_path: Optional[str] = None,
    ):
        """
        Args:
            file_path: JSON file path or list of paths.
            slice_mm: Spacing between output axial slices in mm .
            min_fg: Minimum head fraction for a slice to be kept (0 keeps all
                non-black slices).
            per_mm3: Rank candidates by SNR per mm^3 instead of raw SNR.
            pad_square: Pad axial slices to square.
            selection_cache_path: Optional JSON written by
                precompute_selection, mapping "modality|path1|path2..." to
                the selected path. Skips SNR scoring at load time.
        """
        self.ALL_MODALITIES = [
            "T1",
            "T2",
            "FLAIR",
            "SWI",
            # "T1CE",
            # "T2_STAR",
            # "BSSFP", "DCE_PITUITARY", "FIELDMAP", "MRA", "MRV", "PD",
            # "REFORMAT", "UNKNOWN_DIAGNOSTIC",
            # "DWI", "DTI", "Diffusion", "ADC", --> 4D volumes
        ]
        self.slice_mm = slice_mm
        self.min_fg = min_fg
        self.per_mm3 = per_mm3
        self.pad_square = pad_square

        # Selection results, keyed by modality + candidate paths. Filled lazily
        # (per DataLoader worker) or loaded from a precomputed JSON.
        self._selection_cache: Dict[str, str] = {}
        if selection_cache_path and os.path.exists(selection_cache_path):
            with open(selection_cache_path, "r", encoding="utf-8") as f:
                self._selection_cache = json.load(f)

        paths = [file_path] if isinstance(file_path, str) else list(file_path)
        self.all_data = []
        for p in paths:
            with open(p, "r", encoding="utf-8") as f:
                self.all_data.extend(json.load(f))

        self.data = []
        skipped = set()
        for idx, record in enumerate(self.all_data):
            record_id = record["ID"]
            if len(record.get("3Dimage", [])) == 0:
                skipped.add(record_id)
                continue
            modality_map = record.get("modality_map", {})
            if not set(modality_map.values()).intersection(
                self.ALL_MODALITIES
            ):
                skipped.add(record_id)
                continue
            record["_orig_json_idx_"] = idx
            self.data.append(record)

        print(
            f"Skipped {len(skipped)} records out of {len(self.all_data)} total."
        )
        if skipped:
            with open("skipped_records.json", "w") as f:
                json.dump(list(skipped), f, ensure_ascii=False, indent=2)
            print("Skipped records have been written to skipped_records.json")

    def __len__(self) -> int:
        return len(self.data)

    @staticmethod
    def _cache_key(modality: str, file_list: List[str]) -> str:
        return "|".join([modality] + sorted(file_list))

    def _build_modality_map(self, modality_map: dict) -> dict:
        """Convert file -> modality mapping to modality -> list of files."""
        out = {}
        for file_name, modality in modality_map.items():
            out.setdefault(modality, []).append(file_name)
        return out

    def _load_images_for_modality(
        self, modality: str, file_list: List[str]
    ) -> Tuple[List[List[Image.Image]], Optional[dict]]:
        """
        Select the best candidate for a modality, preprocess it, and return
        its axial slices as [[PIL, ...]] plus selection info.
        """
        key = self._cache_key(modality, file_list)
        cached_path = self._selection_cache.get(key)

        vol = affine = None
        info = None
        if cached_path is not None and os.path.exists(cached_path):
            try:
                vol, affine = load_nii_image_safe(
                    cached_path, return_affine=True
                )
                info = {"path": cached_path, "from_cache": True}
            except Exception as e:
                warnings.warn(
                    f"Cached selection failed to load ({e}); rescoring."
                )

        if vol is None:
            best, vol, affine, candidates = select_best_volume(
                file_list, per_mm3=self.per_mm3
            )
            if best is None:
                return [], None
            self._selection_cache[key] = best["path"]
            info = {
                "path": best["path"],
                "snr": best["snr"],
                "n_candidates": len(candidates),
                "from_cache": False,
            }

        out, mask, _ = preprocess_volume(vol, affine, slice_mm=self.slice_mm)
        images, _ = volume_to_axial_images(
            out, mask, min_fg=self.min_fg, pad_square=self.pad_square
        )
        return ([images] if images else []), info

    def precompute_selection(self, out_path: str) -> Dict[str, dict]:
        """
        Score all candidates for every record once and write the selections
        to out_path (pass it back as selection_cache_path). Also returns a
        full report with every candidate's SNR for inspection.
        """
        report = {}
        for row in self.data:
            modality_map = self._build_modality_map(
                row.get("modality_map", {})
            )
            for modality in self.ALL_MODALITIES:
                if modality not in modality_map:
                    continue
                file_list = modality_map[modality]
                key = self._cache_key(modality, file_list)
                if key in self._selection_cache:
                    continue
                best, _, _, candidates = select_best_volume(
                    file_list, per_mm3=self.per_mm3
                )
                if best is None:
                    continue
                self._selection_cache[key] = best["path"]
                report[key] = {"selected": best, "candidates": candidates}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self._selection_cache, f, indent=2)
        return report

    def __getitem__(self, idx: int) -> dict:
        """
        Return one sample: naccid, id, qa, clinical_context,
        full_modality_images, selected_volumes.
        """
        row = self.data[idx]
        patient_id = row.get("NACCID", row["ID"])
        patient_identifier = row["ID"]

        modality_map = self._build_modality_map(row.get("modality_map", {}))
        qa_pair = row["QAs"][0]

        clinical_context = row["conversations"][0]["value"]
        if is_mostly_uppercase(clinical_context):
            clinical_context = smart_case_report(clinical_context)
        clinical_context = clinical_context.strip()

        full_modality_images = {}
        selected_volumes = {}
        for modality in self.ALL_MODALITIES:
            if modality not in modality_map:
                continue
            imgs, info = self._load_images_for_modality(
                modality, modality_map[modality]
            )
            if imgs:
                name = modality.replace("_", " ")
                full_modality_images[name] = imgs
                selected_volumes[name] = info["path"]

        return {
            "naccid": patient_id,
            "id": patient_identifier,
            "qa": qa_pair,
            "clinical_context": clinical_context,
            "full_modality_images": full_modality_images,
            "selected_volumes": selected_volumes,
        }
