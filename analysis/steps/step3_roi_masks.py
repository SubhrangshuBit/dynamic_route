# coding=utf-8
"""
Step 3 — ROI mask generation.

Converts each mri_synthseg parcellation volume into one binary NIfTI mask per
brain region (as defined in brain_region_map.SYNTHSEG_LABELS).

Output per sample × region:
    dataset/roi_masks/{NACCID}/{region_name}.nii.gz

Each mask is in the same voxel space as the parcellation (and therefore the
input structural NIfTI). Affine and header are preserved for later resampling
(Step 4) into the space of other modality volumes.
"""

import os
import json
import sys

import nibabel as nib
import numpy as np

# Must be importable from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from analysis.brain_region_map import SYNTHSEG_LABELS


def generate_roi_masks(
    parcellation_nii_path: str,
    naccid: str,
    out_dir: str = "dataset/roi_masks",
    regions: dict[str, list[int]] | None = None,
    skip_existing: bool = True,
) -> dict[str, str]:
    """
    Generate one binary NIfTI mask per region from a SynthSeg parcellation.

    Args:
        parcellation_nii_path: Path to mri_synthseg output (.nii.gz).
        naccid:                Patient ID used as subdirectory name.
        out_dir:               Base output directory.
        regions:               Dict of region_name -> label_ids.  Defaults to
                               SYNTHSEG_LABELS from brain_region_map.
        skip_existing:         If True, skip writing a mask that already exists.

    Returns:
        Dict mapping region_name -> output mask path.
    """
    if regions is None:
        regions = SYNTHSEG_LABELS

    if not os.path.exists(parcellation_nii_path):
        raise FileNotFoundError(f"Parcellation not found: {parcellation_nii_path}")

    parc_img = nib.load(parcellation_nii_path)
    parc_data = np.asarray(parc_img.dataobj, dtype=np.int32)

    sample_out_dir = os.path.join(out_dir, naccid)
    os.makedirs(sample_out_dir, exist_ok=True)

    region_to_path: dict[str, str] = {}

    for region_name, label_ids in regions.items():
        out_path = os.path.join(sample_out_dir, f"{region_name}.nii.gz")

        if skip_existing and os.path.exists(out_path):
            region_to_path[region_name] = out_path
            continue

        mask = np.isin(parc_data, label_ids).astype(np.uint8)

        if mask.sum() == 0:
            # Region not present in this parcellation — save zero mask anyway
            # so downstream steps know it was attempted
            pass

        mask_img = nib.Nifti1Image(mask, affine=parc_img.affine, header=parc_img.header)
        mask_img.header.set_data_dtype(np.uint8)
        nib.save(mask_img, out_path)
        region_to_path[region_name] = out_path

    print(f"[step3] {naccid}: wrote {len(region_to_path)} region masks to {sample_out_dir}")
    return region_to_path


def generate_all_roi_masks(
    eval_data: list[dict],
    parcellation_dir: str = "dataset/parcellations",
    out_dir: str = "dataset/roi_masks",
    regions: dict[str, list[int]] | None = None,
) -> dict[str, dict[str, str]]:
    """
    Generate ROI masks for all samples in eval_data.

    Expects each record to have:
        "NACCID": str
        "parcellation_input": {"modality": str}

    Returns:
        Dict mapping naccid -> {region_name -> mask_path}.
    """
    results: dict[str, dict[str, str]] = {}

    for record in eval_data:
        naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
        modality = record.get("parcellation_input", {}).get("modality", "unknown")
        safe_mod = modality.replace("/", "_").replace(" ", "_")
        parc_path = os.path.join(
            parcellation_dir,
            f"{naccid}_{safe_mod}_parcellation.nii.gz",
        )

        try:
            masks = generate_roi_masks(
                parcellation_nii_path=parc_path,
                naccid=naccid,
                out_dir=out_dir,
                regions=regions,
            )
            results[naccid] = masks
        except Exception as e:
            print(f"[step3] ERROR for {naccid}: {e}")

    return results


if __name__ == "__main__":
    eval_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/naccqa/NACC_ATTR_DATA.json"
    parc_dir  = sys.argv[2] if len(sys.argv) > 2 else "dataset/parcellations"
    out_dir   = sys.argv[3] if len(sys.argv) > 3 else "dataset/roi_masks"

    with open(eval_path) as f:
        eval_data = json.load(f)

    generate_all_roi_masks(eval_data, parcellation_dir=parc_dir, out_dir=out_dir)
