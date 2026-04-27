# coding=utf-8
"""
Step 2 — SynthSeg cortical parcellation.

Runs FreeSurfer's mri_synthseg on each sample's structural NIfTI (T1/FLAIR
preferred) to generate a full aparc+aseg parcellation volume.

Requirements:
    module load freesurfer/7.4.1   (provides mri_synthseg in $FREESURFER_HOME/bin)

Output per sample:
    dataset/parcellations/{NACCID}_{modality}_parcellation.nii.gz

Each call is idempotent: skips if the output already exists.
"""

import os
import shutil
import subprocess
from pathlib import Path

import torch


def _find_mri_synthseg(freesurfer_home: str | None = None) -> str:
    """
    Locate the mri_synthseg executable.

    Search order:
      1. $FREESURFER_HOME/bin/mri_synthseg (from env or explicit argument)
      2. PATH (if FreeSurfer module is already loaded)

    Raises RuntimeError if not found.
    """
    if freesurfer_home is None:
        freesurfer_home = os.environ.get("FREESURFER_HOME", "")

    candidate = os.path.join(freesurfer_home, "bin", "mri_synthseg")
    if freesurfer_home and os.path.isfile(candidate):
        return candidate

    found = shutil.which("mri_synthseg")
    if found:
        return found

    raise RuntimeError(
        "mri_synthseg not found. Run `module load freesurfer/7.4.1` before "
        "launching this script, or set FREESURFER_HOME."
    )


def run_synthseg(
    input_nii: str,
    output_nii: str,
    freesurfer_home: str | None = None,
    cpu: bool = False,
    robust: bool = True,
    threads: int = 4,
) -> str:
    """
    Run mri_synthseg on a single NIfTI volume.

    Args:
        input_nii:       Path to input structural NIfTI (.nii or .nii.gz).
        output_nii:      Destination path for parcellation (.nii.gz).
        freesurfer_home: Override FREESURFER_HOME; uses env var if None.
        cpu:             Use CPU inference (avoids GPU conflicts).
        robust:          Enable robust mode (slower but better on multi-contrast).
        threads:         Number of CPU threads for mri_synthseg.

    Returns:
        output_nii path.

    Raises:
        RuntimeError on non-zero subprocess exit.
    """
    if os.path.exists(output_nii):
        print(f"[step2] Skipping (exists): {output_nii}")
        return output_nii

    if not os.path.exists(input_nii):
        raise FileNotFoundError(f"Input NIfTI not found: {input_nii}")

    os.makedirs(os.path.dirname(output_nii), exist_ok=True)

    executable = _find_mri_synthseg(freesurfer_home)

    cmd = [
        executable,
        "--i", input_nii,
        "--o", output_nii,
        "--parc",                  # full aparc+aseg parcellation
        "--threads", str(threads),
    ]
    if robust:
        cmd.append("--robust")
    if cpu:
        cmd.append("--cpu")


    print(f"[step2] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"mri_synthseg failed (exit {result.returncode}) for {input_nii}"
        )

    print(f"[step2] Done: {output_nii}")
    return output_nii


def run_all_parcellations(
    json_path: str,
    out_dir: str = "dataset/parcellations",
    freesurfer_home: str | None = None,
    cpu: bool = False,
    threads: int = 4,
) -> None:
    """
    Run mri_synthseg for every file in each record's modality_map and write
    the augmented records back to json_path.

    Each record must have:
        "modality_map": {path: modality_name, ...}

    Each record is augmented with:
        "parcellation_map": {parcellation_path: modality_name, ...}
    where each parcellation path is the input stem + "_parcellation.nii"
    placed under out_dir.
    """
    import json

    with open(json_path) as f:
        eval_data: list[dict] = json.load(f)

    for record in eval_data:
        naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
        modality_map: dict[str, str] = record.get("modality_map", {})
        parcellation_map: dict[str, str] = {}

        for input_path, modality in modality_map.items():
            stem = Path(input_path).name
            for ext in (".nii.gz", ".nii"):
                if stem.endswith(ext):
                    stem = stem[: -len(ext)]
                    break
            out_path = os.path.join(out_dir, f"{stem}_parcellation.nii")

            try:
                run_synthseg(
                    input_nii=input_path,
                    output_nii=out_path,
                    freesurfer_home=freesurfer_home,
                    cpu=cpu,
                    threads=threads,
                )
                parcellation_map[out_path] = modality
            except Exception as e:
                print(f"[step2] ERROR for {naccid} ({modality}): {e}")

        record["parcellation_map"] = parcellation_map

    with open(json_path, "w") as f:
        json.dump(eval_data, f, indent=2)

    total = sum(len(r.get("parcellation_map", {})) for r in eval_data)
    print(f"[step2] Completed {total} parcellations across {len(eval_data)} records.")
    print(f"[step2] Updated {json_path}")


if __name__ == "__main__":
    eval_path = "dataset/naccqa/NACC_ATTR_DATA.json"
    out_dir   = "dataset/parcellations"

    device = False if torch.cuda.is_available() else True
    run_all_parcellations(eval_path, out_dir=out_dir, cpu=device)