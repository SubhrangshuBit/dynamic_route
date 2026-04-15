# coding=utf-8
"""
Step 1 — Sample collection.

Reads per-disease NACC_DATA_val.json splits and selects 2 samples per disease,
preferring entries that have a T1 (or FLAIR) NIfTI available for SynthSeg.
Writes the combined 12-sample eval set to dataset/naccqa/NACC_ATTR_DATA.json,
annotating each record with 'disease' and 'parcellation_input' keys.
"""

import json
import os
import random
from pathlib import Path

DISEASES = [
    "Hemorrhage",
    "TemporalAtrophy",
    "FrontalAtrophy",
    "Infarcts",
    "Stroke",
    "WhiteMatterHyperintensity",
]

# Priority order for selecting the structural NIfTI for parcellation
_MODALITY_PRIORITY = ["T1", "FLAIR", "T2", "T2_STAR", "SWI", "DWI"]


def select_parcellation_input(modality_map: dict) -> tuple[str, str] | None:
    """
    Return (nifti_path, modality) for the best SynthSeg input available.

    Priority: T1 > FLAIR > T2 > T2_STAR > SWI > DWI > any.
    Returns None if modality_map is empty.
    """
    if not modality_map:
        return None

    # Build reverse map: modality -> list of paths
    mod_to_paths: dict[str, list[str]] = {}
    for path, mod in modality_map.items():
        mod_to_paths.setdefault(mod, []).append(path)

    for preferred in _MODALITY_PRIORITY:
        if preferred in mod_to_paths:
            return mod_to_paths[preferred][0], preferred

    # Fallback: any available
    path, mod = next(iter(modality_map.items()))
    return path, mod


def _has_existing_nifti(modality_map: dict) -> bool:
    """Return True if at least one NIfTI path in the record exists on disk."""
    return any(os.path.exists(p) for p in modality_map)


def _rank_by_modality(records: list[dict], rng: random.Random) -> list[dict]:
    """Shuffle records within T1/FLAIR-preferred order."""
    has_t1_flair = [r for r in records if set(r.get("modality_map", {}).values()) & {"T1", "FLAIR"}]
    rest = [r for r in records if r not in has_t1_flair]
    rng.shuffle(has_t1_flair)
    rng.shuffle(rest)
    return has_t1_flair + rest


def sample_disease(
    base_dir: str,
    disease: str,
    n_normal: int = 5,
    n_abnormal: int = 5,
    seed: int = 42,
) -> list[dict]:
    """
    Load the disease val split and return n_normal + n_abnormal samples,
    split equally between NORMAL (NORMAL == 'Normal') and abnormal cases.
    T1/FLAIR records are preferred within each pool.

    Args:
        base_dir:    Path to dataset/naccqa/.
        disease:     Disease name matching subdirectory under base_dir.
        n_normal:    Number of normal cases to select.
        n_abnormal:  Number of abnormal cases to select.
        seed:        Random seed for reproducibility.

    Returns:
        List of annotated record dicts (up to n_normal + n_abnormal).
    """
    json_path = os.path.join(base_dir, disease, "NACC_DATA_val.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Val split not found: {json_path}")

    with open(json_path) as f:
        data: list[dict] = json.load(f)

    has_nifti = [r for r in data if _has_existing_nifti(r.get("modality_map", {}))]
    normal_pool   = [r for r in has_nifti if r.get("NORMAL") == "Normal"]
    abnormal_pool = [r for r in has_nifti if r.get("NORMAL") != "Normal"]

    if not normal_pool and not abnormal_pool:
        raise ValueError(f"No records with accessible NIfTI files for {disease}")

    rng = random.Random(seed)
    selected = (
        _rank_by_modality(normal_pool, rng)[:n_normal]
        + _rank_by_modality(abnormal_pool, rng)[:n_abnormal]
    )

    if not selected:
        raise ValueError(f"No samples selected for {disease}")

    if len(_rank_by_modality(normal_pool, rng)[:n_normal]) < n_normal:
        print(f"[step1] WARNING: {disease} has only {len(normal_pool)} normal records (wanted {n_normal})")
    if len(_rank_by_modality(abnormal_pool, rng)[:n_abnormal]) < n_abnormal:
        print(f"[step1] WARNING: {disease} has only {len(abnormal_pool)} abnormal records (wanted {n_abnormal})")

    # Annotate with disease label and parcellation target
    annotated = []
    for record in selected:
        record = dict(record)  # shallow copy
        record["disease"] = disease

        parc = select_parcellation_input(record.get("modality_map", {}))
        if parc is None:
            raise ValueError(f"No modality found for {record.get('NACCID', record.get('ID'))}")
        record["parcellation_input"] = {"path": parc[0], "modality": parc[1]}

        annotated.append(record)

    return annotated


def build_eval_dataset(
    base_dir: str = "dataset/naccqa",
    diseases: list[str] | None = None,
    n_normal: int = 5,
    n_abnormal: int = 5,
    seed: int = 42,
    out_path: str = "dataset/naccqa/NACC_ATTR_DATA.json",
) -> list[dict]:
    """
    Collect n_normal + n_abnormal samples per disease, deduplicate by ID,
    and write to out_path.

    Returns the list of collected records.
    """
    if diseases is None:
        diseases = DISEASES

    all_records: list[dict] = []
    seen_naccids: set[str] = set()

    for disease in diseases:
        try:
            records = sample_disease(
                base_dir, disease,
                n_normal=n_normal, n_abnormal=n_abnormal,
                seed=seed,
            )
        except (FileNotFoundError, ValueError) as e:
            print(f"[step1] WARNING: {e}")
            continue

        added = 0
        for r in records:
            nid = r.get("ID", r.get("NACCID", ""))
            if nid in seen_naccids:
                print(f"[step1] Skipping duplicate NACCID {nid} for {disease}")
                continue
            seen_naccids.add(nid)
            all_records.append(r)
            added += 1
        print(f"[step1] {disease}: selected {added} sample(s)")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_records, f, indent=2)

    print(f"[step1] Wrote {len(all_records)} records to {out_path}")
    return all_records


def load_eval_dataset(path: str = "dataset/naccqa/NACC_ATTR_DATA.json") -> list[dict]:
    """Load the combined eval dataset from disk."""
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else "dataset/naccqa"
    out = sys.argv[2] if len(sys.argv) > 2 else "dataset/naccqa/NACC_ATTR_DATA.json"
    build_eval_dataset(base_dir=base, out_path=out)
