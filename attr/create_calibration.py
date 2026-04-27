# coding=utf-8
"""
Step 1 — Generate a calibration dataset.

Reads per-disease NACC_DATA_train.json splits and builds a balanced set with
n_per_group samples for each disease (abnormal) and n_per_group samples for
the shared Normal group.  Every record is stamped with a "disease" key:
  - abnormal records  → "disease": <disease_name>
  - normal records    → "disease": "Normal"

Balance guarantee: each group has exactly n_per_group records (or fewer if the
pool is too small), so Normal and every disease-specific group are equal-sized.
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


def _has_existing_nifti(modality_map: dict) -> bool:
    return any(os.path.exists(p) for p in modality_map)


def _rank_by_modality(records: list[dict], rng: random.Random) -> list[dict]:
    """Shuffle within preference tiers: T1/FLAIR with <3 modalities first,
    then T1/FLAIR with 3+, then everything else."""
    preferred, t1_flair_rest, rest = [], [], []
    for r in records:
        modalities = set(r.get("modality_map", {}).values())
        has_t1_flair = bool(modalities & {"T1", "FLAIR"})
        if has_t1_flair and len(modalities) < 3:
            preferred.append(r)
        elif has_t1_flair:
            t1_flair_rest.append(r)
        else:
            rest.append(r)
    for group in (preferred, t1_flair_rest, rest):
        rng.shuffle(group)
    return preferred + t1_flair_rest + rest


def _load_filtered(base_dir: str, disease: str) -> list[dict]:
    """Load the train split and filter to records with an accessible NIfTI."""
    json_path = os.path.join(base_dir, disease, "NACC_DATA_train.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Train split not found: {json_path}")
    with open(json_path) as f:
        data: list[dict] = json.load(f)
    return [r for r in data if _has_existing_nifti(r.get("modality_map", {}))]


def build_eval_dataset(
    base_dir: str = "dataset/naccqa",
    diseases: list[str] | None = None,
    n_per_group: int = 25,
    seed: int = 42,
    out_path: str = "dataset/naccqa/NACC_ATTR_DATA.json",
) -> list[dict]:
    """
    Collect n_per_group abnormal samples per disease and n_per_group normal
    samples from the shared cross-disease normal pool.  Each record is stamped
    with a "disease" field.

    Balance: every group (Normal + each disease) has <= n_per_group records,
    so no group dominates the attribution statistics.

    Returns the list of collected records.
    """
    if diseases is None:
        diseases = DISEASES

    rng = random.Random(seed)
    all_records: list[dict] = []
    # flat set of every naccid used as abnormal — keeps the normal pool clean.
    all_abnormal_naccids: set[str] = set()

    # Accumulate normals across all disease splits (deduplicated by NACCID).
    normal_pool: dict[str, dict] = {}

    # ── Pass 1: abnormal records per disease ──────────────────────────────────
    for disease in diseases:
        try:
            records = _load_filtered(base_dir, disease)
        except FileNotFoundError as e:
            print(f"[step1] WARNING: {e}")
            continue

        for r in records:
            if r.get("NORMAL") == "Normal":
                nid = r.get("ID", r.get("NACCID", ""))
                if nid and nid not in normal_pool:
                    normal_pool[nid] = r

        abnormal_pool = [r for r in records if r.get("NORMAL") != "Normal"]
        selected = _rank_by_modality(abnormal_pool, rng)[:n_per_group]

        if len(selected) < n_per_group:
            print(
                f"[step1] WARNING: {disease} only has {len(selected)} "
                f"abnormal records (wanted {n_per_group})"
            )

        added = 0
        for r in selected:
            nid = r.get("ID", r.get("NACCID", ""))
            all_abnormal_naccids.add(nid)
            all_records.append({**r, "disease": disease})
            added += 1

        print(f"[step1] {disease}: {added} abnormal record(s)")

    # ── Pass 2: normal records (shared pool, balanced with per-disease count) ─
    # Exclude any subject that appears as abnormal in any disease group.
    normal_candidates = [
        r for nid, r in normal_pool.items() if nid not in all_abnormal_naccids
    ]
    selected_normals = _rank_by_modality(normal_candidates, rng)[:n_per_group]

    if len(selected_normals) < n_per_group:
        print(
            f"[step1] WARNING: Normal pool only has {len(selected_normals)} "
            f"records (wanted {n_per_group})"
        )

    for r in selected_normals:
        all_records.append({**r, "disease": "Normal"})

    print(f"[step1] Normal: {len(selected_normals)} record(s)")

    # ── Write ─────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_records, f, indent=2)

    total = len(all_records)
    print(f"[step1] Wrote {total} records to {out_path}  "
          f"(groups: {len(diseases)} diseases × ≤{n_per_group} + Normal ≤{n_per_group})")
    return all_records


def load_eval_dataset(path: str = "dataset/naccqa/NACC_ATTR_DATA.json") -> list[dict]:
    """Load the combined eval dataset from disk."""
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    base = "dataset/naccqa"
    out  = "dataset/naccqa/NACC_ATTR_DATA.json"
    build_eval_dataset(
        base_dir=base,
        diseases=["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"],
        n_per_group=25,
        out_path=out,
    )
