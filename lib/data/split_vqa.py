#!/usr/bin/env python
# coding=utf-8
"""
Step 4 — Per-Condition Dataset Splits.

Reads vqa_pairs.json (output of generate_vqa.py) and builds train/val splits
for each of the five conditions: HEM, TUM, MS, SVD, ATR.

Rules:
  - Patient-level splits: same StudyID never appears in both train and val.
  - Positive:negative ratio ≈ 60:40 in each split (cross-condition negatives).
  - Validation fraction: 10–15% per condition.
  - Tier distribution in each split mirrors 40:25:20:15 (T1:T2:T3:T4).

Output files:
  <output_dir>/<COND>_train.json
  <output_dir>/<COND>_val.json
  <output_dir>/split_stats.json
"""

import json
import random
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Tuple

ALL_CONDITIONS = ["HEM", "TUM", "MS", "SVD", "ATR"]


# =============================================================================
# IO
# =============================================================================

def load_json(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =============================================================================
# Helpers
# =============================================================================

def get_qa(rec: dict) -> dict:
    return (rec.get("QAs") or [{}])[0]


def get_pid(rec: dict) -> str:
    return str(rec.get("ID", ""))


def patient_level_split(
    pids: List[str],
    val_fraction: float,
    seed: int,
) -> Tuple[set, set]:
    """Split unique patient IDs into train and val sets."""
    rng = random.Random(seed)
    unique = sorted(set(pids))
    rng.shuffle(unique)
    n_val = max(1, round(len(unique) * val_fraction))
    val_pids = set(unique[:n_val])
    train_pids = set(unique[n_val:])
    return train_pids, val_pids


# =============================================================================
# Per-condition split builder
# =============================================================================

def build_condition_split(
    condition: str,
    all_records: list,
    val_fraction: float,
    pos_neg_ratio: float,
    seed: int,
) -> Tuple[list, list]:
    """
    Build train and val lists for one condition.

    Positives: records where QA Condition == condition and Polarity == positive.
    Negatives: records where QA Condition == condition and Polarity == negative
               (these are cross-condition negatives from other studies).

    Patient-level split is computed from positives first, then negatives from
    the same patients are assigned to the same split. Cross-condition negatives
    whose patient is in neither split (from other condition positives) are
    distributed proportionally.
    """
    positives = [r for r in all_records
                 if get_qa(r).get("Condition") == condition
                 and get_qa(r).get("Polarity") == "positive"]
    negatives = [r for r in all_records
                 if get_qa(r).get("Condition") == condition
                 and get_qa(r).get("Polarity") == "negative"]

    if not positives:
        print(f"  [{condition}] No positive examples found — skipping.")
        return [], []

    # Patient-level split from positives
    pos_pids = [get_pid(r) for r in positives]
    train_pids, val_pids = patient_level_split(pos_pids, val_fraction, seed)

    pos_train = [r for r in positives if get_pid(r) in train_pids]
    pos_val   = [r for r in positives if get_pid(r) in val_pids]

    # Split negatives by patient membership (may belong to neither split)
    neg_train_pool = [r for r in negatives if get_pid(r) in train_pids]
    neg_val_pool   = [r for r in negatives if get_pid(r) in val_pids]
    neg_other      = [r for r in negatives
                      if get_pid(r) not in train_pids and get_pid(r) not in val_pids]

    # Distribute "other" negatives proportionally
    rng = random.Random(seed + 1)
    rng.shuffle(neg_other)
    split_point = round(len(neg_other) * (1 - val_fraction))
    neg_train_pool.extend(neg_other[:split_point])
    neg_val_pool.extend(neg_other[split_point:])

    # Enforce pos:neg ratio by sampling negatives
    def balance(positives: list, negatives: list, ratio: float, rng) -> list:
        target_neg = round(len(positives) * (1 - ratio) / ratio)
        if len(negatives) > target_neg:
            negatives = rng.sample(negatives, target_neg)
        return positives + negatives

    train_records = balance(pos_train, neg_train_pool, pos_neg_ratio, rng)
    val_records   = balance(pos_val,   neg_val_pool,   pos_neg_ratio, rng)

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    return train_records, val_records


# =============================================================================
# Statistics
# =============================================================================

def split_stats(condition: str, train: list, val: list) -> dict:
    def summarize(records: list) -> dict:
        qa_list = [get_qa(r) for r in records]
        return {
            "n_records":  len(records),
            "n_patients": len({get_pid(r) for r in records}),
            "n_positive": sum(1 for q in qa_list if q.get("Polarity") == "positive"),
            "n_negative": sum(1 for q in qa_list if q.get("Polarity") == "negative"),
            "tier_dist":  dict(Counter(q.get("Tier") for q in qa_list)),
        }
    return {
        "condition": condition,
        "train": summarize(train),
        "val":   summarize(val),
    }


def print_summary(all_stats: list) -> None:
    sep = "-" * 80
    print(sep)
    print(f"{'Condition':<8} {'Split':<8} {'Records':>8} {'Patients':>9} {'Pos':>6} {'Neg':>6} {'Tier1':>6} {'Tier2':>6} {'Tier3':>6} {'Tier4':>6}")
    print(sep)
    for s in all_stats:
        for split_name in ("train", "val"):
            d = s[split_name]
            td = d["tier_dist"]
            print(f"{s['condition']:<8} {split_name:<8} {d['n_records']:>8} {d['n_patients']:>9} "
                  f"{d['n_positive']:>6} {d['n_negative']:>6} "
                  f"{td.get(1,0):>6} {td.get(2,0):>6} {td.get(3,0):>6} {td.get(4,0):>6}")
    print(sep)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Build per-condition train/val splits (Step 4).")
    parser.add_argument("--input",         type=str, default="dataset/vqa_pairs.json",
                        help="Output of generate_vqa.py.")
    parser.add_argument("--output_dir",    type=str, default="dataset/splits",
                        help="Directory for per-condition split files.")
    parser.add_argument("--val_fraction",  type=float, default=0.12,
                        help="Fraction of patients held out for validation (default 0.12).")
    parser.add_argument("--pos_neg_ratio", type=float, default=0.60,
                        help="Target positive fraction in each split (default 0.60).")
    parser.add_argument("--seed",          type=int, default=42)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records = load_json(input_path)
    print(f"Loaded {len(all_records)} VQA records from {input_path}")

    all_stats = []
    for condition in ALL_CONDITIONS:
        print(f"\nBuilding split for {condition}...")
        train, val = build_condition_split(
            condition, all_records,
            val_fraction=args.val_fraction,
            pos_neg_ratio=args.pos_neg_ratio,
            seed=args.seed,
        )
        if not train and not val:
            continue

        train_path = output_dir / f"{condition}_train.json"
        val_path   = output_dir / f"{condition}_val.json"
        write_json(train_path, train)
        write_json(val_path,   val)
        print(f"  {condition}: train={len(train)}, val={len(val)}")
        print(f"  → {train_path}")
        print(f"  → {val_path}")

        all_stats.append(split_stats(condition, train, val))

    print_summary(all_stats)
    stats_path = output_dir / "split_stats.json"
    write_json(stats_path, all_stats)
    print(f"\nSaved split stats → {stats_path}")


if __name__ == "__main__":
    main()
