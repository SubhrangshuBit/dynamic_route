#!/usr/bin/env python
# coding=utf-8
"""
Dataset splitting utilities.

Subcommands
-----------
nacc
    Split an exploded NACC QA JSON into per-subset train/val/test.  
vqa
    Build per-condition train/val splits from vqa_pairs.json (output of
    vqa.py).  Enforces patient-level splits and a configurable
    positive:negative ratio per condition.

Run:
    python lib/data/split.py nacc --input dataset/naccqa/NACC_DATA.json
    python lib/data/split.py vqa  --input dataset/vqa_pairs.json --output_dir dataset/splits
"""

import json
import random
import argparse
from pathlib import Path
from collections import Counter
from typing import Dict, List, Set, Tuple

from sklearn.model_selection import train_test_split


# =============================================================================
# Shared IO + record accessors
# =============================================================================

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if (not isinstance(data, dict)) and (not isinstance(data, list)):
        raise ValueError(f"Expected a JSON dict/list in {path}, got {type(data)}")
    return data


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_qa(rec: dict) -> dict:
    return (rec.get("QAs") or [{}])[0]


def get_pid(rec: dict) -> str:
    return str(rec.get("ID", ""))


# =============================================================================
# NACC subcommand — stratified patient-level splitting
# =============================================================================

# Maps each clinical subset to its NACC source variables
NACC_SUBSET_DEFS: Dict[str, List[str]] = {
    "Hemorrhage":                ["IMAGMICH", "IMAGMACH"],
    "TemporalAtrophy":           ["HIPPATR"],
    "FrontalAtrophy":            ["MRFTLD"],
    "Infarcts":                  ["CVDIMAG1", "CVDIMAG2", "IMAGLAC", "INFNETW"],
    "Stroke":                    ["STKIMAG"],
    "WhiteMatterHyperintensity": ["INFWMH", "IMAGEWMH"],
}

# Maps Question Type ID to a coarse answer family for stratification
QTYPE_FAMILY: Dict[int, str] = {
    0: "letter_choice", 3: "letter_choice", 11: "letter_choice", 12: "letter_choice",
    2: "yes_no",        7: "yes_no",
    5: "true_false",
    4: "classification",
}


def normalize_label(qa: dict) -> str:
    """Normalise a QA answer into a consistent label string for stratification."""
    family = QTYPE_FAMILY.get(int(qa.get("Question Type ID") or 0), "letter_choice")
    answer = str(qa.get("Answer") or "").strip()
    text   = str(qa.get("Answer Text") or "").strip().lower().rstrip(".")
    raw    = answer or text

    if family == "letter_choice":
        return raw[:1].upper() if raw[:1].upper() in "ABCD" else "unknown"
    if family == "yes_no":
        if text in ("yes", "no"):
            return text.capitalize()
        return {"A": "Yes", "B": "No"}.get(raw.upper(), "unknown")
    if family == "true_false":
        return text.capitalize() if text in ("true", "false") else "unknown"
    return text or "unknown"


def _patient_strat_key(recs: List[dict]) -> str:
    """
    Build a stratification key that encodes the full (question_type_id, answer)
    distribution for a patient's records.

    For each unique (qtype, answer) pair the patient has, we record whether it
    is present (1) or absent (0).  The resulting sorted tuple is used as the
    stratum label so that patients with identical QA-answer profiles land in the
    same stratum.

    This is more faithful than a dominant-pair key: a patient who has both a
    Type-2 "Yes" and a Type-2 "No" record gets a distinct key from one who only
    has Type-2 "No", so the rare answer classes (e.g. Stroke Type-2 "Yes" at
    1.8 %) are preserved proportionally across all splits — not just through
    the Normal/Abnormal pre-split.
    """
    qa_pairs = Counter(
        (int(get_qa(r).get("Question Type ID") or 0), normalize_label(get_qa(r)))
        for r in recs
    )
    # Encode as a sorted string so equal distributions produce equal keys
    return "|".join(f"qt{qt}_{ans}" for (qt, ans) in sorted(qa_pairs))


def _collapse_rare_strata(strat: List[str], min_count: int = 2) -> List[str]:
    """Merge strata with fewer than *min_count* samples into 'other'.

    sklearn's train_test_split requires every stratum to have at least as many
    samples as splits; merging tiny strata prevents a ValueError while keeping
    all common strata intact.
    """
    counts = Counter(strat)
    return [s if counts[s] >= min_count else "other" for s in strat]


def patient_split_stratified(
    records:   List[dict],
    test_frac: float = 0.2,
    val_frac:  float = 0.1,
    seed:      int   = 42,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Stratified train/val/test split of patient IDs (leakage-safe).

    Stratification key is the dominant (question_type_id, answer) pair per
    patient, so that rare answer classes (e.g. Stroke Yes/No ≈ 1.8 % "Yes")
    are proportionally represented in every split.  Falls back to a simple
    random split if the stratum distribution is still too skewed for sklearn.

    Returns (train_ids, val_ids, test_ids).
    """
    by_pid: Dict[str, List[dict]] = {}
    for rec in records:
        by_pid.setdefault(get_pid(rec), []).append(rec)

    pids  = list(by_pid.keys())
    strat = [_patient_strat_key(by_pid[p]) for p in pids]
    strat = _collapse_rare_strata(strat)

    try:
        trainval_ids, test_ids = train_test_split(
            pids, test_size=test_frac, random_state=seed, stratify=strat,
        )
    except ValueError:
        trainval_ids, test_ids = train_test_split(
            pids, test_size=test_frac, random_state=seed,
        )

    if val_frac <= 0:
        return set(trainval_ids), set(), set(test_ids)

    strat_tv = [_patient_strat_key(by_pid[p]) for p in trainval_ids]
    strat_tv = _collapse_rare_strata(strat_tv)

    try:
        train_ids, val_ids = train_test_split(
            trainval_ids,
            test_size=val_frac / (1.0 - test_frac),
            random_state=seed,
            stratify=strat_tv,
        )
    except ValueError:
        train_ids, val_ids = train_test_split(
            trainval_ids,
            test_size=val_frac / (1.0 - test_frac),
            random_state=seed,
        )
    return set(train_ids), set(val_ids), set(test_ids)


def filter_by_variables(records: List[dict], variables: List[str]) -> List[dict]:
    var_set = set(variables)
    return [r for r in records if get_qa(r).get("Source Variable") in var_set]


def partition(
    records:   List[dict],
    train_ids: Set[str],
    val_ids:   Set[str],
    test_ids:  Set[str],
) -> Dict[str, List[dict]]:
    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for rec in records:
        pid = get_pid(rec)
        if   pid in train_ids: splits["train"].append(rec)
        elif pid in val_ids:   splits["val"].append(rec)
        elif pid in test_ids:  splits["test"].append(rec)
    return splits


def validate_and_print(splits: Dict[str, List[dict]], name: str) -> None:
    id_sets = {s: {get_pid(r) for r in recs} for s, recs in splits.items()}
    split_names = list(id_sets)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            if overlap := id_sets[a] & id_sets[b]:
                raise ValueError(f"[{name}] ID overlap between {a} and {b}: {overlap}")

    # Collect all answer texts and question types seen across every split
    all_ans_texts = sorted({
        str(get_qa(r).get("Answer Text") or "").strip()
        for recs in splits.values() for r in recs
        if str(get_qa(r).get("Answer Text") or "").strip()
    })
    all_qtypes = sorted({
        int(get_qa(r).get("Question Type ID") or 0)
        for recs in splits.values() for r in recs
    })

    col_w   = max(len(s) for s in (list(splits) + ["split"])) + 2
    ans_w   = max((len(a) for a in all_ans_texts), default=7) + 2
    hdr_ans = "  ".join(f"{a:>{ans_w}}" for a in all_ans_texts)
    sep     = "-" * (col_w + 22 + len(hdr_ans) + 4)

    print(f"\n[{name}]")
    print(f"  {'split':<{col_w}} {'records':>8}  {'patients':>8}  {hdr_ans}")
    print(f"  {sep}")
    for split_name, recs in splits.items():
        total = len(recs) or 1
        dist  = Counter(str(get_qa(r).get("Answer Text") or "").strip() for r in recs)
        cols  = "  ".join(f"{dist.get(a, 0)/total:>{ans_w}.1%}" for a in all_ans_texts)
        print(f"  {split_name:<{col_w}} {len(recs):>8}  {len(id_sets[split_name]):>8}  {cols}")

    # Per-question-type breakdown
    QTYPE_NAMES = {
        2: "Yes/No", 3: "MultiChoice", 5: "True/False",
        7: "Contradiction", 11: "MinimalPair", 12: "ChoiceVerif",
    }
    for qt in all_qtypes:
        qt_splits = {
            s: [r for r in recs if int(get_qa(r).get("Question Type ID") or 0) == qt]
            for s, recs in splits.items()
        }
        if not any(qt_splits.values()):
            continue
        qt_ans = sorted({
            str(get_qa(r).get("Answer") or "").strip()
            for recs in qt_splits.values() for r in recs
            if str(get_qa(r).get("Answer") or "").strip()
        })
        qt_ans_w   = max((len(a) for a in qt_ans), default=7) + 2
        qt_hdr_ans = "  ".join(f"{a:>{qt_ans_w}}" for a in qt_ans)
        qt_sep     = "-" * (col_w + 22 + len(qt_hdr_ans) + 4)
        print(f"\n  Type {qt} ({QTYPE_NAMES.get(qt, f'Type{qt}')})")
        print(f"  {'split':<{col_w}} {'records':>8}  {'patients':>8}  {qt_hdr_ans}")
        print(f"  {qt_sep}")
        for split_name, recs in qt_splits.items():
            total = len(recs) or 1
            dist  = Counter(str(get_qa(r).get("Answer") or "").strip() for r in recs)
            cols  = "  ".join(f"{dist.get(a, 0)/total:>{qt_ans_w}.1%}" for a in qt_ans)
            print(
                f"  {split_name:<{col_w}} {len(recs):>8}  "
                f"{len({get_pid(r) for r in recs}):>8}  {cols}"
            )
    print()



# =============================================================================
# VQA subcommand — condition-based splitting
# =============================================================================

VQA_CONDITIONS = ["HEM", "TUM", "MS", "SVD", "ATR"]


def patient_split_random(
    pids:         List[str],
    val_fraction: float,
    seed:         int,
) -> Tuple[Set[str], Set[str]]:
    """Simple random patient-level train/val split."""
    rng    = random.Random(seed)
    unique = sorted(set(pids))
    rng.shuffle(unique)
    n_val      = max(1, round(len(unique) * val_fraction))
    val_pids   = set(unique[:n_val])
    train_pids = set(unique[n_val:])
    return train_pids, val_pids


def build_condition_split(
    condition:     str,
    all_records:   list,
    val_fraction:  float,
    pos_neg_ratio: float,
    seed:          int,
) -> Tuple[list, list]:
    """
    Build train and val lists for one condition.

    Positives: records where QA Condition == condition and Polarity == positive.
    Negatives: records where QA Condition == condition and Polarity == negative.
    Patient-level split is computed from positives; cross-condition negatives whose
    patient belongs to neither split are distributed proportionally.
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

    pos_pids   = [get_pid(r) for r in positives]
    train_pids, val_pids = patient_split_random(pos_pids, val_fraction, seed)

    pos_train = [r for r in positives if get_pid(r) in train_pids]
    pos_val   = [r for r in positives if get_pid(r) in val_pids]

    neg_train_pool = [r for r in negatives if get_pid(r) in train_pids]
    neg_val_pool   = [r for r in negatives if get_pid(r) in val_pids]
    neg_other      = [r for r in negatives
                      if get_pid(r) not in train_pids and get_pid(r) not in val_pids]

    rng = random.Random(seed + 1)
    rng.shuffle(neg_other)
    split_point = round(len(neg_other) * (1 - val_fraction))
    neg_train_pool.extend(neg_other[:split_point])
    neg_val_pool.extend(neg_other[split_point:])

    def balance(pos: list, neg: list, ratio: float, rng) -> list:
        target_neg = round(len(pos) * (1 - ratio) / ratio)
        if len(neg) > target_neg:
            neg = rng.sample(neg, target_neg)
        return pos + neg

    train_records = balance(pos_train, neg_train_pool, pos_neg_ratio, rng)
    val_records   = balance(pos_val,   neg_val_pool,   pos_neg_ratio, rng)
    rng.shuffle(train_records)
    rng.shuffle(val_records)
    return train_records, val_records


def vqa_split_stats(condition: str, train: list, val: list) -> dict:
    def summarize(records: list) -> dict:
        qa_list = [get_qa(r) for r in records]
        return {
            "n_records":  len(records),
            "n_patients": len({get_pid(r) for r in records}),
            "n_positive": sum(1 for q in qa_list if q.get("Polarity") == "positive"),
            "n_negative": sum(1 for q in qa_list if q.get("Polarity") == "negative"),
            "tier_dist":  dict(Counter(q.get("Tier") for q in qa_list)),
        }
    return {"condition": condition, "train": summarize(train), "val": summarize(val)}


def print_vqa_summary(all_stats: list) -> None:
    sep = "-" * 80
    print(sep)
    print(f"{'Condition':<8} {'Split':<8} {'Records':>8} {'Patients':>9} "
          f"{'Pos':>6} {'Neg':>6} {'T1':>6} {'T2':>6} {'T3':>6} {'T4':>6}")
    print(sep)
    for s in all_stats:
        for split_name in ("train", "val"):
            d  = s[split_name]
            td = d["tier_dist"]
            print(
                f"{s['condition']:<8} {split_name:<8} {d['n_records']:>8} {d['n_patients']:>9} "
                f"{d['n_positive']:>6} {d['n_negative']:>6} "
                f"{td.get(1,0):>6} {td.get(2,0):>6} {td.get(3,0):>6} {td.get(4,0):>6}"
            )
    print(sep)


# =============================================================================
# Entry points
# =============================================================================

def main_nacc(args) -> None:
    records      = load_json(Path(args.input))
    normal_ids   = load_json(Path(args.normal_json))
    abnormal_ids = load_json(Path(args.abnormal_json))
    output_dir   = Path(args.output_dir)

    for subset_name, variables in NACC_SUBSET_DEFS.items():
        print(f"=== {subset_name} {variables} ===")
        subset_recs = filter_by_variables(records, variables)
        if not subset_recs:
            print("  No records — skipping.\n")
            continue

        # Partition subset into NORMAL / ABNORMAL groups using the reference ID lists
        normal_recs   = [r for r in subset_recs if get_pid(r) in set(normal_ids['Normal'])]
        abnormal_recs = [r for r in subset_recs if get_pid(r) in set(abnormal_ids[subset_name])]

        print(
            f"  Normal: {len({get_pid(r) for r in normal_recs})} patients "
            f"({len(normal_recs)} records)  |  "
            f"Abnormal: {len({get_pid(r) for r in abnormal_recs})} patients "
            f"({len(abnormal_recs)} records)"
        )

        # Stratified patient-level split within each group independently
        n_train, n_val, n_test = patient_split_stratified(
            normal_recs, test_frac=args.test_frac, val_frac=args.val_frac, seed=args.seed,
        )
        a_train, a_val, a_test = patient_split_stratified(
            abnormal_recs, test_frac=args.test_frac, val_frac=args.val_frac, seed=args.seed,
        )

        train_ids = n_train | a_train
        val_ids   = n_val   | a_val
        test_ids  = n_test  | a_test

        splits     = partition(subset_recs, train_ids, val_ids, test_ids)
        subset_dir = output_dir / subset_name
        validate_and_print(splits, subset_name)

        for split_name, recs in splits.items():
            path = subset_dir / f"NACC_DATA_{split_name}.json"
            write_json(path, recs)
            print(f"  Wrote {len(recs):>6} records → {path}")
        print()


def main_vqa(args) -> None:
    all_records = load_json(Path(args.input))
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(all_records)} VQA records from {args.input}")

    all_stats = []
    for condition in VQA_CONDITIONS:
        print(f"\nBuilding split for {condition}...")
        train, val = build_condition_split(
            condition, all_records,
            val_fraction=args.val_fraction,
            pos_neg_ratio=args.pos_neg_ratio,
            seed=args.seed,
        )
        if not train and not val:
            continue

        write_json(output_dir / f"{condition}_train.json", train)
        write_json(output_dir / f"{condition}_val.json",   val)
        print(f"  {condition}: train={len(train)}, val={len(val)}")
        all_stats.append(vqa_split_stats(condition, train, val))

    print_vqa_summary(all_stats)
    write_json(output_dir / "split_stats.json", all_stats)
    print(f"\nSaved split stats → {output_dir / 'split_stats.json'}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset splitting utilities.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # nacc subcommand
    n = sub.add_parser("nacc", help="Split NACC QA JSON into per-subset train/val/test files.")
    n.add_argument("--input",         default="dataset/naccqa/NACC_DATA.json")
    n.add_argument("--output_dir",    default="dataset/naccqa")
    n.add_argument("--normal_json",   default="dataset/naccqa/NORMAL.json",
                   help="JSON list of NORMAL patient IDs.")
    n.add_argument("--abnormal_json", default="dataset/naccqa/ABNORMAL.json",
                   help="JSON list of ABNORMAL patient IDs.")
    n.add_argument("--test_frac",     type=float, default=0.2)
    n.add_argument("--val_frac",      type=float, default=0.1)
    n.add_argument("--seed",          type=int,   default=42)

    # vqa subcommand
    v = sub.add_parser("vqa", help="Build per-condition train/val splits from vqa_pairs.json.")
    v.add_argument("--input",         default="dataset/vqa_pairs.json")
    v.add_argument("--output_dir",    default="dataset/splits")
    v.add_argument("--val_fraction",  type=float, default=0.12)
    v.add_argument("--pos_neg_ratio", type=float, default=0.60)
    v.add_argument("--seed",          type=int,   default=42)

    args = parser.parse_args()
    if args.cmd == "nacc":
        main_nacc(args)
    else:
        main_vqa(args)
