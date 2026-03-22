#!/usr/bin/env python
# coding=utf-8
"""
create_data.py

Split an exploded NACC QA JSON into per-subset train/val/test files.
A single global patient-level split is computed once so that the same
patient always lands in the same partition across all subsets.
"""

import json
import random
import argparse
from pathlib import Path
from collections import Counter
from typing import Dict, List, Set, Tuple

from sklearn.model_selection import train_test_split


# =============================================================================
# Configuration
# =============================================================================

# Maps each clinical subset to its NACC source variables
SUBSET_DEFS: Dict[str, List[str]] = {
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


# =============================================================================
# IO helpers
# =============================================================================

def load_records(json_path: Path) -> List[Dict]:
    """Load a JSON list of exploded NACC QA records from disk."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {json_path}, got {type(data)}")
    return data


def write_json(path: Path, obj) -> None:
    """Write an object to a JSON file, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =============================================================================
# Record accessors
# =============================================================================

def get_qa(rec: Dict) -> Dict:
    """Return the single QA dict for an exploded record (one QA per record)."""
    return (rec.get("QAs") or [{}])[0]


def get_pid(rec: Dict) -> str:
    """Return the patient ID used for leakage-safe splitting."""
    return str(rec.get("ID", ""))


# =============================================================================
# Label normalisation (used only for stratification keys and diagnostics)
# =============================================================================

def normalize_label(qa: Dict) -> str:
    """
    Normalise a QA answer into a consistent label string.
    Letter-choice questions return A/B/C/D; yes_no returns Yes/No;
    true_false returns True/False; others return lowercased text.
    """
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

    return text or "unknown"   # classification / open_ended


# =============================================================================
# Patient-level stratified split
# =============================================================================

def _patient_strat_key(recs: List[Dict]) -> str:
    """Build a stratification key for a patient based on their dominant QA type and label."""
    qtypes = Counter(int(get_qa(r).get("Question Type ID") or 0) for r in recs)
    labels = Counter(normalize_label(get_qa(r)) for r in recs)
    dom_qtype = max(qtypes, key=qtypes.get, default=-1)
    dom_label = max(labels, key=labels.get, default="unknown")
    return f"qt={dom_qtype}|lab={dom_label}"


def patient_split(
    records:   List[Dict],
    test_frac: float = 0.2,
    val_frac:  float = 0.0,
    seed:      int   = 42,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Split patient IDs into train / val / test sets (stratified, leakage-safe).
    Returns three sets of patient ID strings.
    """
    by_pid: Dict[str, List[Dict]] = {}
    for rec in records:
        by_pid.setdefault(get_pid(rec), []).append(rec)

    pids  = list(by_pid.keys())
    strat = [_patient_strat_key(by_pid[p]) for p in pids]

    trainval_ids, test_ids = train_test_split(
        pids, test_size=test_frac, random_state=seed, stratify=strat,
    )

    if val_frac <= 0:
        return set(trainval_ids), set(), set(test_ids)

    strat_tv = [_patient_strat_key(by_pid[p]) for p in trainval_ids]
    train_ids, val_ids = train_test_split(
        trainval_ids,
        test_size=val_frac / (1.0 - test_frac),
        random_state=seed,
        stratify=strat_tv,
    )
    return set(train_ids), set(val_ids), set(test_ids)


# =============================================================================
# Filtering and partitioning
# =============================================================================

def filter_by_variables(records: List[Dict], variables: List[str]) -> List[Dict]:
    """Return only records whose Source Variable is in the given list."""
    var_set = set(variables)
    return [r for r in records if get_qa(r).get("Source Variable") in var_set]


def partition(
    records:   List[Dict],
    train_ids: Set[str],
    val_ids:   Set[str],
    test_ids:  Set[str],
) -> Dict[str, List[Dict]]:
    """Assign each record to train / val / test based on precomputed patient ID sets."""
    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for rec in records:
        pid = get_pid(rec)
        if   pid in train_ids: splits["train"].append(rec)
        elif pid in val_ids:   splits["val"].append(rec)
        elif pid in test_ids:  splits["test"].append(rec)
    return splits


# =============================================================================
# Diagnostics
# =============================================================================

def validate_and_print(splits: Dict[str, List[Dict]], name: str) -> None:
    """
    Assert no patient ID overlap between splits and print per-split statistics.
    Raises ValueError on any leakage detected.
    """
    id_sets = {s: {get_pid(r) for r in recs} for s, recs in splits.items()}

    # Leakage check — every pair of splits must be disjoint
    split_names = list(id_sets)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            if overlap := id_sets[a] & id_sets[b]:
                raise ValueError(f"[{name}] ID overlap between {a} and {b}: {overlap}")

    print(f"[{name}]")
    for split_name, recs in splits.items():
        answer_dist = Counter(get_qa(r).get("Answer", "") for r in recs)
        label_dist  = Counter(normalize_label(get_qa(r)) for r in recs)
        total       = len(recs) or 1
        pct         = {k: f"{v/total:.1%}" for k, v in sorted(answer_dist.items())}
        print(
            f"  [{split_name}] IDs={len(id_sets[split_name])}  "
            f"records={len(recs)}  answers={dict(answer_dist)}  "
            f"pct={pct}  labels={dict(label_dist)}"
        )


# =============================================================================
# Balanced evaluation split
# =============================================================================

def make_balanced_split(
    records:       List[Dict],
    min_per_class: int = 50,
    seed:          int = 42,
) -> List[Dict]:
    """
    Downsample records so each (question_type, label) bucket has equal size.
    Each bucket is capped at min(min_per_class, smallest_bucket_size).
    """
    rng = random.Random(seed)

    # Group records into (qtype_id, label) buckets
    buckets: Dict[Tuple[int, str], List[Dict]] = {}
    for rec in records:
        qa    = get_qa(rec)
        qtype = int(qa.get("Question Type ID") or 0)
        label = normalize_label(qa)
        buckets.setdefault((qtype, label), []).append(rec)

    # For each question type, sample equally across all labels
    by_qtype: Dict[int, Dict[str, List[Dict]]] = {}
    for (qtype, label), items in buckets.items():
        by_qtype.setdefault(qtype, {})[label] = items

    selected: List[Dict] = []
    for qtype, label_map in sorted(by_qtype.items()):
        target = min(min_per_class, min(len(v) for v in label_map.values()))
        for items in label_map.values():
            shuffled = list(items)
            rng.shuffle(shuffled)
            selected.extend(shuffled[:target])

    rng.shuffle(selected)
    return selected


# =============================================================================
# Main
# =============================================================================

def main():
    """Parse arguments, run the global patient split, and write per-subset files."""
    parser = argparse.ArgumentParser(
        description="Split exploded NACC QA JSON into per-subset train/val/test files."
    )
    parser.add_argument("--input",         default="dataset/naccqa/NACC_conversationsQAs_exploded.json")
    parser.add_argument("--output_dir",    default="dataset/naccqa")
    parser.add_argument("--test_frac",     type=float, default=0.2)
    parser.add_argument("--val_frac",      type=float, default=0.0)
    parser.add_argument("--seed",          type=int,   default=42)
    parser.add_argument("--balanced_eval", action="store_true",
                        help="Also write downsampled balanced val/test splits.")
    parser.add_argument("--min_per_class", type=int,   default=50,
                        help="Target samples per (qtype, label) in balanced eval splits.")
    args = parser.parse_args()

    records    = load_records(Path(args.input))
    output_dir = Path(args.output_dir)

    # Single global patient-level split — ensures a patient seen across multiple
    # subsets always lands in the same partition, preventing cross-subset leakage.
    train_ids, val_ids, test_ids = patient_split(
        records, test_frac=args.test_frac, val_frac=args.val_frac, seed=args.seed,
    )
    print(f"Global split: {len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} test IDs\n")

    for subset_name, variables in SUBSET_DEFS.items():
        print(f"=== {subset_name} {variables} ===")

        subset_recs = filter_by_variables(records, variables)
        if not subset_recs:
            print("  No records — skipping.\n")
            continue

        splits     = partition(subset_recs, train_ids, val_ids, test_ids)
        subset_dir = output_dir / subset_name
        validate_and_print(splits, subset_name)

        # Write standard train / val / test splits
        for split_name, recs in splits.items():
            path = subset_dir / f"NACC_conversationsQAs_balanced_{split_name}.json"
            write_json(path, recs)
            print(f"  Wrote {len(recs):>6} records → {path}")

        # Optionally write class-balanced eval splits
        if args.balanced_eval:
            for split_name in ("val", "test"):
                balanced = make_balanced_split(
                    splits[split_name], min_per_class=args.min_per_class, seed=args.seed,
                )
                path = subset_dir / f"NACC_conversationsQAs_{split_name}_balanced_eval.json"
                write_json(path, balanced)
                print(f"  Wrote {len(balanced):>6} records → {path}  (balanced)")

        print()


if __name__ == "__main__":
    main()