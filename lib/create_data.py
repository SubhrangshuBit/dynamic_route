import json
import argparse
from pathlib import Path
from collections import Counter
from typing import Dict, List, Set, Tuple, Optional, Iterable
from sklearn.model_selection import train_test_split


# Mapping from subset name to the NACC imaging variables it should include
SUBSET_DEFS: Dict[str, List[str]] = {
    "Hemorrhage":                ["IMAGMICH", "IMAGMACH"],
    "TemporalAtrophy":           ["HIPPATR"],
    "FrontalAtrophy":            ["MRFTLD"],
    "Infarcts":                  ["CVDIMAG1", "CVDIMAG2", "IMAGLAC", "INFNETW"],
    "Stroke":                    ["STKIMAG"],
    "WhiteMatterHyperintensity": ["INFWMH", "IMAGEWMH"],
}


# =============================================================================
# IO
# =============================================================================

def load_records(json_path: Path) -> List[Dict]:
    """Load exploded NACC QA records from a JSON list file."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {json_path}, got {type(data)}")
    return data


def write_json(path: Path, obj) -> None:
    """Write JSON with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_qa(rec: Dict) -> Dict:
    """Return the (single) QA dict for an exploded record."""
    qa_list = rec.get("QAs", []) or []
    if not qa_list:
        return {}
    return qa_list[0] or {}


def get_pid(rec: Dict) -> str:
    """Return patient/group ID used for leakage-safe splitting."""
    return str(rec.get("ID", ""))


# =============================================================================
# Normalisation (for stratification and diagnostics)
# =============================================================================

def answer_family(qtype_id: Optional[int]) -> str:
    """Map Question Type ID to a coarse answer family."""
    if qtype_id is None:
        return "letter_choice"
    qid = int(qtype_id)
    if qid in (0, 3, 11, 12):
        return "letter_choice"
    if qid in (2, 7):
        return "yes_no"
    if qid == 5:
        return "true_false"
    if qid == 4:
        return "classification"
    return "open_ended"


def normalize_label(answer: Optional[str], answer_text: Optional[str], family: str) -> str:
    """Normalise an answer into a small set of labels (A/B/C/D, Yes/No, etc.)."""
    raw = answer_text if answer_text not in (None, "") else answer
    raw = "" if raw is None else str(raw).strip()

    if family == "letter_choice":
        s = raw[:1].upper()
        return s if s in ("A", "B", "C", "D") else "unknown"

    if family == "yes_no":
        low = raw.lower().rstrip(".")
        if low in ("yes", "no"):
            return "Yes" if low == "yes" else "No"
        if raw.upper() == "A":
            return "Yes"
        if raw.upper() == "B":
            return "No"
        return "unknown"

    if family == "true_false":
        low = raw.lower().rstrip(".")
        if low in ("true", "false"):
            return "True" if low == "true" else "False"
        return "unknown"

    # classification / open_ended: keep text-ish label, but avoid empty
    out = raw.lower().rstrip(".")
    return out if out else "unknown"


def patient_strat_key(records: Iterable[Dict], pid: str) -> str:
    """Build a per-patient stratification key for group splitting."""
    qtype_counts = Counter()
    label_counts = Counter()
    for rec in records:
        qa = get_qa(rec)
        qtype_id = qa.get("Question Type ID")
        qtype_id = int(qtype_id) if qtype_id is not None else None
        fam = answer_family(qtype_id)
        lab = normalize_label(qa.get("Answer"), qa.get("Answer Text"), fam)
        if qtype_id is not None:
            qtype_counts[qtype_id] += 1
        if lab:
            label_counts[lab] += 1
    dom_qtype = max(qtype_counts, key=qtype_counts.get) if qtype_counts else -1
    dom_label = max(label_counts, key=label_counts.get) if label_counts else "unknown"
    return f"qt={dom_qtype}|lab={dom_label}"


def global_patient_split_train_val_test(
    records: List[Dict],
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Leakage-safe patient-level split into train/val/test (stratified)."""
    by_pid: Dict[str, List[Dict]] = {}
    for rec in records:
        by_pid.setdefault(get_pid(rec), []).append(rec)
    pids = list(by_pid.keys())
    strat = [patient_strat_key(by_pid[pid], pid) for pid in pids]

    # First split off test
    trainval_ids, test_ids = train_test_split(
        pids,
        test_size=test_frac,
        random_state=seed,
        stratify=strat,
    )

    # Now split train/val from the remaining pool.
    # val_frac is defined relative to the full dataset, so convert to fraction of trainval.
    if val_frac <= 0:
        return set(trainval_ids), set(), set(test_ids)

    val_frac_of_trainval = val_frac / (1.0 - test_frac)
    trainval_ids = list(trainval_ids)
    strat_trainval = [patient_strat_key(by_pid[pid], pid) for pid in trainval_ids]
    train_ids, val_ids = train_test_split(
        trainval_ids,
        test_size=val_frac_of_trainval,
        random_state=seed,
        stratify=strat_trainval,
    )
    return set(train_ids), set(val_ids), set(test_ids)


# =============================================================================
# Filtering and splitting
# =============================================================================

def select_subset_records(records: List[Dict], variables: List[str]) -> List[Dict]:
    """Filter records to the requested Source Variables."""
    var_set = set(variables)
    return [
        rec for rec in records
        if (rec.get("QAs") or [{}])[0].get("Source Variable") in var_set
    ]


def apply_global_split(
    subset_records: List[Dict],
    train_ids: Set[str],
    val_ids: Set[str],
    test_ids: Set[str],
) -> Dict[str, List[Dict]]:
    """Partition records into train/val/test using precomputed patient ID sets."""
    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for rec in subset_records:
        pid = get_pid(rec)
        if pid in train_ids:
            splits["train"].append(rec)
        elif pid in val_ids:
            splits["val"].append(rec)
        elif pid in test_ids:
            splits["test"].append(rec)
    return splits


# =============================================================================
# Diagnostics and balanced eval sets
# =============================================================================

def validate_and_print(split_records: Dict[str, List[Dict]], subset_name: str) -> None:
    """Assert no patient overlap and print per-split balance summaries."""
    id_sets = {name: {get_pid(rec) for rec in recs} for name, recs in split_records.items()}

    splits = list(id_sets.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            overlap = id_sets[a] & id_sets[b]
            if overlap:
                raise ValueError(f"[{subset_name}] ID overlap between {a} and {b}: {overlap}")

    def _format_counter(c: Counter, *, max_items: int = 12) -> str:
        """Compact Counter formatter."""
        if not c:
            return "{}"
        items = sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0])))
        if len(items) > max_items:
            shown = items[:max_items]
            rest = sum(v for _, v in items[max_items:])
            shown.append(("…", rest))
            items = shown
        return "{" + ", ".join(f"{k}:{v}" for k, v in items) + "}"

    def _per_qtype_label_table(recs: List[Dict]) -> Dict[int, Counter]:
        """Return {qtype_id: Counter(label->count)} with family-normalised labels."""
        out: Dict[int, Counter] = {}
        for rec in recs:
            qa = get_qa(rec)
            qtype_id = qa.get("Question Type ID")
            if qtype_id is None:
                continue
            qtype_id = int(qtype_id)
            fam = answer_family(qtype_id)
            lab = normalize_label(qa.get("Answer"), qa.get("Answer Text"), fam)
            out.setdefault(qtype_id, Counter())[lab] += 1
        return out

    print(f"[{subset_name}]")
    for split_name, recs in split_records.items():
        answer_counter: Counter = Counter()
        qtype_counter: Counter = Counter()
        label_counter: Counter = Counter()
        for rec in recs:
            qa = get_qa(rec)
            ans = qa.get("Answer")
            ans_text = qa.get("Answer Text")
            qtype_id = qa.get("Question Type ID")
            qtype_id = int(qtype_id) if qtype_id is not None else None
            if ans is not None:
                answer_counter[str(ans)] += 1
            if qtype_id is not None:
                qtype_counter[str(qtype_id)] += 1
            fam = answer_family(qtype_id)
            lab = normalize_label(str(ans) if ans is not None else None, ans_text, fam)
            if lab:
                label_counter[lab] += 1

        total = sum(answer_counter.values()) or 1
        answer_pcts = {k: f"{v / total:.1%}" for k, v in sorted(answer_counter.items())}
        print(
            f"  [{split_name}] IDs={len(id_sets[split_name])}  "
            f"records={len(recs)}  answers={dict(answer_counter)}  pct={answer_pcts}  "
            f"qtypes={dict(qtype_counter)}  labels={dict(label_counter)}"
        )

        # Per-question-type label balance table (compact)
        qtype_to_labels = _per_qtype_label_table(recs)
        if qtype_to_labels:
            print(f"    [{split_name}] per-qtype label distribution (normalised):")
            for qid in sorted(qtype_to_labels.keys()):
                c = qtype_to_labels[qid]
                n = sum(c.values())
                print(f"      qtype={qid:>2d}  n={n:<6d}  labels={_format_counter(c)}")


def make_balanced_eval_split(
    split_records: Dict[str, List[Dict]],
    *,
    split_name: str,
    min_per_class: int = 50,
    seed: int = 42,
) -> List[Dict]:
    """Downsample within a split to balance per (qtype_id, normalised label)."""
    import random
    rng = random.Random(seed)
    recs = list(split_records.get(split_name, []))

    # bucket -> list[record]
    buckets: Dict[Tuple[int, str], List[Dict]] = {}
    for rec in recs:
        qa = get_qa(rec)
        qtype_id = qa.get("Question Type ID")
        if qtype_id is None:
            continue
        qtype_id = int(qtype_id)
        fam = answer_family(qtype_id)
        label = normalize_label(qa.get("Answer"), qa.get("Answer Text"), fam)
        buckets.setdefault((qtype_id, label), []).append(rec)

    # For each qtype, find per-label counts and cap each label to target_n.
    by_qtype: Dict[int, Dict[str, List[Dict]]] = {}
    for (qid, lab), items in buckets.items():
        by_qtype.setdefault(qid, {})[lab] = items

    selected: List[Dict] = []
    for qid, lab_map in sorted(by_qtype.items()):
        counts = {lab: len(items) for lab, items in lab_map.items()}
        if not counts:
            continue
        # target: at least min_per_class, but cannot exceed smallest available label count
        target = min(max(min_per_class, 1), min(counts.values()))
        for lab, items in sorted(lab_map.items()):
            items = list(items)
            rng.shuffle(items)
            selected.extend(items[:target])

    rng.shuffle(selected)
    return selected


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Split pre-exploded NACC QA JSON into per-subset train/val/test files. "
                    "Global patient-level (group) split prevents cross-subset data leakage. "
                    "Stratification uses dominant (question type, normalised answer) per patient. "
                    "Optional balanced val/test sets downsample within each question type."
    )
    parser.add_argument(
        "--input", type=str,
        default="dataset/naccqa/NACC_conversationsQAs_exploded.json",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="dataset/naccqa",
    )
    parser.add_argument("--test_frac", type=float, default=0.2)
    parser.add_argument("--val_frac",  type=float, default=0.0)
    parser.add_argument("--seed",      type=int,   default=42)
    parser.add_argument(
        "--balanced_eval",
        action="store_true",
        help="If set, also write downsampled balanced val/test splits per subset.",
    )
    parser.add_argument(
        "--min_per_class",
        type=int,
        default=50,
        help="Target minimum samples per (question type, label) in balanced eval splits (capped by availability).",
    )
    args = parser.parse_args()

    records = load_records(Path(args.input))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Single global patient-level split computed once over the full dataset.
    # This prevents cross-subset leakage: a patient appearing in multiple subsets
    # always lands in the same partition.
    train_ids, val_ids, test_ids = global_patient_split_train_val_test(
        records,
        test_frac=args.test_frac,
        val_frac=args.val_frac,
        seed=args.seed,
    )
    print(
        f"Global split: {len(train_ids)} train IDs / {len(val_ids)} val IDs / {len(test_ids)} test IDs\n"
    )

    for subset_name, variables in SUBSET_DEFS.items():
        print(f"=== {subset_name} ({variables}) ===")

        subset_records = select_subset_records(records, variables)
        if not subset_records:
            print("  No records found; skipping.\n")
            continue

        split_records = apply_global_split(subset_records, train_ids, val_ids, test_ids)
        validate_and_print(split_records, subset_name)

        subset_dir = output_dir / subset_name
        subset_dir.mkdir(parents=True, exist_ok=True)

        for split_name, recs in split_records.items():
            out_path = subset_dir / f"NACC_conversationsQAs_exploded_{split_name}.json"
            write_json(out_path, recs)
            print(f"  Wrote {len(recs)} records → {out_path}")

        if args.balanced_eval:
            balanced_val = make_balanced_eval_split(
                split_records,
                split_name="val",
                min_per_class=args.min_per_class,
                seed=args.seed,
            )
            balanced_test = make_balanced_eval_split(
                split_records,
                split_name="test",
                min_per_class=args.min_per_class,
                seed=args.seed,
            )
            out_val = subset_dir / "NACC_conversationsQAs_exploded_val_balanced.json"
            out_test = subset_dir / "NACC_conversationsQAs_exploded_test_balanced.json"
            write_json(out_val, balanced_val)
            write_json(out_test, balanced_test)
            print(f"  Wrote {len(balanced_val)} records → {out_val}  (balanced eval)")
            print(f"  Wrote {len(balanced_test)} records → {out_test}  (balanced eval)")

            print("  Balanced-eval diagnostics:")
            validate_and_print(
                {"val_balanced": balanced_val, "test_balanced": balanced_test},
                subset_name + " (balanced)",
            )

        print()


if __name__ == "__main__":
    main()