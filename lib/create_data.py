import json
import argparse
import pandas as pd
from pathlib import Path
from collections import Counter
from typing import Dict, List, Set, Tuple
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


def load_nacc_qas(json_path: Path) -> List[Dict]:
    """Load the pre-exploded NACC QA JSON (one record per patient-QA pair)."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {json_path}, got {type(data)}")
    return data

def summarize_per_id(records: List[Dict]) -> pd.DataFrame:
    """
    Build a per-ID summary with QA counts and question-type counts.

    Each record in `records` already corresponds to a unique ID.
    """
    rows = []
    for rec in records:
        rec_id = rec.get("ID")
        qas = rec.get("QAs", []) or []

        n_qas = len(qas)
        source_variable_counts = Counter()
        qtype_counts = Counter()
        answer_counts = Counter()
        option_counts = Counter()
        modality_counts = Counter()

        for qa in qas:
            source_variable = qa.get("Source Variable")
            if source_variable is not None:
                source_variable_counts[source_variable] += 1
            
            qtype_id = qa.get("Question Type ID")
            if qtype_id is not None:
                qtype_counts[int(qtype_id)] += 1
            
            option = qa.get("Answer")
            if option is not None:
                option_counts[str(option)] += 1
            
            answer = qa.get("Answer Text")
            if answer is not None:
                if answer in ["Unknown, no relevant imaging data available", "Subject did not have a previous symptomatic stroke"]:
                    answer = "UNKNOWN"
                answer_counts[str(answer)] += 1
        
        # Count modalities
        for modality in rec.get("modality_map", {}).values():
            modality_counts[modality] += 1

        rows.append(
            {
                "ID": rec_id,
                "n_qas": n_qas,
                "qtype_counts": dict(qtype_counts),
                "source_variable_counts": dict(source_variable_counts),
                "answer_counts": dict(answer_counts),
                "option_counts": dict(option_counts),
                "modality_counts": dict(modality_counts),
            }
        )

    df = pd.DataFrame(rows)
    return df

def global_patient_split(
    records: List[Dict],
    test_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[Set[str], Set[str]]:
    """
    Split ALL unique patient IDs once, stratified by dominant answer option.

    Stratification ensures that the answer distribution (A/B/C) is similar
    in both train and test splits. The split is computed globally — not per
    subset — so a patient appearing in multiple subsets always lands in the
    same partition, preventing cross-subset data leakage.

    Dominant answer per patient: the most frequent answer across all their
    QA records. This is the stratification key passed to train_test_split.
    """
    # Aggregate answer counts per patient across all their QA records
    patient_answers: Dict[str, Counter] = {}
    for rec in records:
        pid = rec["ID"]
        ans = rec.get("QAs", [{}])[0].get("Answer") if rec.get("QAs") else None
        if ans is not None:
            patient_answers.setdefault(pid, Counter())[str(ans)] += 1

    unique_ids = list(patient_answers.keys())

    # Dominant answer = most frequent answer for this patient across all QAs
    dominant = [
        max(patient_answers[pid], key=patient_answers[pid].get)
        for pid in unique_ids
    ]

    train_ids, test_ids = train_test_split(
        unique_ids,
        test_size=test_frac,
        random_state=seed,
        stratify=dominant,      # preserves answer distribution across splits
    )
    return set(train_ids), set(test_ids)


def select_subset_records(records: List[Dict], variables: List[str]) -> List[Dict]:
    """
    Filter to records whose QA Source Variable belongs to this subset.
    Input is already exploded so each record has exactly one QA.
    """
    var_set = set(variables)
    return [
        rec for rec in records
        if (rec.get("QAs") or [{}])[0].get("Source Variable") in var_set
    ]


def apply_global_split(
    subset_records: List[Dict],
    train_ids: Set[str],
    test_ids: Set[str],
) -> Dict[str, List[Dict]]:
    """
    Partition subset records into train/test using the pre-computed global
    patient ID sets. Records with an ID in neither set are silently skipped.
    """
    splits: Dict[str, List[Dict]] = {"train": [], "test": []}
    for rec in subset_records:
        rid = rec["ID"]
        if rid in train_ids:
            splits["train"].append(rec)
        elif rid in test_ids:
            splits["test"].append(rec)
    return splits


def validate_and_print(split_records: Dict[str, List[Dict]], subset_name: str) -> None:
    """Assert no patient ID overlap and print answer distribution diagnostics."""
    id_sets = {name: {rec["ID"] for rec in recs} for name, recs in split_records.items()}

    overlap = id_sets["train"] & id_sets["test"]
    if overlap:
        raise ValueError(f"[{subset_name}] ID overlap between train and test: {overlap}")

    for split_name, recs in split_records.items():
        answer_counter: Counter = Counter()
        for rec in recs:
            ans = (rec.get("QAs") or [{}])[0].get("Answer")
            if ans is not None:
                answer_counter[str(ans)] += 1

        total = sum(answer_counter.values()) or 1
        answer_pcts = {k: f"{v / total:.1%}" for k, v in sorted(answer_counter.items())}
        print(f"  [{split_name}] IDs={len(id_sets[split_name])}  "
              f"records={len(recs)}  answers={dict(answer_counter)}  pct={answer_pcts}")


def main():
    parser = argparse.ArgumentParser(
        description="Split pre-exploded NACC QA JSON into per-subset train/test files. "
                    "Global patient-level split prevents cross-subset data leakage. "
                    "Stratification by dominant answer preserves class distribution."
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
    parser.add_argument("--seed",      type=int,   default=42)
    args = parser.parse_args()

    records    = load_nacc_qas(Path(args.input))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Single global split stratified by dominant answer per patient.
    # Computed once over the full dataset so every subset uses the same
    # train/test partition — no patient ever appears in different splits
    # across different clinical subsets.
    train_ids, test_ids = global_patient_split(records, args.test_frac, args.seed)
    print(f"Global split: {len(train_ids)} train IDs / {len(test_ids)} test IDs\n")

    for subset_name, variables in SUBSET_DEFS.items():
        print(f"=== {subset_name} ({variables}) ===")

        subset_records = select_subset_records(records, variables)
        if not subset_records:
            print("  No records found; skipping.\n")
            continue

        split_records = apply_global_split(subset_records, train_ids, test_ids)
        validate_and_print(split_records, subset_name)

        subset_dir = output_dir / subset_name
        subset_dir.mkdir(parents=True, exist_ok=True)

        for split_name, recs in split_records.items():
            out_path = subset_dir / f"NACC_conversationsQAs_exploded_balanced_{split_name}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(recs, f, ensure_ascii=False, indent=2)
            print(f"  Wrote {len(recs)} records → {out_path}")

        print()


if __name__ == "__main__":
    main()