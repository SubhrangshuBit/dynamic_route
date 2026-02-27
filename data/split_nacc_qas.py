import argparse
import json
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# Mapping from subset name to the NACC imaging variables it should include
SUBSET_DEFS: Dict[str, List[str]] = {
    "Hemorrhage": ["IMAGMICH", "IMAGMACH"],
    "TemporalAtrophy": ["HIPPATR"],
    "FrontalAtrophy": ["MRFTLD"],
    "Infarcts": ["CVDIMAG1", "CVDIMAG2", "IMAGLAC", "INFNETW"],
    "Stroke": ["STKIMAG"],
    "OTHERS": ["INFWMH"],
}


def load_nacc_qas(json_path: Path) -> List[Dict]:
    """Load NACC conversations + QAs JSON."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of records in {json_path}, got {type(data)}")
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
        modality_counts = Counter()

        for qa in qas:
            source_variable = qa.get("Source Variable")
            if source_variable is not None:
                source_variable_counts[source_variable] += 1
            
            qtype_id = qa.get("Question Type ID")
            if qtype_id is not None:
                qtype_counts[int(qtype_id)] += 1
            
            ans = qa.get("Answer")
            if ans is not None:
                answer_counts[str(ans)] += 1
        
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
                "modality_counts": dict(modality_counts),
            }
        )

    df = pd.DataFrame(rows)
    return df

def compute_strata(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive stratification labels per ID based on the dominant answer option.

    For each ID the most frequent answer label (e.g. "A", "B", "C") across
    all its QAs is used as the stratum, so train/test splits preserve the
    global answer-option distribution.
    """
    dominant_answers: List[str] = []

    for _, row in df.iterrows():
        ans_counts: Dict[str, int] = dict(sorted(row.get("answer_counts", {}).items()))
        if ans_counts:
            dominant = max(ans_counts, key=ans_counts.get)
        else:
            dominant = "NONE"
        dominant_answers.append(dominant)

    df = df.copy()
    df["dominant_answer"] = dominant_answers
    df["stratum"] = df["dominant_answer"].astype(str)
    return df


def stratified_split_ids(
    df: pd.DataFrame,
    train_frac: float = 0.8,
    test_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform stratified train/test splitting on IDs based on the `stratum` column.

    Returns:
        train_ids, test_ids
    """
    assert abs(train_frac + test_frac - 1.0) < 1e-6, "Fractions must sum to 1."

    ids = df["ID"].values
    strata = df["stratum"].values
    stratify = strata if len(np.unique(strata)) > 1 else None

    train_ids, test_ids = train_test_split(
        ids,
        test_size=test_frac,
        random_state=seed,
        stratify=stratify,
    )

    return np.array(train_ids), np.array(test_ids)


def materialize_splits(
    records: List[Dict],
    train_ids: np.ndarray,
    test_ids: np.ndarray,
) -> Dict[str, List[Dict]]:
    """Map ID sets back to record lists for each split."""
    id_to_rec: Dict[str, Dict] = {}
    for rec in records:
        rid = rec.get("ID")
        if rid in id_to_rec:
            raise ValueError(f"Duplicate ID found in records: {rid}")
        id_to_rec[rid] = rec

    split_map = {"train": [], "test": []}
    for rid in train_ids:
        split_map["train"].append(id_to_rec[str(rid)])
    for rid in test_ids:
        split_map["test"].append(id_to_rec[str(rid)])

    return split_map


def validate_splits(
    split_records: Dict[str, List[Dict]],
) -> None:
    """Print basic diagnostics to verify splits."""
    id_sets = {name: {rec["ID"] for rec in recs} for name, recs in split_records.items()}

    # Check for overlaps
    overlap_train_test = id_sets["train"] & id_sets["test"]
    if overlap_train_test:
        raise ValueError("ID overlap detected between train and test.")

    # Summaries
    for split_name, recs in split_records.items():
        n_ids = len(id_sets[split_name])
        n_qas = sum(len(rec.get("QAs", []) or []) for rec in recs)

        qtype_counter = Counter()
        answer_counter = Counter()
        for rec in recs:
            for qa in rec.get("QAs", []) or []:
                qtype_id = qa.get("Question Type ID")
                if qtype_id is not None:
                    qtype_counter[int(qtype_id)] += 1
                ans = qa.get("Answer")
                if ans is not None:
                    answer_counter[str(ans)] += 1

        total_ans = sum(answer_counter.values()) or 1
        answer_pcts = {k: f"{v / total_ans:.1%}" for k, v in sorted(answer_counter.items())}

        print(f"Split: {split_name}")
        print(f"  # IDs:  {n_ids}")
        print(f"  # QAs:  {n_qas}")
        print(f"  Question Type ID distribution: {dict(qtype_counter)}")
        print(f"  Answer option distribution:     {dict(answer_counter)}")
        print(f"  Answer option %:                {answer_pcts}")
        print()


def explode_qas(records: List[Dict]) -> List[Dict]:
    """
    Explode records so each (ID, QA) pair becomes its own record.

    Every field except ``QAs`` is copied as-is; ``QAs`` becomes a
    single-element list ``[qa]`` so downstream code that expects the
    original schema keeps working.
    """
    rows: List[Dict] = []
    for item in records:
        base = {k: v for k, v in item.items() if k != "QAs"}
        for qa in item.get("QAs", []):
            rows.append({**base, "QAs": [qa]})
    return rows


def select_subset_records(records: List[Dict], variables: List[str]) -> List[Dict]:
    """
    Select records that have at least one QA whose 'Source Variable'
    is in the provided `variables` list, and keep ONLY those QAs for
    the subset in the output records.
    """
    var_set = set(variables)
    subset: List[Dict] = []

    for rec in records:
        qas = rec.get("QAs", []) or []
        # Keep only QAs whose Source Variable is in this subset
        filtered_qas = [qa for qa in qas if qa.get("Source Variable") in var_set]
        if not filtered_qas:
            continue

        # Shallow copy the record and replace QAs with the filtered list
        new_rec = dict(rec)
        new_rec["QAs"] = filtered_qas
        subset.append(new_rec)

    return subset


def main():
    parser = argparse.ArgumentParser(description="Split NACC VLM QA data into train/val/test by ID.")
    parser.add_argument(
        "--input",
        type=str,
        default="/projectnb/vkolagrp/sbit/dynamic_route/dataset/naccqa/NACC_conversationsQAs.json",
        help="Path to NACC_conversationsQAs.json",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/projectnb/vkolagrp/sbit/dynamic_route/dataset/naccqa",
        help="Directory to write split JSON files to.",
    )
    parser.add_argument("--train_frac", type=float, default=0.8, help="Training fraction.")
    parser.add_argument("--test_frac", type=float, default=0.2, help="Test fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load full dataset
    records = load_nacc_qas(input_path)

    # 2. For each clinical subset, perform an ID-level stratified split
    for subset_name, variables in SUBSET_DEFS.items():
        print(f"\n=== Processing subset: {subset_name} (variables: {variables}) ===")
        subset_records = select_subset_records(records, variables)
        if not subset_records:
            print(f"No records found for subset {subset_name}; skipping.")
            continue

        # Summarize and compute strata within this subset
        summary_df = summarize_per_id(subset_records)
        summary_df = compute_strata(summary_df)

        # Split IDs within the subset
        train_ids, test_ids = stratified_split_ids(
            summary_df,
            train_frac=args.train_frac,
            test_frac=args.test_frac,
            seed=args.seed,
        )

        # Materialize and validate
        split_records = materialize_splits(subset_records, train_ids, test_ids)
        validate_splits(split_records)

        # Explode QAs: one record per (ID, QA) pair
        exploded_splits = {}
        for split_name, recs in split_records.items():
            exploded = explode_qas(recs)
            print(f"  {split_name}: {len(recs)} subjects -> {len(exploded)} exploded QA rows")
            exploded_splits[split_name] = exploded

        # Write JSONs under subset-named directory
        subset_dir = output_dir / subset_name
        subset_dir.mkdir(parents=True, exist_ok=True)
        for split_name, recs in exploded_splits.items():
            out_path = subset_dir / f"NACC_conversationsQAs_{split_name}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(recs, f, ensure_ascii=False, indent=2)
            print(f"Wrote {len(recs)} records to {out_path}")


if __name__ == "__main__":
    main()

