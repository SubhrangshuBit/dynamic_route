#!/usr/bin/env python
# coding=utf-8
"""
Gradient Health QA dataset builder.

Loads the GH conversations+QAs JSON, matches each QA's report sentence to a
canonical radiological finding via longest-first keyword matching, and writes
an exploded JSON (one record per QA) in the same format consumed by
``RadiologyDataset`` and the rest of the NACC QA pipeline.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from utils.utils import load_config

config = load_config("configs/gh.yaml")
RADIOLOGICAL_FINDINGS = [label for sublist in config.get("labels").values() for label in sublist]

# ============================================================================
# Constants — canonical radiological findings for keyword matching
# ============================================================================
LABEL_TO_CATEGORY: Dict[str, str] = {
    label: category
    for category, labels in config.get("labels").items()
    for label in labels
}

FINDINGS_SORTED = sorted(set(RADIOLOGICAL_FINDINGS), key=len, reverse=True)
FINDING_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    (f, re.compile(re.escape(f), re.IGNORECASE)) for f in FINDINGS_SORTED
]


# ============================================================================
# IO helpers
# ============================================================================

def load_gh_json(path: Path) -> List[Dict]:
    """Load the raw GH conversations+QAs JSON list."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data)}")
    return data


def write_json(path: Path, obj) -> None:
    """Write JSON with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ============================================================================
# Finding matching
# ============================================================================

def match_finding(text: str) -> Tuple[Optional[str], List[str]]:
    """
    Match *text* against ``RADIOLOGICAL_FINDINGS`` using longest-first
    case-insensitive keyword matching.

    Returns:
        (best_finding, all_matches)  where *best_finding* is the longest
        matching term (or ``None``), and *all_matches* is every term that
        matched (longest first).
    """
    matches = [f for f, pat in FINDING_PATTERNS if pat.search(text)]
    if not matches:
        return None, []
    return matches[0], matches


# ============================================================================
# Record building
# ============================================================================

def _extract_clinical_context(conversations: List[Dict]) -> str:
    """Return the human turn's value from a conversations list."""
    for turn in conversations:
        if turn.get("from") == "human":
            return turn.get("value", "")
    return ""


def _extract_report(conversations: List[Dict]) -> str:
    """Return the GPT turn's value (radiology report) from conversations."""
    for turn in conversations:
        if turn.get("from") == "gpt":
            return turn.get("value", "")
    return ""


def explode_record(rec: Dict) -> List[Dict]:
    """
    Explode a single GH record (which may contain multiple QAs) into one
    output record per QA, each in the canonical pipeline format.

    The ``Finding`` field is populated by keyword-matching the report sentence.
    """
    base_id = rec.get("ID", "")
    images = rec.get("3Dimage", [])
    conversations = rec.get("conversations", [])
    modality_map = rec.get("modality_map", {})

    out: List[Dict] = []
    for qa in rec.get("QAs", []):
        report_sentence = qa.get("Report Sentence", "") or ""
        best_finding, all_matches = match_finding(report_sentence)

        # Only keep QAs whose report sentence matches one of our keywords.
        if best_finding is None:
            continue

        finding_category = LABEL_TO_CATEGORY.get(best_finding, "unknown")

        qa_entry = {
            "Report Sentence":    report_sentence,
            "Source Section":     qa.get("Source Section", ""),
            "Finding":            best_finding,
            "Finding Category":   finding_category,
            "All Matched Findings": all_matches,
            "Question Type ID":   qa.get("Question Type ID"),
            "Question Type":      qa.get("Question Type", ""),
            "Question":           qa.get("Question", ""),
            "Answer":             qa.get("Answer", ""),
            "Number of Attempts": qa.get("Number of Attempts"),
        }

        out.append({
            "ID":            base_id,
            "3Dimage":       images,
            "conversations": conversations,
            "modality_map":  modality_map,
            "QAs":           [qa_entry],
        })
    return out


def load_and_process(input_path: Path) -> List[Dict]:
    """
    Load the GH JSON, explode to one-record-per-QA, and attach matched
    findings. Returns the full list of exploded records.
    """
    raw = load_gh_json(input_path)
    records: List[Dict] = []
    for rec in raw:
        records.extend(explode_record(rec))
    return records


# ============================================================================
# Diagnostics
# ============================================================================

def print_summary(records: List[Dict]) -> None:
    """Print distribution diagnostics mirroring ``create_data.validate_and_print``."""
    unique_ids = len({r["ID"] for r in records})
    total = len(records)

    finding_ctr: Counter = Counter()
    finding_category_ctr: Counter = Counter()
    qtype_ctr: Counter = Counter()
    answer_ctr: Counter = Counter()
    section_ctr: Counter = Counter()
    matched = 0
    unmatched = 0

    for rec in records:
        qa = rec["QAs"][0] if rec.get("QAs") else {}
        finding = qa.get("Finding")
        if finding:
            finding_ctr[finding] += 1
            finding_category_ctr[qa.get("Finding Category", "")] += 1
            matched += 1
        else:
            unmatched += 1
        qtype_ctr[qa.get("Question Type", "")] += 1
        answer_ctr[str(qa.get("Answer", ""))[:40]] += 1
        section_ctr[qa.get("Source Section", "")] += 1

    sep = "-" * 80
    print(sep)
    print(f"Unique IDs:          {unique_ids}")
    print(f"Total QA records:    {total}")
    print(sep)
    print(f"Finding matched:     {matched} ({matched / total:.1%})")
    print(f"Finding unmatched:   {unmatched} ({unmatched / total:.1%})")
    print(sep)

    print("\nFinding category distribution:")
    for k, v in finding_category_ctr.most_common():
        print(f"  {k:>40s}: {v}")

    print("\nQuestion Type distribution:")
    for k, v in qtype_ctr.most_common():
        print(f"  {k:>40s}: {v}")

    print("\nSource Section distribution:")
    for k, v in section_ctr.most_common():
        print(f"  {k:>20s}: {v}")

    print(f"\nTop 20 matched findings:")
    for k, v in finding_ctr.most_common(20):
        print(f"  {k:>50s}: {v}")

    print(f"\nAnswer distribution (top 20):")
    for k, v in answer_ctr.most_common(20):
        print(f"  {k:>40s}: {v}")
    print(sep)


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build an exploded Gradient Health QA JSON (one record per QA) "
            "with radiological finding matching. Output matches the format "
            "consumed by RadiologyDataset and the NACC QA evaluation pipeline."
        ),
    )
    parser.add_argument(
        "--input", type=str,
        default=config.get("train_path"),
        help="Path to raw GH conversations+QAs JSON.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSON path. Defaults to <input_stem>_exploded.json next to input.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if args.output is None:
        output_path = input_path.with_name(f"{input_path.stem}_exploded.json")
    else:
        output_path = Path(args.output)

    print(f"Finding patterns: {len(FINDINGS_SORTED)} unique terms "
          f"(longest={len(FINDINGS_SORTED[0])} chars, "
          f"shortest={len(FINDINGS_SORTED[-1])} chars)")

    records = load_and_process(input_path)
    print_summary(records)

    write_json(output_path, records)
    print(f"\nWrote {len(records)} records -> {output_path}")


if __name__ == "__main__":
    main()
