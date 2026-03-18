# coding=utf-8
"""
Question-type-aware evaluation utilities for NACC QA.

Maps question types to evaluation families, normalises answers by family,
and provides helper functions for computing per-option classification metrics.
"""

import re
import numpy as np

# ── Question type → evaluation family ────────────────────────────────────────

QUESTION_TYPE_FAMILIES = {
    0:  "letter_choice",    # Original MCQ (A/B/C)
    1:  "open_ended",       # Factual QA
    2:  "yes_no",           # Yes/No QA
    3:  "letter_choice",    # Multiple Choice QA
    4:  "classification",   # Classification
    5:  "true_false",       # True/False
    6:  "open_ended",       # Extraction
    7:  "yes_no",           # Opposite Statement (Contradiction)
    8:  "open_ended",       # Fill-in-the-Blank
    9:  "open_ended",       # Cloze (Masked Word)
    10: "open_ended",       # Sentence Completion
    11: "letter_choice",    # Minimal Pair Discrimination
    12: "letter_choice",    # Choice Verification
}

_NAME_TO_FAMILY = {
    "Multiple Choice QA":               "letter_choice",
    "Minimal Pair Discrimination":      "letter_choice",
    "Choice Verification":              "letter_choice",
    "True/False":                       "true_false",
    "Opposite Statement (Contradiction)": "yes_no",
    "Yes/No QA":                        "yes_no",
    "Classification":                   "classification",
    "Factual QA":                       "open_ended",
    "Extraction":                       "open_ended",
    "Fill-in-the-Blank":                "open_ended",
    "Cloze (Masked Word)":              "open_ended",
    "Sentence Completion":              "open_ended",
}


def qa_family(question_type):
    """Map a question type (int ID or string name) to its evaluation family."""
    if question_type is None:
        return "letter_choice"
    if isinstance(question_type, (int, float)):
        return QUESTION_TYPE_FAMILIES.get(int(question_type), "letter_choice")
    return _NAME_TO_FAMILY.get(str(question_type), "letter_choice")


# ── Answer normalisation ─────────────────────────────────────────────────────

def norm_by_family(answer, family):
    """Normalise an answer string for comparison according to its evaluation family."""
    if answer is None:
        return ""
    answer = str(answer).strip()

    if family == "letter_choice":
        m = re.match(r'^\s*\(?([A-Da-d])\)?', answer)
        return m.group(1).upper() if m else answer.upper().strip()

    if family == "true_false":
        low = answer.lower().strip().rstrip(".")
        if low in ("true", "t"):
            return "True"
        if low in ("false", "f"):
            return "False"
        return answer.strip()

    if family == "yes_no":
        low = answer.lower().strip().rstrip(".")
        if low in ("yes", "y"):
            return "Yes"
        if low in ("no", "n"):
            return "No"
        return answer.strip()

    if family == "classification":
        return answer.lower().strip().rstrip(".")

    # open_ended
    return answer.strip()


# ── Text post-processing ─────────────────────────────────────────────────────

def cut_report(text):
    """Truncate text at the first known stop marker."""
    if not text:
        return text
    for marker in ("<|im_end|>", "<|endoftext|>", "</s>", "[/INST]"):
        idx = text.find(marker)
        if idx >= 0:
            text = text[:idx]
    return text.strip()


def _to_numpy_2d(arr, pad_id=0, is_logits=False):
    """Convert predictions / labels to a 2-D numpy array."""
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    arr = np.array(arr)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if is_logits and arr.ndim == 3:
        arr = arr.argmax(axis=-1)
    return arr


# ── Per-option classification metrics ─────────────────────────────────────────

def classification_metrics_per_option(pred_norm_list, ref_norm_list):
    """
    Compute per-option precision / recall / F1 and macro averages for
    single-label predictions (e.g. A / B / C).

    Returns:
        (option_wise, macro_overall)
        option_wise : {option: {"precision", "recall", "f1", "support"}}
        macro_overall : {"macro_precision", "macro_recall", "macro_f1"}
    """
    pairs = list(zip(pred_norm_list, ref_norm_list))
    options = sorted(set(p for p, _ in pairs) | set(r for _, r in pairs))

    option_wise = {}
    precs, recs, f1s = [], [], []

    for c in options:
        tp = sum(1 for p, r in pairs if p == c and r == c)
        fp = sum(1 for p, r in pairs if p == c and r != c)
        fn = sum(1 for p, r in pairs if p != c and r == c)
        support = sum(1 for _, r in pairs if r == c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        option_wise[c] = {
            "precision": prec, "recall": rec, "f1": f1, "support": int(support),
        }
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    n = len(options)
    macro_overall = {
        "macro_precision": float(np.mean(precs)) if n else 0.0,
        "macro_recall":    float(np.mean(recs))  if n else 0.0,
        "macro_f1":        float(np.mean(f1s))   if n else 0.0,
    }
    return option_wise, macro_overall
