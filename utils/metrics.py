# coding=utf-8
"""Evaluation metrics: question-type-aware accuracy, precision, recall, F1."""

import re
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef

# =============================================================================
# Question type → evaluation family
# =============================================================================

QUESTION_TYPE_FAMILIES = {
    0: "letter_choice",  # Original MCQ (A/B/C)
    1: "open_ended",  # Factual QA
    2: "yes_no",  # Yes/No QA
    3: "letter_choice",  # Multiple Choice QA
    4: "classification",  # Classification
    5: "true_false",  # True/False
    6: "open_ended",  # Extraction
    7: "yes_no",  # Opposite Statement (Contradiction)
    8: "open_ended",  # Fill-in-the-Blank
    9: "open_ended",  # Cloze (Masked Word)
    10: "open_ended",  # Sentence Completion
    11: "letter_choice",  # Minimal Pair Discrimination
    12: "letter_choice",  # Choice Verification
}

_NAME_TO_FAMILY = {
    "Multiple Choice QA": "letter_choice",
    "Minimal Pair Discrimination": "letter_choice",
    "Choice Verification": "letter_choice",
    "True/False": "true_false",
    "Opposite Statement (Contradiction)": "yes_no",
    "Yes/No QA": "yes_no",
    "Classification": "classification",
    "Factual QA": "open_ended",
    "Extraction": "open_ended",
    "Fill-in-the-Blank": "open_ended",
    "Cloze (Masked Word)": "open_ended",
    "Sentence Completion": "open_ended",
}


def qa_family(question_type):
    """Map a question type (int ID or string name) to its evaluation family."""
    if question_type is None:
        return "letter_choice"
    if isinstance(question_type, (int, float)):
        return QUESTION_TYPE_FAMILIES.get(int(question_type), "letter_choice")
    return _NAME_TO_FAMILY.get(str(question_type), "letter_choice")


# =============================================================================
# Answer normalization
# =============================================================================


def norm_by_family(answer, family):
    """Normalize an answer string for comparison by its evaluation family."""
    if answer is None:
        return ""
    answer = str(answer).strip()

    if family == "letter_choice":
        m = re.match(r"^\s*\(?([A-Da-d])\)?", answer)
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

    return answer.strip()  # open_ended


def cut_report(text):
    """Truncate text at the first known stop marker."""
    if not text:
        return text
    for marker in ("<|im_end|>", "<|endoftext|>", "</s>", "[/INST]"):
        idx = text.find(marker)
        if idx >= 0:
            text = text[:idx]
    return text.strip()


# =============================================================================
# Per-option classification metrics
# =============================================================================


def classification_metrics_per_option(pred_norm_list, ref_norm_list):
    """
    Compute per-option precision/recall/F1 and macro averages for single-label predictions.

    Returns:
        option_wise: {option: {"precision", "recall", "f1", "support"}}
        macro_overall: {"macro_precision", "macro_recall", "macro_f1"}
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
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        option_wise[c] = {"precision": prec, "recall": rec, "f1": f1, "support": int(support)}
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    n = len(options)
    macro_overall = {
        "macro_precision": float(np.mean(precs)) if n else 0.0,
        "macro_recall": float(np.mean(recs)) if n else 0.0,
        "macro_f1": float(np.mean(f1s)) if n else 0.0,
    }
    return option_wise, macro_overall


# =============================================================================
# Top-level metric functions
# =============================================================================


def compute_metrics(ground_truths, predictions):
    """Compute accuracy, macro precision/recall/F1."""
    return {
        "accuracy": accuracy_score(ground_truths, predictions),
        "precision": precision_score(ground_truths, predictions, average="macro", zero_division=0),
        "recall": recall_score(ground_truths, predictions, average="macro", zero_division=0),
        "f1": f1_score(ground_truths, predictions, average="macro", zero_division=0),
    }


def compute_clinical_metrics(ground_truths, predictions, answer_texts):
    """
    Compute clinical-label-level accuracy and macro F1 by mapping each QA
    record's formatted-answer outcome back to the underlying binary clinical
    finding (Normal / Abnormal).

    Motivation: for severely imbalanced datasets (e.g. 97% Normal), a model
    that predicts Normal for every patient achieves ~97% formatted-answer
    accuracy while being clinically useless.  This function makes that collapse
    visible by reporting per-class accuracy and the macro F1 over clinical labels.

    Args:
        ground_truths: Gold formatted answers ("Yes", "A", "False", …).
        predictions:   Model predicted answers (same length).
        answer_texts:  Absolute clinical labels per record ("Normal" or "Abnormal"),
                       sourced from path_labels.  "Abnormal" → Abnormal; else → Normal.

    Returns:
        dict with keys:
            normal_accuracy    – fraction of Normal records answered correctly.
            abnormal_accuracy  – fraction of Abnormal records answered correctly.
            balanced_accuracy  – unweighted mean of Normal and Abnormal recall
                                 (= (sensitivity + specificity) / 2).
            n_normal           – total Normal records in the input.
            n_abnormal         – total Abnormal records in the input.
    """
    true_c, pred_c = [], []
    for pred, gt, at in zip(predictions, ground_truths, answer_texts):
        clinical = "Abnormal" if str(at).strip().lower() in ("yes", "abnormal") else "Normal"
        # Infer the model's clinical prediction from whether it got the formatted
        # answer right.  For binary question types (Yes/No, True/False, A/B) this
        # is exact; for 3-option MCQ it is an approximation.
        correct = str(pred).strip() == str(gt).strip()
        inferred = clinical if correct else ("Abnormal" if clinical == "Normal" else "Normal")
        true_c.append(clinical)
        pred_c.append(inferred)

    option_wise, macro = classification_metrics_per_option(pred_c, true_c)
    norm = option_wise.get("Normal", {"recall": 0.0, "f1": 0.0, "support": 0})
    abn = option_wise.get("Abnormal", {"recall": 0.0, "f1": 0.0, "support": 0})
    normal_acc = float(norm["recall"])
    abnormal_acc = float(abn["recall"])
    return {
        "normal_accuracy": normal_acc,
        "abnormal_accuracy": abnormal_acc,
        "balanced_accuracy": (normal_acc + abnormal_acc) / 2.0,
        # Matthews correlation over the binary clinical labels: robust to imbalance
        # and ~0 under majority-class collapse, so it is a safe model-selection metric
        # (unlike accuracy/macro-F1, which reward predicting the majority class).
        "mcc": float(matthews_corrcoef(true_c, pred_c)) if len(set(true_c)) > 1 and len(set(pred_c)) > 1 else 0.0,
        "n_normal": int(norm["support"]),
        "n_abnormal": int(abn["support"]),
    }


def compute_qa_metrics(ground_truths, predictions, question_type_ids=None, question_types=None):
    """
    Question-type-aware evaluation: normalize by family, compute accuracy and per-option metrics.

    Args:
        ground_truths: List of gold answers (raw strings).
        predictions:   List of predicted answers (raw strings, same length).
        question_type_ids: Optional list of int type IDs (one per sample).
        question_types:    Optional list of string type names (one per sample).

    Returns:
        (overall_dict, summary_dict)
        overall_dict: {"accuracy", "macro_precision", "macro_recall", "macro_f1"}
        summary_dict: detailed breakdown with per_type, per_family, option_wise.
    """
    N = len(predictions)
    if len(ground_truths) != N:
        raise ValueError(f"Length mismatch: {N} predictions vs {len(ground_truths)} ground truths")

    if question_type_ids is not None:
        families = [qa_family(qtid) for qtid in question_type_ids]
    elif question_types is not None:
        families = [qa_family(qt) for qt in question_types]
    else:
        families = ["letter_choice"] * N

    pred_norms, ref_norms, correct = [], [], []
    for p, gt, fam in zip(predictions, ground_truths, families):
        pn = norm_by_family(p, fam)
        rn = norm_by_family(gt, fam)
        pred_norms.append(pn)
        ref_norms.append(rn)
        correct.append(float(pn == rn))

    accuracy = float(np.mean(correct)) if N else 0.0
    option_wise, macro_overall = classification_metrics_per_option(pred_norms, ref_norms)

    overall = {
        "accuracy": accuracy,
        "macro_precision": macro_overall["macro_precision"],
        "macro_recall": macro_overall["macro_recall"],
        "macro_f1": macro_overall["macro_f1"],
    }

    per_type = {}
    qtypes_list = question_type_ids or question_types
    if qtypes_list is not None:
        type_groups = defaultdict(list)
        for i, qt in enumerate(qtypes_list):
            type_groups[qt].append(i)
        for qt, indices in sorted(type_groups.items(), key=lambda x: str(x[0])):
            qt_preds = [pred_norms[i] for i in indices]
            qt_refs = [ref_norms[i] for i in indices]
            qt_corr = [correct[i] for i in indices]
            qt_acc = float(np.mean(qt_corr)) if qt_corr else 0.0
            qt_option, qt_macro = classification_metrics_per_option(qt_preds, qt_refs)
            per_type[qt] = {
                "n_samples": len(indices),
                "accuracy": qt_acc,
                "macro_precision": qt_macro["macro_precision"],
                "macro_recall": qt_macro["macro_recall"],
                "macro_f1": qt_macro["macro_f1"],
                "option_wise": qt_option,
            }

    per_family = {}
    fam_groups = defaultdict(list)
    for i, fam in enumerate(families):
        fam_groups[fam].append(i)
    for fam, indices in sorted(fam_groups.items()):
        fam_corr = [correct[i] for i in indices]
        fam_preds = [pred_norms[i] for i in indices]
        fam_refs = [ref_norms[i] for i in indices]
        fam_acc = float(np.mean(fam_corr)) if fam_corr else 0.0
        _, fam_macro = classification_metrics_per_option(fam_preds, fam_refs)
        per_family[fam] = {
            "n_samples": len(indices),
            "accuracy": fam_acc,
            "macro_precision": fam_macro["macro_precision"],
            "macro_recall": fam_macro["macro_recall"],
            "macro_f1": fam_macro["macro_f1"],
        }

    summary = {
        "overall": overall,
        "option_wise": option_wise,
        "per_type": per_type,
        "per_family": per_family,
    }
    return overall, summary
