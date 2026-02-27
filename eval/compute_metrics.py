import numpy as np, pandas as pd
from collections import defaultdict
from typing import Dict, Any
from icecream import ic
from dataclasses import dataclass
from utils import eval_utils as eval

IGNORE_INDEX = -100

def _classification_metrics_per_option(pred_norm_list, ref_norm_list):
    """
    For single-label A/B/C style answers: compute per-option and macro
    precision, recall, F1. pred_norm_list and ref_norm_list are lists of
    normalized strings (e.g. "A", "B", "C").
    Returns (option_wise, macro_overall) where option_wise is
    {option: {"precision", "recall", "f1", "support"}} and macro_overall is
    {"macro_precision", "macro_recall", "macro_f1"}.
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

@dataclass
class MetricsHandles:
    compute: callable          # corpus-only compute(pred: EvalPrediction) -> dict
    postprocess: callable      # postprocess(pred: EvalPrediction) -> (preds_text, refs_text)
    enabled: dict
    loaders: dict

def compute_qa_metrics(preds, refs, qtypes=None, questions=None, f1_threshold=0.5):
    """
    Returns dict of metric_name -> list[float] aligned with preds/refs.
    Also returns aggregate dicts grouped by qtype if provided.
    """
    ic(preds, refs, qtypes)
    preds = list(preds)
    refs = list(refs)
    N = len(preds)
    if len(refs) != N:
        raise ValueError(f"preds/refs length mismatch: {len(preds)} vs {len(refs)}")
    
    if qtypes is None:
        qtypes = [None] * N
    else:
        qtypes = list(qtypes)
        if len(qtypes) != N:
            raise ValueError(f"preds/qtypes length mismatch: {len(preds)} vs {len(qtypes)}")
        
    if questions is None:
        questions = [""] * len(preds)
    else:
        questions = list(questions)
        if len(questions) != N:
            questions = (questions + [""] * N)[:N]
    
    fams = [eval.qa_family(qt) for qt in qtypes]

    out = defaultdict(list)
    pred_norms, ref_norms = [], []
    # --- single-label A/B/C: accuracy and normalized labels for classification metrics ---
    for p, r, fam in zip(preds, refs, fams):
        pnorm = eval.norm_by_family(p, fam)
        rnorm = eval.norm_by_family(r, fam)
        pred_norms.append(pnorm)
        ref_norms.append(rnorm)
        correct = float(pnorm == rnorm)
        out["acc_strict"].append(correct)
        # Per-sample: for single-label, EM/F1/P/R are 1 if correct else 0
        out["qa_em"].append(correct)
        out["qa_f1"].append(correct)
        out["qa_precision"].append(correct)
        out["qa_recall"].append(correct)
        out["qa_f1_match"].append(float(correct >= f1_threshold))

    out["qa_family"] = fams

    # Option-wise and macro classification metrics (A/B/C)
    option_wise, macro_overall = _classification_metrics_per_option(pred_norms, ref_norms)
    accuracy = float(np.mean(out["acc_strict"]))

    # overall mean per metric key (numeric lists only)
    overall_means = {}
    for k, v in out.items():
        if k == "qa_family" or not isinstance(v, list):
            continue
        if v and isinstance(v[0], (int, float)):
            overall_means[k] = float(np.mean(v))
    overall_means["accuracy"] = accuracy
    overall_means["macro_precision"] = macro_overall["macro_precision"]
    overall_means["macro_recall"] = macro_overall["macro_recall"]
    overall_means["macro_f1"] = macro_overall["macro_f1"]

    # group-level summaries by question type (optional)
    qtype_means, family_means = {}, {}
    family_counts, qtype_counts = {}, {}
    if qtypes is not None:
        df = pd.DataFrame({"qtype": qtypes, "family": fams})
        for k, v in out.items():
            df[k] = v
        qtype_means = df.groupby("qtype").mean(numeric_only=True).to_dict()
        family_means = df.groupby("family").mean(numeric_only=True).to_dict()
        family_counts = df["family"].value_counts().to_dict()
        qtype_counts = df["qtype"].value_counts().to_dict()

    summary = {
        "overall_means": overall_means,
        "option_wise": option_wise,
        "macro_precision": macro_overall["macro_precision"],
        "macro_recall": macro_overall["macro_recall"],
        "macro_f1": macro_overall["macro_f1"],
        "family_means": family_means,
        "family_counts": family_counts,
        "qtype_means": qtype_means,
        "qtype_counts": qtype_counts,
    }

    # return dict(out), summary
    return dict(overall_means), summary



def build_compute_metrics_from_cfg(gen_cfg: Dict[str, Any], tokenizer) -> MetricsHandles:
    """
    gen_cfg should be the loaded YAML dict for gen_metrics.yaml:
      {
        "metrics": {...bools...},
        "decoding": { "max_new_tokens": 256, "temperature": 0.7, "top_k": 10, "top_p": None }
      }
    """
    enabled = gen_cfg.get("metrics", {})
    # NOTE: For VQA-only evaluation, we no longer build or use generic
    # text metrics loaders here.
    # loaders = _build_loaders(enabled)
    loaders = {}

    def _postprocess(eval_pred):
        """
        eval_pred is an EvalPrediction with .predictions and .label_ids
        For SFTTrainer/Trainer you often get logits; but when predict_with_generate=True
        you get token IDs. We will handle both.
        """
        preds, labels = eval_pred.predictions, eval_pred.label_ids
        ic(type(preds), type(preds[0]))

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_tokenizer_id

        pred_ids = eval._to_numpy_2d(preds, pad_id=pad_id, is_logits=False)
        ic(pred_ids.min(), pred_ids.max(), pred_ids.dtype)
        vocab_size = len(tokenizer)
        pred_ids = np.clip(pred_ids, 0, vocab_size - 1)
        preds_text = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)

        # Replace -100 with pad before decoding
        labels = eval._to_numpy_2d(labels, pad_id=IGNORE_INDEX, is_logits=False)
        ic(pred_ids.shape, pred_ids.dtype)
        ic(labels.shape, labels.dtype)
        labels_proc = np.where(labels == IGNORE_INDEX, tokenizer.pad_token_id, labels)
        labels_text = tokenizer.batch_decode(labels_proc, skip_special_tokens=True)

        # Strip
        preds_text = [(eval.cut_report(p) or "").strip() for p in preds_text]
        labels_text = [(l or "").strip() for l in labels_text]
        # Strip to just a single letter if response looks like MCQ (A/B/C/etc.).
        # Remove extraneous characters like punctuation or whitespace.
        import re
        def clean_mcq_ans(ans):
            # Match single uppercase letter at start (optionally after whitespace/punct)
            m = re.match(r'^\s*\(*([A-Z])\)*\!*', ans)
            return m.group(1) if m else ans
        preds_text = [clean_mcq_ans(p) for p in preds_text]
        
        return preds_text, labels_text

    def compute(eval_pred):
        # For visual QA we only need decoded predictions/labels here;
        preds_text, refs_text = _postprocess(eval_pred)
        qa_scores, _ = compute_qa_metrics(preds_text, refs_text)
        return qa_scores
        
    return MetricsHandles(compute=compute, postprocess=_postprocess, enabled=enabled, loaders=loaders)

def build_results_dataframe_from_pred(pred, tokenizer, gen_cfg, dataset=None, ids=None, qtypes=None, qidx=None, questions=None):
    ic(qtypes)
    mh = build_compute_metrics_from_cfg(gen_cfg, tokenizer)

    preds, refs = mh.postprocess(pred)
    assert len(preds) == len(refs)
    # IDs
    if ids is not None:
        sample_ids = list(ids)
    elif dataset is not None:
        assert len(dataset.data) == len(preds), RuntimeError("Number of data items and predictions do not match!!")
        sample_ids = [dataset.data[i].get("ID") for i in range(len(preds))]
    else:
        sample_ids = list(range(len(preds)))

    ic(sample_ids, qtypes, qidx)

    # For VQA-only evaluation, we skip generic text metrics from compute_from_texts.
    # corpus, per_sample = compute_from_texts(mh.enabled, mh.loaders, preds, refs, return_per_sample=True)

    df = pd.DataFrame({"id": sample_ids, "prediction": preds, "reference": refs})
    _is_qa = (dataset is not None and getattr(dataset, "loadQA", False)) or qtypes is not None
    if _is_qa:
        if qidx is not None:
            df["qa_idx"] = qidx
            ic(questions)
            if questions is None:
                questions = [None] * len(preds)
            df["qa_question"] = questions
        if qtypes is not None:
            assert len(qtypes) == len(preds), RuntimeError("Number of question types and predictions do not match!!")
            df["question_type"] = qtypes
        
    # attach per-sample generic text metrics (ROUGE/BLEU/etc.) — disabled for VQA-only
    # for k, v in per_sample.items():
    #     print(k, len(v))
    #     df[k] = v

    # Start corpus metrics with an empty dict; VQA summary will be added below.
    # df["corpus_metrics"] = [corpus] * len(df)
    # corpus_out = dict(corpus)
    corpus_out: Dict[str, Any] = {}

    if _is_qa and qtypes is not None and len(qtypes) > 0:
        qa_scores, qa_summary = compute_qa_metrics(preds, refs, qtypes=qtypes, questions=questions)
        for k, v in qa_scores.items():
            df[k] = v

        for k, v in qa_summary.items():
            corpus_out[f"qa_{k}"] = v
    
    df["corpus_metrics"] = [corpus_out] * len(df)

    return df, {"n_samples": len(df), "corpus_metrics": corpus_out}