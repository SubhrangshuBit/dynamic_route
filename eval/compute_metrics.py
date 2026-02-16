import ast, os, re
import numpy as np, pandas as pd
import torch
from evaluate import load
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Callable, Optional
from icecream import ic
from dataclasses import dataclass
from utils import eval_utils as eval
from utils.dist_utils import is_main_process

IGNORE_INDEX = -100

def _token_f1_stats(pred_norm: str, ref_norm: str):
    from collections import Counter
    p = pred_norm.split(); r = ref_norm.split()
    em = float(p == r)
    if not p and not r:
        return em, 1.0, 1.0, 1.0
    if not p or not r:
        return em, 0.0, 0.0, 0.0

    pc, rc = Counter(p), Counter(r)
    overlap = sum((pc & rc).values())
    prec = overlap / len(p)
    rec = overlap / len(r)
    f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return em, f1, prec, rec
   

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
    # --- strict-format "accuracy" for structured QA ---
    for p, r, fam in zip(preds, refs, fams):
        pnorm = eval.norm_by_family(p, fam)
        rnorm = eval.norm_by_family(r, fam)
        out["acc_strict"].append(float(pnorm == rnorm))
        em, f1, prec, rec = _token_f1_stats(pnorm, rnorm)
        out["qa_em"].append(float(em))
        out["qa_f1"].append(f1)
        out["qa_precision"].append(prec)
        out["qa_recall"].append(rec)
        out["qa_f1_match"].append(float(f1 >= f1_threshold))
    
    out["qa_family"] = fams

    # from qa_metrics.pedant import PEDANT 
    
    # pedant = PEDANT()
    # scores = pedant.get_scores(refs, preds, questions)
    # match_result = pedant.evaluate(refs, preds, questions)
    # ic(scores, match_result)
    # out["qa_pedants"].extend(scores)

    # group-level summaries by question type (optional)
    qtype_means, family_means = {}, {}
    family_counts, qtype_counts = {}, {}
    if qtypes is not None:
        df = pd.DataFrame({"qtype": qtypes, "family": fams})
        for k,v in out.items():
            ic(k, type(v), v if isinstance(v, (float, int)) else len(v))
        
        for k, v in out.items():
            df[k] = v
        qtype_means = df.groupby("qtype").mean(numeric_only=True).to_dict()
        family_means = df.groupby("family").mean(numeric_only=True).to_dict()

        family_counts = df['family'].value_counts().to_dict()
        qtype_counts = df['qtype'].value_counts().to_dict()


    summary = {
        "family_means": family_means,
        "family_counts": family_counts,
        "qtype_means": qtype_means,
        "qtype_counts": qtype_counts
    }

    return dict(out), summary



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
        # generic text metrics (BLEU/ROUGE/etc.) are not computed.
        preds_text, refs_text = _postprocess(eval_pred)
        print("PRED HEAD:", preds_text[0][:80])
        print("REF  HEAD:", refs_text[0][:80])
        # corpus, _ = compute_from_texts(enabled, loaders, preds_text, refs_text, return_per_sample=False)
        # return corpus
        qa_scores, qa_summary = compute_qa_metrics(preds_text, refs_text)
        return qa_scores, qa_summary
        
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
    if dataset.loadQA:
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

    if dataset.loadQA and qtypes is not None and len(qtypes) > 0:
        qa_scores, qa_summary = compute_qa_metrics(preds, refs, qtypes=qtypes, questions=questions)
        for k, v in qa_scores.items():
            df[k] = v

        for k, v in qa_summary.items():
            corpus_out[f"qa_{k}"] = v
    
    df["corpus_metrics"] = [corpus_out] * len(df)
    
    print('corpus: ', corpus_out)

    return df, {"n_samples": len(df), "corpus_metrics": corpus_out}
