from collections import Counter
import numpy as np
import torch
import pandas as pd
import re

def _to_numpy_2d(
        x, 
        pad_id: int,
        *, 
        ignore_index: int =-100,
        is_logits: bool = False,
):
    if x is None:
        return np.zeros((0,0), dtype=np.int64)
    
    # torch tensor -> [B, T]
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu()
        if is_logits and arr.ndim == 3:
            arr = arr.argmax(dim=-1)
        arr = arr.to(torch.int64).numpy()
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr
    
    # proper numpy (not object)
    if isinstance(x, np.ndarray) and x.dtype != object:
        arr = x
        if is_logits and arr.ndim == 3:
            arr = arr.argmax(axis=-1)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr.astype(np.int64, copy=False)

    # list/tuple: could be list of [B_i, T] arrays OR ragged 1-D lists
    if isinstance(x, (list, tuple)) and len(x) > 0:
        # Case 1: list of 2-D numpy arrays
        if isinstance(x[0], np.ndarray) and x[0].ndim == 2:
            # pad to max T, then concat along batch
            max_T = max(a.shape[1] for a in x)
            blocks = []
            for a in x:
                a_int = a.astype(np.int64, copy=False)
                if a_int.shape[1] < max_T:
                    pad = ((0, 0), (0, max_T - a_int.shape[1]))
                    a_int = np.pad(a_int, pad, mode="constant", constant_values=pad_id)
                blocks.append(a_int)
            return np.concatenate(blocks, axis=0)

        # Case 2: list of 1-D sequences (possibly ragged, tensors, lists)
        arrs, max_len = [], 0
        for s in x:
            if isinstance(s, torch.Tensor):
                s = s.detach().cpu().tolist()
            elif isinstance(s, np.ndarray):
                s = s.tolist()
            # unwrap a single nested level like [[1,2,...]]
            while isinstance(s, (list, tuple)) and len(s) == 1 and isinstance(s[0], (list, tuple)):
                s = s[0]
            s = list(map(int, s))
            arrs.append(s)
            max_len = max(max_len, len(s))
        out = np.full((len(arrs), max_len), fill_value=ignore_index, dtype=np.int64)
        for i, s in enumerate(arrs):
            out[i, :len(s)] = s
        return out

    # fallback: empty
    return np.zeros((0, 0), dtype=np.int64)


def _concat_pad_time(elems, pad_value):
    """
    elems: list of np arrays with shape [B, T, V] (or [B, T])
    Pads on T to max_T then concatenates on B.
    """
    max_T = max(e.shape[1] for e in elems)
    out = []
    for e in elems:
        if e.ndim == 3:  # [B,T,V]
            pad = ((0,0), (0, max_T - e.shape[1]), (0,0))
        else:            # [B,T]
            pad = ((0,0), (0, max_T - e.shape[1]))
        out.append(np.pad(e, pad, mode="constant", constant_values=pad_value))
    return np.concatenate(out, axis=0)

def collect_logits(predictions):
    """
    predictions can be:
      - np.ndarray of shape [N,T,V] or [N,T]
      - torch.Tensor
      - list/tuple of arrays/tensors (possibly per-batch)
      - list whose items are (logits,) tuples
    Returns np.ndarray [N,T,V] (or [N,T]).
    """
    p = predictions
    # unwrap one level like [(logits,), (logits,), ...]
    if isinstance(p, (list, tuple)) and len(p) > 0 and isinstance(p[0], (list, tuple)):
        p = [x[0] for x in p]

    if isinstance(p, (np.ndarray, torch.Tensor)):
        return _to_numpy(p)

    if isinstance(p, list):
        # convert each to numpy
        chunks = [_to_numpy(x) for x in p]
        # ensure consistent rank
        ranks = {c.ndim for c in chunks}
        assert len(ranks) == 1, f"Inconsistent ranks in predictions: {ranks}"
        # pad and concat along batch
        pad_value = -1e9 if chunks[0].ndim == 3 else 0
        return _concat_pad_time(chunks, pad_value)

    raise TypeError(f"Unexpected predictions type: {type(predictions)}")

def argmax_last(logits_np):
    # logits: [N,T,V] -> ids [N,T]
    if logits_np.ndim == 3:
        return logits_np.argmax(axis=-1)
    elif logits_np.ndim == 2:
        # already ids
        return logits_np
    else:
        raise ValueError(f"Unexpected logits shape: {logits_np.shape}")

def trim_to_target(ids_np, labels_np, pad_id):
    """
    For each row, keep only span where labels != -100.
    Returns a list of 1D arrays with variable length.
    """
    keep_mask = (labels_np != -100)
    out = []
    for i in range(ids_np.shape[0]):
        if keep_mask[i].any():
            start = int(np.argmax(keep_mask[i]))  # first True
            # optional: end = last True + 1; here we just keep till end
            row = ids_np[i, start:]
        else:
            row = ids_np[i]
        # drop -100 and pad tokens
        row = row[row != -100]
        row = row[row != pad_id]
        out.append(row)
    return out

# Handle that HF returns numpy; convert to list of lists of ints
def _to_int_lists(arr):
    if isinstance(arr, list):
        return [x.tolist() if hasattr(x, "tolist") else x for x in arr]
    import numpy as np
    if isinstance(arr, np.ndarray):
        return arr.tolist()
    raise TypeError(f"Unexpected predictions type: {type(arr)}")

def _pad_to_2d_long(sequences, pad_id: int) -> torch.Tensor:
    # If HF-style GenerationMixin output
    if hasattr(sequences, "sequences"):
        sequences = sequences.sequences

    # Already a tensor (ensure long + cpu)
    if isinstance(sequences, torch.Tensor):
        return sequences.detach().to("cpu", dtype=torch.long)

    # Otherwise we have a list/tuple of tensors or lists of ints
    seq_list = []
    for s in sequences:
        if isinstance(s, torch.Tensor):
            seq_list.append(s.detach().to("cpu", dtype=torch.long).view(-1))
        else:
            # assume sequence of ints
            seq_list.append(torch.tensor(s, dtype=torch.long))

    max_len = max(x.numel() for x in seq_list) if seq_list else 0
    out = torch.full((len(seq_list), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seq_list):
        L = s.numel()
        out[i, :L] = s[:L]
    return out


def decode_varlen(tokenizer, id_seqs):
    texts = []
    for ids in id_seqs:
        texts.append(tokenizer.decode(ids.tolist(), skip_special_tokens=True))
    return texts

def save_predictions_csv(csv_path, ids, pred_texts, ref_texts, extra_scores=None):
    df = pd.DataFrame({
        "id": ids,
        "prediction": pred_texts,
        "reference": ref_texts,
    })
    if extra_scores:
        for k, v in extra_scores.items():
            df[k] = v
    df.to_csv(csv_path, index=False)
    return df

#-----------
def cut_report(text: str) -> str:
    if text is None:
        return ""
    # keep everything before terminator
    if "</REPORT>" in text:
        text = text.split("</REPORT>", 1)[0]
    return text.strip()


def norm_text(s: str) -> str:
    s = (s or "").strip().lower()
    # collapse whitespace + remove trailing punctuation
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[ \t]+$", "", s)
    return s

def normalize_choice_letter(s: str) -> str:
    # keep first capital letter A-D (or more)
    s = (s or "").strip()
    m = re.search(r"\b([A-Z])\b", s.upper())
    return m.group(1) if m else s[:1].upper()

def normalize_yesno(s: str) -> str:
    s = norm_text(s)
    if s.startswith("yes"): return "yes"
    if s.startswith("no"):  return "no"
    return s

def normalize_truefalse(s: str) -> str:
    s = norm_text(s)
    if s.startswith("true"):  return "true"
    if s.startswith("false"): return "false"
    return s

def qa_family(qt: str) -> str:
    s = (qt or "").lower()
    if "yes/no" in s or "yes_no" in s: return "yesno"
    if "true/false" in s or "true_false" in s: return "truefalse"
    if "multiple choice" in s or "mcq" in s or "choice" in s: return "mcq"
    if "classification" in s: return "classification"
    if "extraction" in s: return "extraction"
    # fill-in-the-blank / cloze / sentence completion are usually short free-form
    if "fill" in s or "cloze" in s or "sentence completion" in s: return "freeform"
    # contradiction/minimal pairs are often essentially classification-ish
    if "contradiction" in s or "minimal pair" in s or "verification" in s: return "classification_like"
    return "other"

def norm_by_family(text: str, fam: str) -> str:
    if fam == "yesno":
        return normalize_yesno(text)
    if fam == "truefalse":
        return normalize_truefalse(text)
    if fam == "mcq":
        return normalize_choice_letter(text)
    if fam in ("classification", "classification_like"):
        return norm_text(text)
    # extraction/freeform
    return norm_text(text) 

def _to_float(x):
    try:
        return float(x)
    except Exception:
        return None

def _merge_weighted_means(prev, prev_n, cur, cur_n):
    """Merge two dicts of scalar metrics by weighted average."""
    out = dict(prev) if prev else {}
    for k, v in (cur or {}).items():
        if k == "qa_group_means":
            continue  # handle separately
        fv = _to_float(v)
        if fv is None:
            continue
        if k not in out:
            out[k] = fv
        else:
            out[k] = (out[k] * prev_n + fv * cur_n) / max(1, (prev_n + cur_n))
    return out

def _merge_qa_group_means(run_qgm, run_qtype_counts, chunk_qgm, chunk_qtype_counts):
        """
        run_qgm: dict metric -> qtype -> mean (running weighted means so far)
        run_qtype_counts: Counter-like dict qtype -> count (running totals so far)
        chunk_qgm: dict metric -> qtype -> mean (for this chunk)
        chunk_qtype_counts: Counter-like dict qtype -> count (for this chunk)
        Returns updated (run_qgm, run_qtype_counts).
        """
        if run_qgm is None:
            run_qgm = {}
        if run_qtype_counts is None:
            run_qtype_counts = {}

        # Update totals first (but keep a copy of previous for weighting)
        prev_counts = Counter(run_qtype_counts)
        run_counts = Counter(run_qtype_counts)
        run_counts.update(chunk_qtype_counts)

        # Merge each metric by applying _merge_weighted_means to the {qtype: mean} dict
        for metric, by_type in (chunk_qgm or {}).items():
            if metric not in run_qgm:
                run_qgm[metric] = {}

            # For each qtype present in either old or new dict, compute weighted avg
            # using counts as weights:
            # new_mean = (old_mean*old_n + chunk_mean*chunk_n)/(old_n+chunk_n)
            for qtype, chunk_mean in (by_type or {}).items():
                w_chunk = int(chunk_qtype_counts.get(qtype, 0))
                if w_chunk <= 0:
                    continue

                # Use existing weighted-avg helper at the leaf level.
                # We pass dicts with a single key so we're not duplicating math.
                old_mean_dict = {qtype: run_qgm[metric].get(qtype, None)}
                # If old is None, _merge_weighted_means should treat as missing; if it doesn't,
                # just guard it:
                if old_mean_dict[qtype] is None:
                    run_qgm[metric][qtype] = float(chunk_mean)
                    continue

                w_old = int(prev_counts.get(qtype, 0))
                merged = _merge_weighted_means(
                    {qtype: float(old_mean_dict[qtype])},
                    w_old,
                    {qtype: float(chunk_mean)},
                    w_chunk,
                )
                run_qgm[metric][qtype] = float(merged[qtype])

        return run_qgm, dict(run_counts)