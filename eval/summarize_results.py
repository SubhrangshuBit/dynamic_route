"""
Summarize evaluation results as printed markdown tables.

Summary    – Zero-shot | best fine-tuned (by balanced accuracy or acc) |
             merged adapters per algo.  Grouped by LoRA location × algorithm,
             one block per question type.  Clinical metrics (Normal Acc,
             Abnormal Acc, Bal Acc) are included in the Overall section.

Per-Checkpoint – Every fine-tuned checkpoint listed individually.
"""

import json
import sys
from pathlib import Path
from statistics import mean as _mean

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.metrics import compute_clinical_metrics, norm_by_family, qa_family

# ─── Config ────────────────────────────────────────────────────────────────────
RESULTS_DIR  = Path(__file__).parent.parent / "results"
MODEL_DIR_FT = "Qwen3.5-4B_lora=True"
MODEL_DIR_ZS = "Qwen3.5-4B_lora=False"
MODEL_DIR_MG = "Qwen3.5-4B_merged"

# (filesystem_name, display_label)
DATASETS = [
    ("Hemorrhage",      "Haemorrhage"),
    ("TemporalAtrophy", "Temporal Atrophy"),
    ("FrontalAtrophy",  "Frontal Atrophy"),
]

EXPERIMENTS = {
    "experiment_A": {"label": "Last 2 layers of vision",     "checkpoints": [100, 200, 300, 400]},
    "experiment_B": {"label": "All layers of Vision & Lang", "checkpoints": [100, 200, 300]},
}

# (question_type_id, section_display_name)  –  None = aggregate over all types
QUESTION_TYPES = [
    (None, "Overall"),
    (11,   "Minimal Pair Discrimination (11)"),
    (12,   "Choice Verification (12)"),
    (2,    "Yes/No (2)"),
    (3,    "Multiple Choice (3)"),
    (5,    "True/False (5)"),
    (7,    "Opposite Statement (Contradiction) (7)"),
]

_ALGO_LABEL = {
    "dare_ties":   "DARE-TIES Merged",
    "dare_linear": "DARE-Linear Merged",
    "dare":        "DARE Merged",
    "ties":        "TIES Merged",
    "linear":      "Linear Merged",
}

# ─── JSON / metrics helpers ────────────────────────────────────────────────────

def _load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _clinical_from_all_results(ar_path: Path):
    data = _load_json(ar_path)
    if not data:
        return None
    gts, preds, path_labels = [], [], []
    for r in data:
        fam = qa_family(r.get("question_type_id"))
        gts.append(norm_by_family(r["answer"], fam))
        preds.append(norm_by_family(r.get("prediction", ""), fam))
        path_labels.append(r.get("path_label") or r.get("answer_text", ""))
    return compute_clinical_metrics(gts, preds, path_labels) if gts else None


def _read_metrics(qa_path: Path, qt_id=None):
    qm = _load_json(qa_path)
    if qm is None:
        return None

    if qt_id is None:
        ov  = qm.get("qa_summary", {}).get("overall", {})
        acc = ov.get("accuracy")
        f1  = ov.get("macro_f1")
        if acc is None:
            return None
        result = {"acc": acc, "f1": f1}
        cm = qm.get("clinical_metrics") or _clinical_from_all_results(
            qa_path.parent / "all_results.json"
        )
        if cm:
            result.update({
                "norm_acc": cm["normal_accuracy"],
                "abn_acc":  cm["abnormal_accuracy"],
                "bal_acc":  cm["balanced_accuracy"],
            })
        return result
    else:
        per_type = qm.get("qa_summary", {}).get("per_type", {})
        info     = per_type.get(qt_id) or per_type.get(str(qt_id))
        if info is None:
            return None
        acc = info.get("accuracy")
        return {"acc": acc, "f1": info.get("macro_f1")} if acc is not None else None

# ─── Path helpers ──────────────────────────────────────────────────────────────

def _zs_path(ds: str) -> Path:
    return RESULTS_DIR / "zero_shot" / ds / MODEL_DIR_ZS / "qa_metrics.json"


def _ft_path(exp: str, ds: str, step: int) -> Path:
    return RESULTS_DIR / exp / ds / MODEL_DIR_FT / f"checkpoint_{step}" / "qa_metrics.json"


def _parse_algo(dir_name: str) -> str:
    return dir_name[:dir_name.index("@")].rsplit("_", 1)[0]


def _merged_for(exp: str, ds: str):
    base = RESULTS_DIR / exp / "merged" / MODEL_DIR_MG
    found = {}
    if not base.is_dir():
        return found
    for d in sorted(base.iterdir()):
        if not d.is_dir() or "@" not in d.name:
            continue
        qa_path = d / ds / "qa_metrics.json"
        if qa_path.exists():
            algo  = _parse_algo(d.name)
            label = _ALGO_LABEL.get(algo, f"{algo.upper()} Merged")
            found[label] = qa_path
    return found

# ─── Averaging helpers ─────────────────────────────────────────────────────────

def _smean(vals):
    valid = [v for v in vals if v is not None]
    return _mean(valid) if valid else None


def _mean_metrics(ms):
    valid = [m for m in ms if m is not None]
    if not valid:
        return None
    result = {
        "acc": _smean([m.get("acc") for m in valid]),
        "f1":  _smean([m.get("f1")  for m in valid]),
    }
    clin = [m for m in valid if "bal_acc" in m]
    if clin:
        result.update({
            "norm_acc": _smean([m["norm_acc"] for m in clin]),
            "abn_acc":  _smean([m["abn_acc"]  for m in clin]),
            "bal_acc":  _smean([m["bal_acc"]  for m in clin]),
        })
    return result

# ─── Row data builders ─────────────────────────────────────────────────────────
# Each row: (lora_label, algo_label, {ds_dir: metrics_or_None})

def _build_rows_summary(qt_id):
    rows = []

    rows.append(("", "Zero-shot",
                 {ds: _read_metrics(_zs_path(ds), qt_id) for ds, _ in DATASETS}))

    for exp, info in EXPERIMENTS.items():
        lbl   = info["label"]
        ckpts = info["checkpoints"]

        ckpt_ds = {s: {ds: _read_metrics(_ft_path(exp, ds, s), qt_id)
                       for ds, _ in DATASETS}
                   for s in ckpts}

        def _score(m):
            if m is None:
                return -1.0
            return m.get("bal_acc", m.get("acc", -1.0)) if qt_id is None else m.get("acc", -1.0)

        best = max(ckpts,
                   key=lambda s: _smean([_score(ckpt_ds[s][ds]) for ds, _ in DATASETS]) or -1.0)
        rows.append((lbl, f"Fine-tuned @ {best} steps", ckpt_ds[best]))

        algos = {}
        for ds, _ in DATASETS:
            for algo_lbl, qa_path in _merged_for(exp, ds).items():
                algos.setdefault(algo_lbl, {})[ds] = _read_metrics(qa_path, qt_id)
        for algo_lbl in sorted(algos):
            rows.append((lbl, algo_lbl, algos[algo_lbl]))

    return rows


def _build_rows_perckpt(qt_id):
    rows = []
    rows.append(("", "Zero-shot",
                 {ds: _read_metrics(_zs_path(ds), qt_id) for ds, _ in DATASETS}))
    for exp, info in EXPERIMENTS.items():
        lbl = info["label"]
        for step in info["checkpoints"]:
            rows.append((lbl, f"Fine-tuned @ {step} steps",
                         {ds: _read_metrics(_ft_path(exp, ds, step), qt_id)
                          for ds, _ in DATASETS}))
    return rows

# ─── Markdown table printer ────────────────────────────────────────────────────

def _pct(v):
    return "—" if v is None else f"{v * 100:.2f}"


def _print_section(rows, qt_id, qt_name):
    has_clinical = (qt_id is None)
    ds_labels    = [label for _, label in DATASETS]
    ds_keys      = [key   for key,  _  in DATASETS]

    # Build column header groups
    if has_clinical:
        ds_subcols = ["Acc", "F1", "Norm Acc", "Abn Acc", "Bal Acc"]
    else:
        ds_subcols = ["Acc", "F1"]
    avg_subcols = ["Acc", "F1"]

    # ── section heading ────────────────────────────────────────────────────────
    print(f"\n### {qt_name}\n")

    # ── build flat header & separator ─────────────────────────────────────────
    # Columns: LoRA location | Algorithm | <ds_subcols per dataset> | <avg_subcols>
    header_parts = ["LoRA location", "Algorithm"]
    for ds_label in ds_labels:
        for sc in ds_subcols:
            header_parts.append(f"{ds_label} {sc}")
    for sc in avg_subcols:
        header_parts.append(f"Avg {sc}")

    # ── collect data rows ──────────────────────────────────────────────────────
    table_rows = []
    prev_lora  = None
    for lora_label, algo_label, ds_metrics in rows:
        show_lora = lora_label if lora_label != prev_lora else ""
        prev_lora = lora_label

        cells = [show_lora, algo_label]
        per_ds_list = []
        for ds_key in ds_keys:
            m = ds_metrics.get(ds_key)
            per_ds_list.append(m)
            if has_clinical:
                cells += [_pct(m.get("acc") if m else None),
                          _pct(m.get("f1")  if m else None),
                          _pct(m.get("norm_acc") if m else None),
                          _pct(m.get("abn_acc")  if m else None),
                          _pct(m.get("bal_acc")  if m else None)]
            else:
                cells += [_pct(m.get("acc") if m else None),
                          _pct(m.get("f1")  if m else None)]

        avg = _mean_metrics([m for m in per_ds_list if m is not None])
        cells += [_pct(avg.get("acc") if avg else None),
                  _pct(avg.get("f1")  if avg else None)]
        table_rows.append(cells)

    # ── compute column widths ──────────────────────────────────────────────────
    widths = [len(h) for h in header_parts]
    for row in table_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(cells):
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"

    print(_fmt_row(header_parts))
    print(sep)
    for row in table_rows:
        print(_fmt_row(row))


def _print_table(build_rows_fn, title):
    print(f"\n# {title}")
    for qt_id, qt_name in QUESTION_TYPES:
        rows = build_rows_fn(qt_id)
        _print_section(rows, qt_id, qt_name)


def main():
    _print_table(_build_rows_summary, "NACC — Summary")
    print("\n" + "=" * 80)
    _print_table(_build_rows_perckpt, "NACC — Per Checkpoint")


if __name__ == "__main__":
    main()
