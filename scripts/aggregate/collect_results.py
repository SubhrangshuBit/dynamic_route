#!/usr/bin/env python3
"""
Collect evaluation results and produce an Excel summary report.

Sheets
------
  Summary        — mean ± SD across seeds per (experiment, algorithm); one row
                   per algorithm, columns for Hemorrhage / TemporalAtrophy /
                   FrontalAtrophy / Average  ×  {Acc, F1, BAcc}
  Per Seed       — raw metric values for every (experiment, seed, algorithm,
                   dataset) combination
  QType Summary  — mean ± SD per (experiment, algorithm, dataset, Q-Type)
  QType Raw      — per-seed Q-Type accuracy and F1

Path resolution
---------------
  Finetuned : results/{group}/{ds}/seed{seed}/{model}_lora=True/checkpoint_{N}/
  Merged    : results/{group}/merged/seed{seed}/{model}_merged/{algo}_{tag}/{ds}/

  seed999 is used for legacy/consolidated runs that have been moved into the
  standard directory structure.

Usage (from project root):
    source dymerge/bin/activate
    python scripts/collect_results.py
    python scripts/collect_results.py --out results/my_summary.xlsx
"""

import argparse
import json
import math
import os
from pathlib import Path

import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
RESULTS_DIR = Path("results")
ADAPTER_DATASETS = ["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"]  # training tasks (used for merge tag)
DATASETS = ["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"]  # eval datasets # ,
MODEL_STEM = "Qwen3.5-4B"
DEFAULT_OUT = Path("results/Test_summary.xlsx")

# ─────────────────────────────────────────────────────────────────────────────
# Experiment configuration
#
# seeds: {seed_int: {"ckpts": {ds: checkpoint_int | None}}}
#   ckpts — best eval checkpoint per dataset for this seed;
#           None means not yet evaluated (skipped gracefully).
#   seed 999 — reserved for legacy/consolidated runs moved into the standard
#              directory structure.
# ─────────────────────────────────────────────────────────────────────────────
EXPERIMENT_GROUPS = [
    {
        "group": "MULTI_TASK",
        "lora_location": "All layers of Vision & Lang",
        "grad_desc": "SGD",
        "seeds": {
            0: {
                "ckpts": {
                    "Hemorrhage": 460,
                    "TemporalAtrophy": 460,
                    "FrontalAtrophy": 460,
                    "WhiteMatterHyperintensity": 460,
                }
            },
            1: {
                "ckpts": {
                    "Hemorrhage": 260,
                    "TemporalAtrophy": 260,
                    "FrontalAtrophy": 260,
                    "WhiteMatterHyperintensity": 260,
                }
            },
            7: {
                "ckpts": {
                    "Hemorrhage": 340,
                    "TemporalAtrophy": 340,
                    "FrontalAtrophy": 340,
                    "WhiteMatterHyperintensity": 340,
                }
            },
            42: {
                "ckpts": {
                    "Hemorrhage": 460,
                    "TemporalAtrophy": 460,
                    "FrontalAtrophy": 460,
                    "WhiteMatterHyperintensity": 460,
                }
            },
            123: {
                "ckpts": {
                    "Hemorrhage": 320,
                    "TemporalAtrophy": 320,
                    "FrontalAtrophy": 320,
                    "WhiteMatterHyperintensity": 320,
                }
            },
            # 999: {"ckpts": {"Hemorrhage": 300, "TemporalAtrophy": 260, "FrontalAtrophy": 300}},
        },
    },
    {
        "group": "ALL_LORA",
        "lora_location": "All layers of Vision & Lang",
        "grad_desc": "GD",
        "seeds": {
            0: {"ckpts": {"Hemorrhage": 380, "TemporalAtrophy": 400, "FrontalAtrophy": 380}},
            1: {"ckpts": {"Hemorrhage": 280, "TemporalAtrophy": 540, "FrontalAtrophy": 280}},
            7: {"ckpts": {"Hemorrhage": 240, "TemporalAtrophy": 540, "FrontalAtrophy": 380}},
            42: {"ckpts": {"Hemorrhage": 280, "TemporalAtrophy": 180, "FrontalAtrophy": 300}},
            123: {"ckpts": {"Hemorrhage": 220, "TemporalAtrophy": 560, "FrontalAtrophy": 360}},
            # 999: {"ckpts": {"Hemorrhage": 300, "TemporalAtrophy": 260, "FrontalAtrophy": 300}},
        },
    },
    {
        "group": "Linear_LoRA",
        "lora_location": "All layers of Vision & Lang",
        "grad_desc": "GD",
        "seeds": {
            0: {"ckpts": {"Hemorrhage": 220, "TemporalAtrophy": 340, "FrontalAtrophy": 140}},
            1: {"ckpts": {"Hemorrhage": 280, "TemporalAtrophy": 280, "FrontalAtrophy": 240}},
            7: {"ckpts": {"Hemorrhage": 420, "TemporalAtrophy": 500, "FrontalAtrophy": 120}},
            42: {"ckpts": {"Hemorrhage": 240, "TemporalAtrophy": 340, "FrontalAtrophy": 100}},
            123: {"ckpts": {"Hemorrhage": 340, "TemporalAtrophy": 440, "FrontalAtrophy": 180}},
            # 999: {"ckpts": {"Hemorrhage": 300, "TemporalAtrophy": 260, "FrontalAtrophy": 300}},
        },
    },
    # {
    #     "group": "experiment_E_PGDSteps",
    #     "lora_location": "Top-K (max=5+min=5)",
    #     "grad_desc": "Projected (Column space)",
    #     "seeds": {
    #         0: {"ckpts": {"Hemorrhage": 440, "TemporalAtrophy": 480, "FrontalAtrophy": 320}},
    #         1: {"ckpts": {"Hemorrhage": 260, "TemporalAtrophy": 220, "FrontalAtrophy": 280}},
    #         7: {"ckpts": {"Hemorrhage": 460, "TemporalAtrophy": 340, "FrontalAtrophy": 280}},
    #         42: {"ckpts": {"Hemorrhage": 240, "TemporalAtrophy": 540, "FrontalAtrophy": 320}},
    #         123: {"ckpts": {"Hemorrhage": 220, "TemporalAtrophy": 400, "FrontalAtrophy": 260}},
    #         # 999: {"ckpts": {"Hemorrhage": 140, "TemporalAtrophy": 400, "FrontalAtrophy": 300}},
    #     },
    # },
    # {
    #     "group": "GRAM_K5",
    #     "lora_location": "Top-K (max=5+min=5)",
    #     "grad_desc": "Projected (Column space)",
    #     "seeds": {
    #         0: {"ckpts": {"Hemorrhage": 340, "TemporalAtrophy": 440, "FrontalAtrophy": 320}},
    #         1: {"ckpts": {"Hemorrhage": 340, "TemporalAtrophy": 460, "FrontalAtrophy": 400}},
    #         7: {"ckpts": {"Hemorrhage": 440, "TemporalAtrophy": 500, "FrontalAtrophy": 380}},
    #         42: {"ckpts": {"Hemorrhage": 180, "TemporalAtrophy": 340, "FrontalAtrophy": 300}},
    #         123: {"ckpts": {"Hemorrhage": 200, "TemporalAtrophy": 220, "FrontalAtrophy": 360}},
    #         # 999: {"ckpts": {"Hemorrhage": 140, "TemporalAtrophy": 400, "FrontalAtrophy": 300}},
    #     },
    # },
    {
        "group": "GRAM_K10",
        "lora_location": "Top-K (max=5+min=5)",
        "grad_desc": "Projected (Column space)",
        "seeds": {
            0: {"ckpts": {"Hemorrhage": 200, "TemporalAtrophy": 260, "FrontalAtrophy": 300}},
            1: {"ckpts": {"Hemorrhage": 260, "TemporalAtrophy": 460, "FrontalAtrophy": 400}},
            7: {"ckpts": {"Hemorrhage": 420, "TemporalAtrophy": 500, "FrontalAtrophy": 240}},
            42: {"ckpts": {"Hemorrhage": 200, "TemporalAtrophy": 200, "FrontalAtrophy": 300}},
            123: {"ckpts": {"Hemorrhage": 520, "TemporalAtrophy": 560, "FrontalAtrophy": 300}},
            # 999: {"ckpts": {"Hemorrhage": 140, "TemporalAtrophy": 400, "FrontalAtrophy": 300}},
        },
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Path helpers
# ─────────────────────────────────────────────────────────────────────────────
def _exists(p):
    p = Path(p)
    return p if p.is_file() else None


def ft_path(group, seed, ds, ck):
    if ck is None:
        return None
    p = RESULTS_DIR / group / ds / f"seed{seed}" / f"{MODEL_STEM}_lora=True" / f"checkpoint_{ck}" / "qa_metrics.json"
    return _exists(p)


def _merge_tag(algo, ckpts):
    inner = "_".join(f"{ds}@{ckpts[ds]}" for ds in ADAPTER_DATASETS)
    return f"{algo}_{inner}"


def merged_path(group, seed, ds, algo_short, ckpts):
    tag = _merge_tag(algo_short, ckpts)
    p = (
        RESULTS_DIR
        / group
        / "merged"
        # / "density1.0_wt1.0"
        / f"seed{seed}"
        / f"{MODEL_STEM}_merged"
        / tag
        / ds
        / "qa_metrics.json"
    )
    return _exists(p)


# ─────────────────────────────────────────────────────────────────────────────
# Metric loading
# ─────────────────────────────────────────────────────────────────────────────
def load_metrics(path):
    """
    Returns dict with keys:
        acc, f1, bacc (float | None)
        per_type: {type_str: {"n": int, "acc": float, "f1": float}}
    or None if path is None.
    """
    if path is None:
        return None
    with open(path) as f:
        data = json.load(f)

    bacc = data["clinical_metrics"]["balanced_accuracy"] * 100 if "clinical_metrics" in data else None

    per_type = {}
    for qt, info in data.get("qa_summary", {}).get("per_type", {}).items():
        per_type[qt] = {
            "n": info.get("n_samples", 0),
            "acc": info.get("accuracy", 0) * 100,
            "f1": info.get("macro_f1", 0) * 100,
        }

    return {
        "acc": data["qa_metrics"]["accuracy"] * 100,
        "f1": data["qa_metrics"]["macro_f1"] * 100,
        "bacc": bacc,
        "per_type": per_type,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────
def mean_std(values):
    """Return (mean, std) over non-None values; std is None when n < 2."""
    valid = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not valid:
        return None, None
    mu = sum(valid) / len(valid)
    if len(valid) < 2:
        return round(mu, 2), None
    variance = sum((v - mu) ** 2 for v in valid) / (len(valid) - 1)
    return round(mu, 2), round(math.sqrt(variance), 2)


def fmt(mean, std):
    if mean is None:
        return "N/A"
    return f"{mean:.2f}" if std is None else f"{mean:.2f} ± {std:.2f}"


# ─────────────────────────────────────────────────────────────────────────────
# Data collection
# ─────────────────────────────────────────────────────────────────────────────
ALGO_CONFIGS = [
    ("Fine-tuned", None, None),
    ("Linear Merged", "linear", None),
    ("TIES Merged", "ties", None),
    # ("DARE Merged", "dare_ties", None),
]


def collect():
    """
    Returns four lists of dicts:
        summary_rows  — one row per (group, algorithm) with mean ± SD columns
        raw_rows      — one row per (group, seed, algorithm, dataset)
        qtype_rows    — one row per (group, algorithm, dataset, q_type) with mean ± SD
        qtype_raw     — per-seed Q-Type accuracy and F1
    """
    summary_rows = []
    raw_rows = []
    qtype_rows = []
    qtype_raw = []

    for grp in EXPERIMENT_GROUPS:
        group = grp["group"]
        lora_loc = grp["lora_location"]
        grad_desc = grp["grad_desc"]
        seeds_cfg = grp["seeds"]
        seeds = list(seeds_cfg.keys())

        for algo_label, algo_short, _ in ALGO_CONFIGS:

            # seed_data[seed][ds] = metrics dict | None
            seed_data = {s: {} for s in seeds}

            for seed, cfg in seeds_cfg.items():
                ckpts = cfg["ckpts"]
                for ds in DATASETS:
                    if algo_short is None:
                        path = ft_path(group, seed, ds, ckpts.get(ds))
                    else:
                        path = merged_path(group, seed, ds, algo_short, ckpts)
                    m = load_metrics(path)
                    seed_data[seed][ds] = m

                    if m is not None:
                        raw_rows.append(
                            {
                                "Group": group,
                                "LoRA Location": lora_loc,
                                "Grad Desc": grad_desc,
                                "Seed": seed,
                                "Algorithm": algo_label,
                                "Dataset": ds,
                                "Acc": round(m["acc"], 2),
                                "F1": round(m["f1"], 2),
                                "BAcc": round(m["bacc"], 2) if m["bacc"] is not None else None,
                            }
                        )

                        for qt, qt_info in m["per_type"].items():
                            qtype_raw.append(
                                {
                                    "Group": group,
                                    "LoRA Location": lora_loc,
                                    "Grad Desc": grad_desc,
                                    "Seed": seed,
                                    "Algorithm": algo_label,
                                    "Dataset": ds,
                                    "Q-Type": f"Type {qt}",
                                    "N": qt_info["n"],
                                    "Acc": round(qt_info["acc"], 2),
                                    "F1": round(qt_info["f1"], 2),
                                }
                            )

            # ── Aggregate across seeds → summary row ──────────────────────────
            row = {
                "Group": group,
                "LoRA Location": lora_loc,
                "Grad Desc": grad_desc,
                "Algorithm": algo_label,
                "N Seeds": len(seeds),
            }
            for ds in DATASETS:
                accs = [seed_data[s][ds]["acc"] if seed_data[s][ds] else None for s in seeds]
                f1s = [seed_data[s][ds]["f1"] if seed_data[s][ds] else None for s in seeds]
                baccs = [seed_data[s][ds]["bacc"] if seed_data[s][ds] else None for s in seeds]

                m_acc, s_acc = mean_std(accs)
                m_f1, s_f1 = mean_std(f1s)
                m_bac, s_bac = mean_std(baccs)

                row[f"{ds} Acc"] = m_acc
                row[f"{ds} Acc Std"] = s_acc
                row[f"{ds} F1"] = m_f1
                row[f"{ds} F1 Std"] = s_f1
                row[f"{ds} BAcc"] = m_bac
                row[f"{ds} BAcc Std"] = s_bac
                row[f"{ds} Acc ± Std"] = fmt(m_acc, s_acc)
                row[f"{ds} F1 ± Std"] = fmt(m_f1, s_f1)
                row[f"{ds} BAcc ± Std"] = fmt(m_bac, s_bac)

            # Average: per-seed mean across datasets, then mean±std across seeds.
            avg_acc_per_seed, avg_f1_per_seed, avg_bacc_per_seed = [], [], []
            for s in seeds:
                ds_accs = [seed_data[s][ds]["acc"] for ds in DATASETS if seed_data[s][ds]]
                ds_f1s = [seed_data[s][ds]["f1"] for ds in DATASETS if seed_data[s][ds]]
                ds_baccs = [
                    seed_data[s][ds]["bacc"]
                    for ds in DATASETS
                    if seed_data[s][ds] and seed_data[s][ds]["bacc"] is not None
                ]
                if ds_accs:
                    avg_acc_per_seed.append(sum(ds_accs) / len(ds_accs))
                if ds_f1s:
                    avg_f1_per_seed.append(sum(ds_f1s) / len(ds_f1s))
                if ds_baccs:
                    avg_bacc_per_seed.append(sum(ds_baccs) / len(ds_baccs))

            m_avg_acc, s_avg_acc = mean_std(avg_acc_per_seed)
            m_avg_f1, s_avg_f1 = mean_std(avg_f1_per_seed)
            m_avg_bacc, s_avg_bacc = mean_std(avg_bacc_per_seed)
            row["Avg Acc"] = m_avg_acc
            row["Avg Acc Std"] = s_avg_acc
            row["Avg F1"] = m_avg_f1
            row["Avg F1 Std"] = s_avg_f1
            row["Avg BAcc"] = m_avg_bacc
            row["Avg BAcc Std"] = s_avg_bacc
            row["Avg Acc ± Std"] = fmt(m_avg_acc, s_avg_acc)
            row["Avg F1 ± Std"] = fmt(m_avg_f1, s_avg_f1)
            row["Avg BAcc ± Std"] = fmt(m_avg_bacc, s_avg_bacc)
            summary_rows.append(row)

            # ── Aggregate Q-Type across seeds ─────────────────────────────────
            ds_qt_data = {}
            for seed in seeds:
                for ds in DATASETS:
                    m = seed_data[seed][ds]
                    if m is None:
                        continue
                    for qt, qt_info in m["per_type"].items():
                        key = (ds, f"Type {qt}")
                        ds_qt_data.setdefault(key, {})
                        ds_qt_data[key][seed] = qt_info

            for (ds, qt), seed_map in sorted(ds_qt_data.items()):
                accs = [seed_map[s]["acc"] if s in seed_map else None for s in seeds]
                f1s = [seed_map[s]["f1"] if s in seed_map else None for s in seeds]
                ns = [seed_map[s]["n"] if s in seed_map else None for s in seeds]
                m_acc, s_acc = mean_std(accs)
                m_f1, s_f1 = mean_std(f1s)
                n_val = next((n for n in ns if n is not None), None)
                qtype_rows.append(
                    {
                        "Group": group,
                        "LoRA Location": lora_loc,
                        "Grad Desc": grad_desc,
                        "Algorithm": algo_label,
                        "Dataset": ds,
                        "Q-Type": qt,
                        "N": n_val,
                        "Acc Mean": m_acc,
                        "Acc Std": s_acc,
                        "F1 Mean": m_f1,
                        "F1 Std": s_f1,
                        "Acc ± Std": fmt(m_acc, s_acc),
                        "F1 ± Std": fmt(m_f1, s_f1),
                    }
                )

    return summary_rows, raw_rows, qtype_rows, qtype_raw


# ─────────────────────────────────────────────────────────────────────────────
# Excel writing
# ─────────────────────────────────────────────────────────────────────────────
SUMMARY_DISPLAY_COLS = (
    ["Group", "LoRA Location", "Grad Desc", "Algorithm", "N Seeds"]
    + [f"{ds} {m} ± Std" for ds in DATASETS for m in ["Acc", "F1", "BAcc"]]
    + ["Avg Acc ± Std", "Avg F1 ± Std", "Avg BAcc ± Std"]
)

RAW_COLS = ["Group", "LoRA Location", "Grad Desc", "Seed", "Algorithm", "Dataset", "Acc", "F1", "BAcc"]

QTYPE_DISPLAY_COLS = [
    "Group",
    "LoRA Location",
    "Grad Desc",
    "Algorithm",
    "Dataset",
    "Q-Type",
    "N",
    "Acc ± Std",
    "F1 ± Std",
]

QTYPE_RAW_COLS = ["Group", "LoRA Location", "Grad Desc", "Seed", "Algorithm", "Dataset", "Q-Type", "N", "Acc", "F1"]


def _autowidth(ws):
    for col in ws.columns:
        max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 50)


def write_excel(summary_rows, raw_rows, qtype_rows, qtype_raw, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _df(rows, cols):
        df = pd.DataFrame(rows)
        present = [c for c in cols if c in df.columns]
        return df[present] if not df.empty else pd.DataFrame(columns=cols)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        _df(summary_rows, SUMMARY_DISPLAY_COLS).to_excel(writer, sheet_name="Summary", index=False)
        _df(raw_rows, RAW_COLS).to_excel(writer, sheet_name="Per Seed", index=False)
        _df(qtype_rows, QTYPE_DISPLAY_COLS).to_excel(writer, sheet_name="QType Summary", index=False)
        _df(qtype_raw, QTYPE_RAW_COLS).to_excel(writer, sheet_name="QType Raw", index=False)

        wb = writer.book
        for ws in wb.worksheets:
            _autowidth(ws)
            ws.freeze_panes = ws["A2"]

    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI printing
# ─────────────────────────────────────────────────────────────────────────────
def print_summary(summary_rows):
    ds_labels = [ds[:7] for ds in DATASETS] + ["Average"]
    header = f"{'Group':<30}  {'Algorithm':<18}  " + "  ".join(f"{lbl:>20}" for lbl in ds_labels)
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        ds_cols = "  ".join(
            f"{fmt(r.get(f'{ds} Acc'), r.get(f'{ds} Acc Std')):>7}"
            f" {fmt(r.get(f'{ds} F1'), r.get(f'{ds} F1 Std')):>7}"
            f" {fmt(r.get(f'{ds} BAcc'), r.get(f'{ds} BAcc Std')):>7}"
            for ds in DATASETS
        )
        avg = (
            f"{fmt(r.get('Avg Acc'), r.get('Avg Acc Std')):>13} "
            f"{fmt(r.get('Avg F1'), r.get('Avg F1 Std')):>13} "
            f"{fmt(r.get('Avg BAcc'), r.get('Avg BAcc Std')):>13}"
        )
        print(f"{r['Group']:<30}  {r['Algorithm']:<18}  {ds_cols}  {avg}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Collect eval results and produce an Excel summary.")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help=f"Output Excel path (default: {DEFAULT_OUT})")
    parser.add_argument("--no-excel", action="store_true", help="Print table to stdout only; skip Excel output")
    args = parser.parse_args()

    print("Collecting results...")
    summary_rows, raw_rows, qtype_rows, qtype_raw = collect()
    print_summary(summary_rows)

    if not args.no_excel:
        write_excel(summary_rows, raw_rows, qtype_rows, qtype_raw, args.out)


if __name__ == "__main__":
    main()
