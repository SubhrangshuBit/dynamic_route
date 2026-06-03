#!/usr/bin/env python3
"""
Aggregate TIES sweep results into a single CSV.

Usage:
    python scripts/aggregate_sweep_results.py <experiment_name> [--base_dir results]

Scans:
    results/<experiment>/sweep/ties/w<W>_d<D>/<model>_merged/ties_<tags>/<dataset>/qa_metrics.json

Outputs:
    results/<experiment>/sweep/ties/sweep_results.csv

CSV layout (one row per hyperparameter combination):
    experiment, combination_type, lora_merge_weight, lora_merge_density,
    Hemorrhage_accuracy, Hemorrhage_f1, Hemorrhage_balanced_accuracy,
    TemporalAtrophy_accuracy, TemporalAtrophy_f1, TemporalAtrophy_balanced_accuracy,
    FrontalAtrophy_accuracy, FrontalAtrophy_f1, FrontalAtrophy_balanced_accuracy,
    Average_accuracy, Average_f1, Average_balanced_accuracy
"""

import argparse
import csv
import json
import os
import re
import sys

DATASETS = ["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"]
METRIC_KEYS = ["accuracy", "f1", "balanced_accuracy"]


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate TIES sweep qa_metrics.json files into a CSV.")
    p.add_argument("experiment_name", help="Experiment name (e.g. top5_layers_pg)")
    p.add_argument("--base_dir", default="results", help="Root results directory (default: results)")
    return p.parse_args()


def tag_to_float(tag: str) -> float:
    """Convert 'w0p3' → 0.3 or 'd0p5' → 0.5 (strip leading letter, replace p with .)."""
    return float(re.sub(r"^[a-z]+", "", tag).replace("p", "."))


def find_qa_metrics(sweep_dir: str):
    """
    Walk the sweep directory tree and collect all qa_metrics.json files.
    Returns a list of dicts: {weight, density, dataset, path}.
    """
    records = []
    # Expected tree: sweep_dir/w{W}_d{D}/<model>_merged/ties_<tags>/<dataset>/qa_metrics.json
    for hp_dir in sorted(os.listdir(sweep_dir)):
        m = re.fullmatch(r"(w[\dp]+)_(d[\dp]+)", hp_dir)
        if not m:
            continue
        weight = tag_to_float(m.group(1))
        density = tag_to_float(m.group(2))
        hp_path = os.path.join(sweep_dir, hp_dir)

        for model_dir in os.listdir(hp_path):
            model_path = os.path.join(hp_path, model_dir)
            if not os.path.isdir(model_path):
                continue
            for merge_dir in os.listdir(model_path):
                merge_path = os.path.join(model_path, merge_dir)
                if not os.path.isdir(merge_path):
                    continue
                for ds in os.listdir(merge_path):
                    metrics_path = os.path.join(merge_path, ds, "qa_metrics.json")
                    if os.path.isfile(metrics_path):
                        records.append({"weight": weight, "density": density, "dataset": ds, "path": metrics_path})
    return records


def load_metrics(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {
        "accuracy": data["raw_metrics"]["accuracy"],
        "f1": data["raw_metrics"]["f1"],
        "balanced_accuracy": data["clinical_metrics"]["balanced_accuracy"],
    }


def fmt(v) -> str:
    return f"{v:.6f}" if v is not None else ""


def main():
    args = parse_args()
    sweep_dir = os.path.join(args.base_dir, args.experiment_name, "sweep", "ties")

    if not os.path.isdir(sweep_dir):
        print(f"ERROR: Sweep directory not found: {sweep_dir}", file=sys.stderr)
        sys.exit(1)

    records = find_qa_metrics(sweep_dir)
    if not records:
        print("WARNING: No qa_metrics.json files found. Have the jobs finished?", file=sys.stderr)
        sys.exit(1)

    # Index metrics by (weight, density, dataset)
    data: dict[tuple, dict] = {}
    for rec in records:
        key = (rec["weight"], rec["density"], rec["dataset"])
        try:
            data[key] = load_metrics(rec["path"])
        except (KeyError, json.JSONDecodeError) as e:
            print(f"WARNING: Could not parse {rec['path']}: {e}", file=sys.stderr)

    # Wide CSV: one row per (weight, density), datasets as column groups
    fieldnames = ["experiment", "combination_type", "lora_merge_weight", "lora_merge_density"]
    for ds in DATASETS:
        for metric in METRIC_KEYS:
            fieldnames.append(f"{ds}_{metric}")
    for metric in METRIC_KEYS:
        fieldnames.append(f"Average_{metric}")

    hp_pairs = sorted({(w, d) for (w, d, _) in data})
    output_path = os.path.join(sweep_dir, "sweep_results.csv")

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for weight, density in hp_pairs:
            row: dict = {
                "experiment": args.experiment_name,
                "combination_type": "ties",
                "lora_merge_weight": weight,
                "lora_merge_density": density,
            }

            available = []
            for ds in DATASETS:
                met = data.get((weight, density, ds))
                for metric in METRIC_KEYS:
                    row[f"{ds}_{metric}"] = fmt(met[metric]) if met else ""
                if met:
                    available.append(met)

            for metric in METRIC_KEYS:
                avg = sum(m[metric] for m in available) / len(available) if available else None
                row[f"Average_{metric}"] = fmt(avg)

            writer.writerow(row)

    print(f"Wrote {len(hp_pairs)} rows to {output_path}")


if __name__ == "__main__":
    main()
