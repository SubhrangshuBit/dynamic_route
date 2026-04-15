"""
Summarize evaluation results for experiment_A (Last 2 layers of Vision)
and experiment_B (All layers of Vision & Lang) into a structured table.

Output is saved as an xlsx file under the results directory.
"""

import json
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).parent.parent / "results"

DATASETS = ["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"]
DATASET_DISPLAY = ["Haemorrhage", "Temporal Atrophy", "Frontal Atrophy"]

EXPERIMENTS = [
    {
        "name": "experiment_A",
        "label": "Last 2 layers of Vision",
        "model_dir": "Qwen3.5-4B_lora=True",
        "checkpoints": [100, 200, 300, 400],
    },
    {
        "name": "experiment_B",
        "label": "All layers of Vision & Lang",
        "model_dir": "Qwen3.5-4B_lora=True",
        "checkpoints": [100, 200, 300],
    },
]

ZERO_SHOT_MODEL_DIR = "Qwen3.5-4B_lora=False"

# (display_name, key_in_metrics)
# key is "overall" or a question_type_id string
QUESTION_SECTIONS = [
    ("Overall", "overall"),
    ("Minimal Pair Discrimination (11)", "11"),
    ("Choice Verification (12)", "12"),
    ("Yes/No (2)", "2"),
    ("Multiple Choice (3)", "3"),
    ("True/False (5)", "5"),
    ("Opposite Statement (Contradiction) (7)", "7"),
]


def load_metrics(path: Path):
    """
    Load qa_metrics.json and return a dict keyed by:
      "overall" -> (accuracy_pct, f1_pct)
      "11", "12", ... -> (accuracy_pct, f1_pct) for each question type_id
    Returns None if file is missing or malformed.
    """
    if not path.exists():
        return None
    try:
        with path.open() as f:
            data = json.load(f)
        summary = data["qa_summary"]
        metrics = {}

        ov = summary["overall"]
        metrics["overall"] = (ov["accuracy"] * 100, ov["macro_f1"] * 100)

        for type_id, type_data in summary.get("per_type", {}).items():
            metrics[type_id] = (
                type_data["accuracy"] * 100,
                type_data["macro_f1"] * 100,
            )
        return metrics
    except (KeyError, json.JSONDecodeError):
        return None


def fmt_val(val):
    """Format a float to 2 decimal places, or return empty string for None."""
    if val is None:
        return ""
    return f"{val:.2f}"


def avg_pair(pairs):
    """
    Average a list of (acc, f1) pairs, skipping Nones.
    Returns ("#DIV/0!", "#DIV/0!") when no valid pairs exist.
    """
    valid = [p for p in pairs if p is not None]
    if not valid:
        return "#DIV/0!", "#DIV/0!"
    avg_acc = sum(p[0] for p in valid) / len(valid)
    avg_f1 = sum(p[1] for p in valid) / len(valid)
    return f"{avg_acc:.2f}", f"{avg_f1:.2f}"


def build_data_row(lora_label, algo_label, per_dataset_metrics, key):
    """
    Build a 10-element list for one data row:
      [lora_label, algo_label, H_acc, H_f1, T_acc, T_f1, F_acc, F_f1, avg_acc, avg_f1]
    per_dataset_metrics: dict dataset -> metrics_dict (or None)
    key: "overall" or question type_id string
    """
    row = [lora_label, algo_label]
    pairs = []
    for dataset in DATASETS:
        m = per_dataset_metrics.get(dataset)
        val = m.get(key) if m is not None else None
        pairs.append(val)
        row.append(fmt_val(val[0]) if val else "")
        row.append(fmt_val(val[1]) if val else "")

    a_acc, a_f1 = avg_pair(pairs)
    row.extend([a_acc, a_f1])
    return row


def main():
    # ------------------------------------------------------------------ #
    # Load all data up front
    # ------------------------------------------------------------------ #
    zero_shot = {}
    for dataset in DATASETS:
        path = (
            RESULTS_DIR
            / "zero_shot"
            / dataset
            / ZERO_SHOT_MODEL_DIR
            / "qa_metrics.json"
        )
        zero_shot[dataset] = load_metrics(path)

    exp_data = {}
    for exp in EXPERIMENTS:
        exp_name = exp["name"]
        exp_data[exp_name] = {}
        for dataset in DATASETS:
            exp_data[exp_name][dataset] = {}
            for ckpt in exp["checkpoints"]:
                path = (
                    RESULTS_DIR
                    / exp_name
                    / dataset
                    / exp["model_dir"]
                    / f"checkpoint_{ckpt}"
                    / "qa_metrics.json"
                )
                exp_data[exp_name][dataset][ckpt] = load_metrics(path)

    # ------------------------------------------------------------------ #
    # Build rows
    # ------------------------------------------------------------------ #
    rows = []

    # Top-level dataset header (spans 2 cols each)
    header_cells = ["Dataset", ""]
    for d in DATASET_DISPLAY:
        header_cells += [d, ""]
    header_cells += ["Average", ""]
    rows.append(header_cells)

    for section_idx, (section_name, key) in enumerate(QUESTION_SECTIONS):
        # Section label row
        rows.append(["", "", section_name] + [""] * 7)

        # Column sub-header row
        if section_idx == 0:
            col_header = (
                ["LoRA location", "Algorithm"]
                + ["Accuracy (%)", "F1-Score (%)"] * 4
            )
        else:
            col_header = (
                ["", ""]
                + ["Accuracy (%)", "F1-Score (%)"] * 4
            )
        rows.append(col_header)

        # Zero-shot row
        rows.append(build_data_row("", "Zero-shot", zero_shot, key))

        # Experiment rows
        for exp in EXPERIMENTS:
            exp_name = exp["name"]
            lora_label = exp["label"]
            for i, ckpt in enumerate(exp["checkpoints"]):
                label = lora_label if i == 0 else ""
                algo = f"Fine-tuned @ {{{ckpt}}}-steps"
                per_ds = {
                    dataset: exp_data[exp_name][dataset][ckpt]
                    for dataset in DATASETS
                }
                rows.append(build_data_row(label, algo, per_ds, key))

    # ------------------------------------------------------------------ #
    # Write xlsx
    # ------------------------------------------------------------------ #
    out_path = RESULTS_DIR / "summary_results.xlsx"
    df = pd.DataFrame(rows)
    df.to_excel(out_path, index=False, header=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
