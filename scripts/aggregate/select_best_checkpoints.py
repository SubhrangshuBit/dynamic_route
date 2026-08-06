#!/usr/bin/env python3
"""
Print per-step eval performance for every (experiment, dataset, seed) run
and identify the best checkpoint by eval_clinical_balanced_accuracy.

Usage (from project root):
    source dymerge/bin/activate
    python scripts/select_best_checkpoints.py
    python scripts/select_best_checkpoints.py --experiment experiment_name \
        --datasets Hemorrhage --seeds 0 1 7 42 123
"""

import argparse
import json
import os
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────────
CKPT_METRIC = "eval_macro_f1"
PROJECT_ROOT = Path("/projectnb/vkolagrp/sbit/dynamic_route")

EXPERIMENTS = {
    "B1_3CV": {
        "datasets": ["Hemorrhage", "TemporalAtrophy", "Infarcts", "BSH", "BMC", "LHMC"],
        "folds": [0],
    },
    "O1_3CV": {
        "datasets": ["Hemorrhage", "TemporalAtrophy", "Infarcts", "BSH", "BMC", "LHMC"],
        "folds": [0],
    },
}

# ── Checkpoint scanning ────────────────────────────────────────────────────────


def _latest_trainer_state(ckpt_base: Path) -> dict | None:
    """Return trainer_state.json from the highest-numbered checkpoint, or None."""
    if not ckpt_base.is_dir():
        return None
    ckpts = sorted(
        (d for d in ckpt_base.iterdir() if d.is_dir() and d.name.startswith("checkpoint-") and "souped" not in d.name),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    for ckpt in reversed(ckpts):
        state_path = ckpt / "trainer_state.json"
        if state_path.exists():
            with open(state_path) as f:
                return json.load(f)
    return None


def _eval_history(state: dict) -> list[dict]:
    """Return list of {step, mcc, acc, f1, loss} dicts from log_history."""
    entries = []
    for e in state.get("log_history", []):
        if CKPT_METRIC not in e:
            continue
        entries.append(
            {
                "step": e["step"],
                "mcc": round(e[CKPT_METRIC], 2),
                "acc": round(e.get("eval_accuracy", float("nan")) * 100, 2),
                "f1": round(e.get("eval_macro_f1", float("nan")) * 100, 2),
                "loss": round(e.get("eval_loss", float("nan")), 4),
            }
        )
    return entries


def scan(exp_name: str, datasets: list[str], folds: list[int]) -> list[dict]:
    """Return one dict per (dataset, seed) with full eval history + best step."""
    rows = []
    for ds in datasets:
        for fold in folds:
            ckpt_base = PROJECT_ROOT / "save_folder" / "checkpoints" / exp_name / ds / f"fold{fold}"
            state = _latest_trainer_state(ckpt_base)

            if state is None:
                rows.append(
                    dict(
                        dataset=ds,
                        fold=fold,
                        current_step=0,
                        max_steps=None,
                        history=[],
                        best_step=None,
                        best_mcc=None,
                    )
                )
                continue

            history = _eval_history(state)
            current_step = state.get("global_step", 0)
            max_steps = state.get("max_steps")

            # Best from trainer's own tracking (most reliable)
            best_ckpt_str = state.get("best_model_checkpoint", "")
            best_metric = state.get("best_metric")
            if best_ckpt_str and best_metric is not None:
                best_step = int(Path(best_ckpt_str).name.split("-")[-1])
                best_mcc = round(float(best_metric) * 100, 2)
            elif history:
                best = max(history, key=lambda e: e["mcc"])
                best_step, best_mcc = best["step"], best["mcc"]
            else:
                best_step, best_mcc = None, None

            rows.append(
                dict(
                    dataset=ds,
                    fold=fold,
                    current_step=current_step,
                    max_steps=max_steps,
                    history=history,
                    best_step=best_step,
                    best_mcc=best_mcc,
                )
            )
    return rows


# ==== Display ====


def print_all(rows: list[dict], exp_name: str) -> None:
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    folds = sorted(set(r["fold"] for r in rows))

    print(f"\n{'='*80}")
    print(f"  Experiment: {exp_name}")
    print(f"{'='*80}")

    for ds in datasets:
        ds_rows = {r["fold"]: r for r in rows if r["dataset"] == ds}
        print(f"\n  Dataset: {ds}")
        print(f"  {'─'*76}")

        # ── Per-seed step tables ──────────────────────────────────────────────
        for fold in folds:
            r = ds_rows.get(fold)
            if r is None:
                continue

            pct = (r["current_step"] / r["max_steps"] * 100) if r["max_steps"] else 0
            status = f"step {r['current_step']}/{r['max_steps'] or '?'} ({pct:.0f}%)"
            print(f"\n  Fold {fold}  |  {status}")

            if not r["history"]:
                print("    (no eval checkpoints yet)")
                continue

            hdr = f"    {'Step':>6}  {'mcc%':>7}  {'Acc%':>7}  {'F1%':>7}  {'Loss':>8}"
            print(hdr)
            print("    " + "-" * (len(hdr) - 4))
            for e in r["history"]:
                marker = "  ◀ best" if e["step"] == r["best_step"] else ""
                print(
                    f"    {e['step']:>6}  {e['mcc']:>7.2f}  {e['acc']:>7.2f}  {e['f1']:>7.2f}  {e['loss']:>8.4f}{marker}"
                )

        # ── Best-checkpoint summary across seeds ──────────────────────────────
        print(f"\n  Best checkpoint summary for {ds}:")
        print(f"  {'Seed':>6}  {'Best step':>10}  {'Val mcc%':>10}  {'Progress':>14}")
        print("  " + "-" * 46)
        for fold in folds:
            r = ds_rows.get(fold, {})
            if not r or r["best_step"] is None:
                print(f"  {fold:>6}  {'—':>10}  {'—':>10}  {'not started':>14}")
            else:
                pct = (r["current_step"] / r["max_steps"] * 100) if r["max_steps"] else 0
                print(f"  {fold:>6}  {r['best_step']:>10}  {r['best_mcc']:>10.2f}  {pct:>13.0f}%")

    print(f"\n{'='*80}\n")


# ── Main ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="experiment_E_PGDSteps")
    parser.add_argument(
        "--datasets", nargs="+", default=None, help="Datasets to scan (default: all for the experiment)"
    )
    parser.add_argument(
        "--folds", nargs="+", type=int, default=None, help="Seeds to scan (default: all for the experiment)"
    )
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    cfg = EXPERIMENTS.get(args.experiment)
    if cfg is None:
        parser.error(f"Unknown experiment '{args.experiment}'. Known: {list(EXPERIMENTS)}")

    datasets = args.datasets or cfg["datasets"]
    folds = args.folds or cfg["folds"]

    rows = scan(args.experiment, datasets, folds)
    print_all(rows, args.experiment)


if __name__ == "__main__":
    main()
