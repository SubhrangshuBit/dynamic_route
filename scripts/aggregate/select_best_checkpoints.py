#!/usr/bin/env python3
"""
Print per-step eval performance for every (experiment, dataset, seed) run
and identify the best checkpoint by eval_clinical_balanced_accuracy.

Usage (from project root):
    source dymerge/bin/activate
    python scripts/select_best_checkpoints.py
    python scripts/select_best_checkpoints.py --experiment experiment_E_PGDSteps \
        --datasets Hemorrhage --seeds 0 1 7 42 123
"""

import argparse
import json
import os
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────────
CKPT_METRIC = "eval_clinical_balanced_accuracy"
PROJECT_ROOT = Path("/projectnb/vkolagrp/sbit/dynamic_route")

EXPERIMENTS = {
    "MULTI_TASK": {
        "datasets": ["multitask"],
        "seeds": [0, 1, 7, 42, 123],
    },
    "ALL_LORA": {
        "datasets": ["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"],
        "seeds": [0, 1, 7, 42, 123],
    },
    "experiment_E_PGDSteps": {
        "datasets": ["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"],
        "seeds": [0, 1, 7, 42, 123],
    },
    "GRAM_K5": {
        "datasets": ["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"],
        "seeds": [0, 1, 7, 42, 123],
    },
    "GRAM_K10": {
        "datasets": ["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"],
        "seeds": [0, 1, 7, 42, 123],
    },
}

# ── Checkpoint scanning ────────────────────────────────────────────────────────


def _latest_trainer_state(ckpt_base: Path) -> dict | None:
    """Return trainer_state.json from the highest-numbered checkpoint, or None."""
    if not ckpt_base.is_dir():
        return None
    ckpts = sorted(
        (d for d in ckpt_base.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    for ckpt in reversed(ckpts):
        state_path = ckpt / "trainer_state.json"
        if state_path.exists():
            with open(state_path) as f:
                return json.load(f)
    return None


def _eval_history(state: dict) -> list[dict]:
    """Return list of {step, bacc, acc, f1, loss} dicts from log_history."""
    entries = []
    for e in state.get("log_history", []):
        if CKPT_METRIC not in e:
            continue
        entries.append(
            {
                "step": e["step"],
                "bacc": round(e[CKPT_METRIC] * 100, 2),
                "acc": round(e.get("eval_accuracy", float("nan")) * 100, 2),
                "f1": round(e.get("eval_macro_f1", float("nan")) * 100, 2),
                "loss": round(e.get("eval_loss", float("nan")), 4),
            }
        )
    return entries


def scan(exp_name: str, datasets: list[str], seeds: list[int]) -> list[dict]:
    """Return one dict per (dataset, seed) with full eval history + best step."""
    rows = []
    for ds in datasets:
        for seed in seeds:
            ckpt_base = PROJECT_ROOT / "save_folder" / "checkpoints" / exp_name / ds / f"seed{seed}"
            state = _latest_trainer_state(ckpt_base)

            if state is None:
                rows.append(
                    dict(
                        dataset=ds,
                        seed=seed,
                        current_step=0,
                        max_steps=None,
                        history=[],
                        best_step=None,
                        best_bacc=None,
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
                best_bacc = round(float(best_metric) * 100, 2)
            elif history:
                best = max(history, key=lambda e: e["bacc"])
                best_step, best_bacc = best["step"], best["bacc"]
            else:
                best_step, best_bacc = None, None

            rows.append(
                dict(
                    dataset=ds,
                    seed=seed,
                    current_step=current_step,
                    max_steps=max_steps,
                    history=history,
                    best_step=best_step,
                    best_bacc=best_bacc,
                )
            )
    return rows


# ── Display ────────────────────────────────────────────────────────────────────


def print_all(rows: list[dict], exp_name: str) -> None:
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    seeds = sorted(set(r["seed"] for r in rows))

    print(f"\n{'='*80}")
    print(f"  Experiment: {exp_name}")
    print(f"{'='*80}")

    for ds in datasets:
        ds_rows = {r["seed"]: r for r in rows if r["dataset"] == ds}
        print(f"\n  Dataset: {ds}")
        print(f"  {'─'*76}")

        # ── Per-seed step tables ──────────────────────────────────────────────
        for seed in seeds:
            r = ds_rows.get(seed)
            if r is None:
                continue

            pct = (r["current_step"] / r["max_steps"] * 100) if r["max_steps"] else 0
            status = f"step {r['current_step']}/{r['max_steps'] or '?'} ({pct:.0f}%)"
            print(f"\n  Seed {seed}  |  {status}")

            if not r["history"]:
                print("    (no eval checkpoints yet)")
                continue

            hdr = f"    {'Step':>6}  {'BAcc%':>7}  {'Acc%':>7}  {'F1%':>7}  {'Loss':>8}"
            print(hdr)
            print("    " + "-" * (len(hdr) - 4))
            for e in r["history"]:
                marker = "  ◀ best" if e["step"] == r["best_step"] else ""
                print(
                    f"    {e['step']:>6}  {e['bacc']:>7.2f}  {e['acc']:>7.2f}  {e['f1']:>7.2f}  {e['loss']:>8.4f}{marker}"
                )

        # ── Best-checkpoint summary across seeds ──────────────────────────────
        print(f"\n  Best checkpoint summary for {ds}:")
        print(f"  {'Seed':>6}  {'Best step':>10}  {'Val BAcc%':>10}  {'Progress':>14}")
        print("  " + "-" * 46)
        for seed in seeds:
            r = ds_rows.get(seed, {})
            if not r or r["best_step"] is None:
                print(f"  {seed:>6}  {'—':>10}  {'—':>10}  {'not started':>14}")
            else:
                pct = (r["current_step"] / r["max_steps"] * 100) if r["max_steps"] else 0
                print(f"  {seed:>6}  {r['best_step']:>10}  {r['best_bacc']:>10.2f}  {pct:>13.0f}%")

    print(f"\n{'='*80}\n")


# ── Main ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="experiment_E_PGDSteps")
    parser.add_argument(
        "--datasets", nargs="+", default=None, help="Datasets to scan (default: all for the experiment)"
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None, help="Seeds to scan (default: all for the experiment)"
    )
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    cfg = EXPERIMENTS.get(args.experiment)
    if cfg is None:
        parser.error(f"Unknown experiment '{args.experiment}'. Known: {list(EXPERIMENTS)}")

    datasets = args.datasets or cfg["datasets"]
    seeds = args.seeds or cfg["seeds"]

    rows = scan(args.experiment, datasets, seeds)
    print_all(rows, args.experiment)


if __name__ == "__main__":
    main()
