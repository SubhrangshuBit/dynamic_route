#!/usr/bin/env python
# coding=utf-8
"""Write a small, study-stratified subsample of each fold's validation split.

The QA JSONs are exploded — one QA per record, ~9 records per MRI study — so a
fold's ``*_DATA_fold{i}_val.json`` runs to thousands of records (LHMC 5.1 k,
BMC 7.5 k).  Validation in ``lib/trainer.py`` is a full forward pass over that
set at every ``save_steps``, which costs roughly an hour (LHMC) to three hours
(BMC) per eval and makes best-checkpoint selection impractical inside a single
job.  ~1 000 records is ample signal for model selection, so this script writes::

    <root>/<Task>/<PREFIX>_DATA_fold{i}_valsub.json

Selection is **study-level** (whole studies, never a subset of a study's QAs)
and stratified on the same per-study (question-type, answer) profile that
``lib/data/make_kfolds.py`` uses, so the answer mix of the subsample tracks the
full fold.  The fold splits themselves are untouched, so the subsample inherits
their patient-level disjointness from ``*_DATA_fold{i}_train.json``.

Run from the project root, after ``make_kfolds.py``::

    python lib/data/subsample_val.py --dataset clinicalqa --k 3 --target 1000
    python lib/data/subsample_val.py --dataset naccqa --tasks Hemorrhage
"""

import argparse
import random
from pathlib import Path

from sklearn.model_selection import train_test_split

from split import (
    load_json,
    write_json,
    get_pid,
    _patient_strat_key,
    _collapse_rare_strata,
    validate_and_print,
)

# Same layout table as make_kfolds.py: where the task subdirectories live, which
# ones to process, and the split-file prefix ("{task}" expands to the task name).
DATASETS = {
    "naccqa": {
        "root": "dataset/naccqa",
        "tasks": ["Hemorrhage", "TemporalAtrophy", "FrontalAtrophy"],
        "prefix": "NACC",
    },
    "clinicalqa": {
        "root": "dataset/clinicalqa",
        "tasks": ["BMC", "BSH", "LHMC"],
        "prefix": "{task}",
    },
}


def split_path(task_dir: Path, prefix: str, task: str, split: str) -> Path:
    """Resolve ``<task_dir>/<prefix>_DATA_<split>.json`` ('{task}' → task name)."""
    return task_dir / f"{prefix.format(task=task)}_DATA_{split}.json"


def select_patients(pids: list, strat: list, n_keep: int, seed: int) -> set:
    """Pick ``n_keep`` patients, holding the strat-key distribution roughly fixed.

    Rare strata are merged into "other" first — a stratum needs enough members to
    contribute at least one selected patient, otherwise sklearn raises.  If the
    distribution is still too skewed for a stratified draw, falls back to a plain
    shuffle, the same guard idiom as ``make_kfolds.assign_patient_folds``.
    """
    if n_keep >= len(pids):
        return set(pids)

    # Keep only strata large enough that the draw can sample ~1 patient from each.
    min_count = max(2, round(len(pids) / n_keep))
    strat = _collapse_rare_strata(strat, min_count=min_count)
    try:
        kept, _ = train_test_split(pids, train_size=n_keep, stratify=strat, random_state=seed)
    except ValueError:
        kept = list(pids)
        random.Random(seed).shuffle(kept)
        kept = kept[:n_keep]
    return set(kept)


def make_task_subsamples(task: str, k: int, target: int, seed: int, root: Path, prefix: str) -> None:
    task_dir = root / task

    for fold in range(k):
        val_path = split_path(task_dir, prefix, task, f"fold{fold}_val")
        if not val_path.exists():
            raise FileNotFoundError(f"missing {val_path} — run lib/data/make_kfolds.py first")
        records = load_json(val_path)

        by_pid: dict = {}
        for rec in records:
            by_pid.setdefault(get_pid(rec), []).append(rec)
        pids = list(by_pid.keys())
        strat = [_patient_strat_key(by_pid[p]) for p in pids]

        # Records per study are near-uniform (~9), so a patient fraction lands the
        # record count close to the target; the exact size is whatever those
        # studies' QAs add up to.
        n_keep = min(len(pids), max(1, round(target * len(pids) / len(records))))
        kept = select_patients(pids, strat, n_keep, seed)
        sub = [r for r in records if get_pid(r) in kept]

        # The subsample is a subset of the full fold, so the two cannot be passed
        # together (validate_and_print raises on shared IDs).  Report each on its
        # own so the answer distributions can be eyeballed side by side.
        validate_and_print({"val": records}, f"{task} fold{fold} — full")
        validate_and_print({"valsub": sub}, f"{task} fold{fold} — subsample")
        sub_path = split_path(task_dir, prefix, task, f"fold{fold}_valsub")
        write_json(sub_path, sub)
        print(
            f"  Wrote {sub_path.name}: {len(sub)} recs / {len(kept)} studies "
            f"(from {len(records)} recs / {len(pids)} studies)"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="naccqa",
                    help="dataset family to subsample (default: naccqa)")
    ap.add_argument("--k", type=int, default=3, help="number of folds (default: 3)")
    ap.add_argument("--tasks", nargs="+", default=None, help="tasks/cohorts to process (default: all of --dataset)")
    ap.add_argument("--root", default=None, help="directory holding the task subdirectories")
    ap.add_argument("--prefix", default=None,
                    help="split-file prefix; '{task}' expands to the task name")
    ap.add_argument("--target", type=int, default=1000, help="approximate records to keep per fold (default: 1000)")
    ap.add_argument("--seed", type=int, default=42, help="random_state for the study draw (default: 42)")
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    root = Path(args.root or spec["root"])
    prefix = args.prefix or spec["prefix"]
    tasks = args.tasks or spec["tasks"]

    for task in tasks:
        print(f"\n{'=' * 72}\n{task}: subsampling {args.k} fold val splits to ~{args.target} records\n{'=' * 72}")
        make_task_subsamples(task, args.k, args.target, args.seed, root, prefix)


if __name__ == "__main__":
    main()
