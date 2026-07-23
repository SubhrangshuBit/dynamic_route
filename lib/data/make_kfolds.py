#!/usr/bin/env python
# coding=utf-8
"""Generate patient-stratified K-fold train/val splits for the QA task datasets.

Covers both dataset families:

* ``naccqa``     — the NACC-QA tasks (Hemorrhage, TemporalAtrophy, FrontalAtrophy),
  whose split files are prefixed ``NACC_DATA_``.
* ``clinicalqa`` — the clinical cohorts (BMC, BSH, LHMC), whose split files are
  prefixed with the cohort name (``BMC_DATA_``, ``BSH_DATA_``, ``LHMC_DATA_``).

Folds are cut over the ``train ∪ val`` pool only; the held-out ``*_DATA_test.json``
is left untouched so every per-task and cross-task-merge evaluation stays
comparable on the same fixed test set.

Splitting is patient-level (leakage-safe, grouped by ``get_pid`` — the same unit
lib/data/split.py uses) and stratified on the per-patient (question-type, answer)
profile, so the rare abnormal classes (FrontalAtrophy ~2.9 %, Hemorrhage ~5.4 %)
stay proportionally represented in every fold.

For each task and each fold ``i`` this writes::

    <root>/<Task>/<PREFIX>_DATA_fold{i}_train.json   # the other K-1 folds
    <root>/<Task>/<PREFIX>_DATA_fold{i}_val.json     # fold i (held-out)

Run from the project root::

    python lib/data/make_kfolds.py                          # naccqa (default)
    python lib/data/make_kfolds.py --dataset clinicalqa     # BMC / BSH / LHMC
    python lib/data/make_kfolds.py --k 3 --tasks Hemorrhage FrontalAtrophy --seed 42
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold

from split import (
    load_json,
    write_json,
    get_pid,
    _patient_strat_key,
    _collapse_rare_strata,
    validate_and_print,
)

# Per-dataset defaults: where the task subdirectories live, which ones to fold,
# and the split-file prefix.  "{task}" in a prefix expands to the task name, so
# the clinical cohorts get BMC_DATA_*.json / BSH_DATA_*.json / LHMC_DATA_*.json.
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


def load_pool(task_dir: Path, prefix: str, task: str) -> list:
    """Read train + val JSON (test excluded) and return the pooled record list."""
    records: list = []
    for split in ("train", "val"):
        path = split_path(task_dir, prefix, task, split)
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        records.extend(load_json(path))
    return records


def assign_patient_folds(pids: list, strat: list, k: int, seed: int) -> list:
    """Assign each patient a fold index in ``[0, k)``.

    Stratifies over the collapsed per-patient strat keys so class balance is
    preserved across folds.  Strata smaller than ``k`` are merged into ``"other"``
    (StratifiedKFold needs >= k members per class); if the distribution is still
    too skewed, falls back to a plain KFold — the same guard used by
    ``lib.data.split.patient_split_stratified``.
    """
    strat = _collapse_rare_strata(strat, min_count=k)
    X = np.zeros(len(pids))
    try:
        folds = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X, strat))
    except ValueError:
        folds = list(KFold(n_splits=k, shuffle=True, random_state=seed).split(X))

    fold_of = [-1] * len(pids)
    for fold_idx, (_, val_idx) in enumerate(folds):
        for i in val_idx:
            fold_of[i] = fold_idx
    return fold_of


def make_task_folds(task: str, k: int, seed: int, root: Path, prefix: str) -> None:
    task_dir = root / task
    records = load_pool(task_dir, prefix, task)

    # Group records by patient, then build one stratification key per patient.
    by_pid: dict = {}
    for rec in records:
        by_pid.setdefault(get_pid(rec), []).append(rec)
    pids = list(by_pid.keys())
    strat = [_patient_strat_key(by_pid[p]) for p in pids]

    fold_of = assign_patient_folds(pids, strat, k, seed)
    pid_fold = dict(zip(pids, fold_of))

    print(f"\n{'=' * 72}\n{task}: {len(records)} records / {len(pids)} patients → {k} folds\n{'=' * 72}")

    for fold in range(k):
        val_recs = [r for r in records if pid_fold[get_pid(r)] == fold]
        train_recs = [r for r in records if pid_fold[get_pid(r)] != fold]
        # Prints per-split record/patient counts + answer distribution and asserts
        # train/val patient disjointness (raises on any ID overlap).
        validate_and_print({"train": train_recs, "val": val_recs}, f"{task} fold{fold}")
        train_path = split_path(task_dir, prefix, task, f"fold{fold}_train")
        val_path = split_path(task_dir, prefix, task, f"fold{fold}_val")
        write_json(train_path, train_recs)
        write_json(val_path, val_recs)
        print(f"  Wrote {train_path.name}: {len(train_recs)} recs  |  {val_path.name}: {len(val_recs)} recs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="naccqa",
                    help="dataset family; sets the defaults for --root/--tasks/--prefix (default: naccqa)")
    ap.add_argument("--k", type=int, default=3, help="number of folds (default: 3)")
    ap.add_argument("--tasks", nargs="+", default=None, help="tasks/cohorts to fold (default: all of --dataset)")
    ap.add_argument("--root", default=None, help="directory holding the task subdirectories")
    ap.add_argument("--prefix", default=None,
                    help="split-file prefix, '{task}' expands to the task name (e.g. NACC → NACC_DATA_fold0_train.json)")
    ap.add_argument("--seed", type=int, default=42, help="random_state for the fold split (default: 42)")
    args = ap.parse_args()

    defaults = DATASETS[args.dataset]
    root = Path(args.root or defaults["root"])
    prefix = args.prefix or defaults["prefix"]
    tasks = args.tasks or defaults["tasks"]

    for task in tasks:
        make_task_folds(task, args.k, args.seed, root, prefix)


if __name__ == "__main__":
    main()
