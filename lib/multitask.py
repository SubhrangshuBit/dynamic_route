# coding=utf-8
"""Multi-task dataset: combine all per-task NACC splits into a single dataloader."""

import os
from torch.utils.data import ConcatDataset

from lib.dataset import RadiologyDataset
from lib.trainer import MRIVideoDataset


class MultitaskDataset(ConcatDataset):
    """ConcatDataset that also exposes merged path_labels for weighted sampling."""

    def __init__(self, datasets):
        super().__init__(datasets)
        self.path_labels = []
        # Per-task label lists kept separate so trainer_loader can compute
        # per-task inverse-frequency weights (use_multitask=True in config).
        self.task_path_labels: list[list] = []
        for ds in datasets:
            labels = getattr(ds, "path_labels", None) or []
            self.path_labels.extend(labels)
            self.task_path_labels.append(list(labels))


def load_multitask_dataset(
    base_dir: str, split: str, config, processor, augment: bool = False
) -> MultitaskDataset:
    """
    Load NACC_DATA_{split}.json from task subdirectories under base_dir and
    return them as a single concatenated MultitaskDataset.

    Args:
        base_dir: Root directory containing one sub-folder per task
                  (e.g. dataset/naccqa/).
        split: Dataset split — "train", "val", or "test".
        config: Training config dict (passed through to MRIVideoDataset).
                "multitask_tasks" (optional list of folder names) restricts
                which tasks are loaded; omit or set to null to load all.
        processor: VLM processor (passed through to MRIVideoDataset).
        augment: Enable train-time volume augmentation (keep False for val/test).

    Returns:
        MultitaskDataset combining all tasks for the given split.
    """
    aug_params = config.get("augment_params")
    allowed = set(config.get("multitask_tasks") or [])
    task_dirs = sorted(
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d)) and (not allowed or d in allowed)
    )

    datasets = []
    for task in task_dirs:
        json_path = os.path.join(base_dir, task, f"NACC_DATA_{split}.json")
        if not os.path.exists(json_path):
            print(f"[multitask] {task}: no {split} split found, skipping")
            continue
        raw = RadiologyDataset(file_path=json_path, augment=augment, aug_params=aug_params)
        ds = MRIVideoDataset(raw, config, processor)
        print(f"[multitask] {task}/{split}: {len(ds)} samples")
        datasets.append(ds)

    if not datasets:
        raise FileNotFoundError(f"No task splits found under {base_dir!r} for split={split!r}")

    combined = MultitaskDataset(datasets)
    print(f"[multitask] Total {split} samples: {len(combined)}")
    return combined
