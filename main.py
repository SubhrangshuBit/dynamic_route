#!/usr/bin/env python
# coding=utf-8

import os
import sys
import logging

import yaml
import torch
from datetime import datetime

from lib.model import load_model
from lib.trainer import trainer_loader
from utils.io import CustomStream, load_config, load_dataset, seed_everything


def main(config):
    """Run the training pipeline."""
    dataset_name = config.get("dataset_name")
    num_training_epoch = config.get("num_training_epoch")

    print("Starting training...")
    model, processor = load_model(config)

    use_multitask = config.get("use_multitask", False)

    if use_multitask:
        from lib.multitask import load_multitask_dataset

        base_dir = config.get("multitask_base_dir", "dataset/naccqa")
        print(f"Multi-task training: loading all tasks from {base_dir}")
        dataset = load_multitask_dataset(base_dir, "train", config, processor)
        eval_dataset = load_multitask_dataset(
            base_dir, "val", config, processor
        )
    else:
        train_dataset_path = config.get("train_dataset_path").format(
            dataset_name=dataset_name
        )
        val_dataset_path = config.get("val_dataset_path").format(
            dataset_name=dataset_name
        )
        dataset = load_dataset(train_dataset_path, config, processor)
        eval_dataset = load_dataset(val_dataset_path, config, processor)

    trainer = trainer_loader(
        model=model,
        config=config,
        processor=processor,
        dataset=dataset,
        eval_dataset=eval_dataset,
        num_training_epoch=num_training_epoch,
    )

    if config.get("resume_from_checkpoint", False):
        trainer.train(
            resume_from_checkpoint=config.get("resume_from_checkpoint")
        )
    else:
        trainer.train()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides train_config.yml)",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="Dataset name (overrides train_config.yml)",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment name (overrides train_config.yml)",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="K-fold index. Resolves ${fold} in the config (overrides train_config.yml)",
    )
    cli_args, _ = parser.parse_known_args()
    overrides = {}
    if cli_args.seed is not None:
        overrides["seed"] = cli_args.seed
    if cli_args.dataset_name is not None:
        overrides["dataset_name"] = cli_args.dataset_name
    if cli_args.experiment_name is not None:
        overrides["experiment_name"] = cli_args.experiment_name
    if cli_args.fold is not None:
        overrides["fold"] = cli_args.fold

    config = load_config(
        file_name=f"configs/train/{overrides['dataset_name']}_train_config.yml",
        overrides=overrides if overrides else None,
    )
    seed_everything(config.get("seed", 42))
    dataset_name = config.get("dataset_name")

    if str(config.get("log_save_platform") or "none").lower() == "wandb":
        import wandb

        wandb.init(
            project=config.get("wandb_project", "dynamic_route"),
            name=config.get("wandb_run_name", dataset_name),
            config=config,
        )

    logs_dir = config.get("logs_save_dir").format(dataset_name=dataset_name)

    cwd = os.getcwd()
    print(f"\nWorking directory: {cwd}\n")
    count = torch.cuda.device_count()
    print(f"GPUs available: {count} ({os.getenv('CUDA_VISIBLE_DEVICES')})\n")

    time = datetime.now()
    dir = os.path.join(logs_dir + "train", time.strftime("%Y-%m-%d"))
    os.makedirs(dir, exist_ok=True)
    log_path = os.path.join(dir, time.strftime("%H-%M-%S.log"))

    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sys.stdout = CustomStream(log_path, sys.stdout)
    print(yaml.dump(config, default_flow_style=False), "\n")
    main(config=config)
    sys.stdout = sys.__stdout__
