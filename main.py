#!/usr/bin/env python
# coding=utf-8

import gc
import os
import sys
import logging

import yaml
import torch
from datetime import datetime

from lib.model import load_model
from lib.trainer import trainer_loader, kfold_trainer_loader
from utils.io import CustomStream, load_config, load_dataset, seed_everything


def main(config):
    """Run the training pipeline."""
    dataset_name = config.get("dataset_name")
    train_dataset_path = config.get("train_dataset_path").format(dataset_name=dataset_name)
    val_dataset_path   = config.get("val_dataset_path").format(dataset_name=dataset_name)
    num_training_epoch = config.get("num_training_epoch")
    task = config.get("task")

    print("Starting training...")
    model, processor = load_model(config)

    dataset      = load_dataset(train_dataset_path, config, processor)
    eval_dataset = load_dataset(val_dataset_path, config, processor)

    use_kfold = config.get("use_kfold", False)

    if use_kfold:
        n_splits = config.get("n_splits", 5)
        print(f"Starting {n_splits}-fold cross validation...")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        kfold_trainer_loader(
            config=config,
            processor=processor,
            dataset=dataset,
            labels=getattr(dataset, "path_labels", None),
            task=task,
            num_training_epoch=num_training_epoch,
            n_splits=n_splits,
        )
    else:
        trainer = trainer_loader(
            config,
            model=model,
            processor=processor,
            dataset=dataset,
            labels=getattr(dataset, "path_labels", None),
            task=task,
            eval_dataset=eval_dataset,
            num_training_epoch=num_training_epoch,
        )

        if config.get("resume_from_checkpoint", False):
            trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint"))
        else:
            trainer.train()


if __name__ == "__main__":
    config = load_config(file_name="train_config.yml")
    seed_everything(config.get("seed", 42))
    dataset_name = config.get("dataset_name")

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
    log_path = os.path.join(dir, time.strftime("%H-%M-%S.log.txt"))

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
