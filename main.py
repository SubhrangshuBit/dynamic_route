#!/usr/bin/env python
# coding=utf-8

import os
import sys
import glob
import logging

import yaml
import torch
from datetime import datetime

from lib.data_manager import RadiologyDataset
from lib.model_loader import load_model, trainer_loader, MRIVideoDataset
from utils.utils import CustomStream, load_config


def main(config):
    """Run the program"""
    # Retrieve the pathes of needed hyperparameters
    num_training_epoch = config.get("num_training_epoch")
    dataset_name = config.get("dataset_name")
    dataset_path = config.get("dataset_path").format(dataset_name=dataset_name)
    eval_dataset_path = config.get("eval_dataset_path").format(dataset_name=dataset_name)
    task = config.get("task")


    # Load the model and tokenizer
    print("Start the training process......")
    model, processor = load_model(config)

    # Load training dataset (single file or directory of train JSONs)
    if os.path.isdir(dataset_path):
        json_paths = sorted(glob.glob(os.path.join(dataset_path, "*train*.json")))
        if not json_paths:
            json_paths = sorted(glob.glob(os.path.join(dataset_path, "*.json")))
        if not json_paths:
            raise FileNotFoundError(f"No *train*.json or *.json under {dataset_path}")
        dataset = RadiologyDataset(file_path=json_paths)
        print(f"Loaded {len(dataset)} samples from {len(json_paths)} JSON(s) under {dataset_path}")
    else:
        dataset = RadiologyDataset(file_path=dataset_path)
        print(f"Loaded {len(dataset)} samples from {dataset_path}")

    dataset = MRIVideoDataset(dataset, config, processor)

    trainer = trainer_loader(
        config,
        model=model,
        processor=processor,
        dataset=dataset,
        task=task,
        num_training_epoch=num_training_epoch
    )

    # Start the training process
    if config.get("resume_from_checkpoint", False):
        trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint"))
    else:
        trainer.train()


if __name__ == "__main__":
    # Load the configuration
    config = load_config(file_name="config.yml")
    logs_dir = config.get("logs_save_dir").format(dataset_name=config.get("dataset_name"))
    hf_read_token = config.get("hf_read_token")

    # get the current working directory
    cwd = os.getcwd()

    # print output to the console
    print('\n\nThe current working directory is', cwd, '\n\n')

    # Check out the system assigned GPU id
    count = torch.cuda.device_count()
    print('There are', count, 'GPU/GPUs available!',
          'The devices are:', os.getenv("CUDA_VISIBLE_DEVICES"), '\n')

    # Get the current date and time
    time = datetime.now()

    # Create a subdirectory with the current date
    dir = os.path.join(logs_dir + "train", time.strftime("%Y-%m-%d"))
    os.makedirs(dir, exist_ok=True)

    # Create a log file with the exact time as the file name
    name = time.strftime("%H-%M-%S.log.txt")
    path = os.path.join(dir, name)

    # Configure the logging module to write to the log file
    logging.basicConfig(
        filename=path,
        level=logging.INFO,  # Adjust the log level as needed
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Redirect sys.stdout to the custom stream
    stream = CustomStream(path, sys.stdout)

    sys.stdout = stream
    print(yaml.dump(config, default_flow_style=False), '\n\n')
    main(config=config)
    sys.stdout = sys.__stdout__