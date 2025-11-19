import os
import torch
import pathlib
import medimeta
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from typing import Callable, Optional, Any, Tuple, Dict, List

ROOT = "/projectnb/vkolagrp/sbit/dataset/image_classification/medimeta"  # Set the root directory to the dataset here

def expand_abbreviations(classnames):
    abbreviations = {
        "grade 0: no apparent retinopathy": "grade 0 no apparent retinopathy",
        "grade 1: mild – npdr": "grade 1 mild non-proliferative diabetic retinopathy",
        "grade 2: moderate – npdr": "grade 2 moderate onset non-proliferative diabetic retinopathy",
        "grade 3: severe – npdr": "grade 3 severe onset non-proliferative diabetic retinopathy",
        "grade 4: pdr": "grade 4 proliferative diabetic retinopathy",
    }
    return [abbreviations.get(cls, cls) for cls in classnames]

class MedIMetaBase:
    """
    MedIMeta dataset wrapper.
    """
    
    def __init__(
        self,
        is_train: bool,
        train_preprocess: Callable,
        eval_preprocess: Callable,
        location: str = ROOT,
        batch_size: int = 32,
        num_workers: int = 16,
        domain: str = "dr_regular",
        task: str = "DR level"
    ):
        """
        Args:
            is_train (bool): Whether to load training data.
            preprocess (Callable): Preprocessing function for images.
            location (str): Path to the MedIMeta dataset.
            batch_size (int): Batch size for data loading.
            num_workers (int): Number of worker processes.
            domain (str): Domain name (e.g., 'dr_regular', 'bus', 'mammo_calc').
            task (str): Task name (e.g., 'DR_level', 'case_category', 'pathology').
        """
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.domain = domain
        self.task = task
        
        if is_train:
            self.train_dataset = medimeta.MedIMeta(
                data_path=location,
                dataset_id=self.domain,
                task_name=self.task,
                split="train",
                transform=train_preprocess
            )
            self.train_loader = DataLoader(
                self.train_dataset,
                shuffle=True,
                batch_size=batch_size,
                num_workers=num_workers,
            )
            dataset = self.train_dataset
        else:
            self.val_dataset = medimeta.MedIMeta(
                data_path=location,
                dataset_id=self.domain,
                task_name=self.task,
                split="val",
                transform=eval_preprocess
            )
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=batch_size,
                num_workers=num_workers,
                shuffle=False
            )
            
            self.test_dataset = medimeta.MedIMeta(
                data_path=location,
                dataset_id=self.domain,
                task_name=self.task,
                split="test",
                transform=eval_preprocess
            )
            self.test_loader = DataLoader(
                self.test_dataset,
                batch_size=batch_size,
                num_workers=num_workers,
                shuffle=False
            )
            dataset = self.val_dataset
        
        # Get class names
        idx_to_class = dataset.classes
        self.classnames = [idx_to_class[i].lower() for i in range(len(idx_to_class))]
        self.classnames = expand_abbreviations(self.classnames)


def prepare_train_loaders(config):
    """Prepare training data loaders for MedIMeta."""
    dataset_class = MedIMetaBase(
        is_train=True,
        train_preprocess=config['train_preprocess'],
        eval_preprocess=config['eval_preprocess'],
        location=ROOT,
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        domain=config.get('domain', 'dr_regular'),
        task=config.get('task', 'DR level') 
    )
    loaders = {
        'full': dataset_class.train_loader
    }
    return loaders


def prepare_test_loaders(config):
    """Prepare test data loaders for MedIMeta."""
    dataset_class = MedIMetaBase(
        is_train=False,
        train_preprocess=config['train_preprocess'],
        eval_preprocess=config['eval_preprocess'],
        location=ROOT,
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        domain=config.get('domain', 'dr_regular'),
        task=config.get('task', 'DR level')
    )
    
    loaders = {
        'val': dataset_class.val_loader,
        'test': dataset_class.test_loader,
        'class_names': dataset_class.classnames
    }
    
    return loaders


# Available domains and tasks in MedIMeta
MEDIMETA_DOMAINS = ['dr_regular', 'fundus', 'glaucoma', 'bus', 'mammo_calc', 'mammo_mass']

MEDIMETA_TASKS = {
    'dr_regular': ['DR level'],
    'fundus': ['disease presence'],
    'glaucoma': ['Glaucoma suspect'],
    'bus': ['case category'],
    'mammo_calc': ['pathology'],
    'mammo_mass': ['pathology']
}
