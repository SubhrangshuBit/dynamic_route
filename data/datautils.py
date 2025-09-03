import os
import pandas as pd
from medimeta import MedIMeta
from data.bmc import BMCDataset
from .imagenet_prompts import *
from .imagenet_variants import *
from data.oasis import OASISDataset
import torchvision.datasets as datasets

ID_to_DIRNAME = {
    # Natural image benchmark
    'I': 'imagenet',
    'A': 'imagenet-a',
    'K': 'imagenet-sketch',
    'eurosat': 'eurosat',
    # In-house benchmark
    'bmc': 'BMC',
    'oasis3': 'OASIS3',
    # MedIMeta benchmark
    'dr_regular': 'medimeta',
    'dr_uwf': 'medimeta',
    'fundus': 'medimeta',
    'glaucoma': 'medimeta',
    'bus': 'medimeta',
    'mammo_calc': 'medimeta',
    'mammo_mass': 'medimeta',
}

def build_dataset(set_id, transform, data_root, 
                  mode='id', 
                  split="test",
                  few_shot=None,
                  seed=0,
                  ):
    #TODO: Add few-shot capability in imagenet dataset
    if set_id == 'I':
        # ImageNet validation set
        testdir = os.path.join(os.path.join(data_root, ID_to_DIRNAME[set_id]), 'val')
        testset = datasets.ImageFolder(testdir, transform=transform)
    
    # natural distribution shifts datasets
    elif set_id in ['A', 'K', 'R', 'V']:
        testdir = os.path.join(data_root, ID_to_DIRNAME[set_id])
        testset = datasets.ImageFolder(testdir, transform=transform)
    
    # medical imaging datasets
    elif ID_to_DIRNAME[set_id] == 'medimeta':
        testdir = os.path.join(data_root, ID_to_DIRNAME[set_id])
        testset = MedIMeta(data_path=testdir, 
                           dataset_id=set_id,
                           task_name=' '.join(mode.split('_')),  # DR level
                           transform=transform,
                           split=split,
                           n_shots=few_shot,
                           few_shot_seed=seed,
                           )
    # oasis3
    elif set_id == 'oasis3':
        testdir = os.path.join(data_root, ID_to_DIRNAME[set_id])
        testset = OASISDataset(
            name=set_id,
            metadata=pd.read_csv(f"{testdir}/{set_id}_metadata.csv"),
            data_dir=data_root,
            preprocessor=transform,
            domain=mode # id, csid, ood
        )

    # bmc
    elif set_id == 'bmc':
        #FIXME: Bring to a single place
        # testdir = os.path.join(data_root, ID_to_DIRNAME[set_id])
        testset = BMCDataset(
            name=set_id,
            metadata=pd.read_csv("/projectnb/vkolagrp/projects/neurovlm/data/BMC_processed.csv"),
            data_dir="/projectnb/vkolagrp/datasets/BMC_1000/processed",
            preprocessor=transform,
            domain=mode, # T1, T2, FLAIR, DWI, SWI, OTHER
            text_fields=[
                'ID', 'Age', 'Body Part', 'Additional Notes', 
                'EXAMINATION', 'HISTORY', 'PER_EMR', 'COMPARISON', 'TECHNIQUE', 'INDICATION'
                ],
        )
        
    return testset


def prepare_imagenet_classnames(set_id, imagenet_classes):
    assert set_id in ['A', 'R', 'K', 'V', 'I']

    classnames_all = imagenet_classes
    classnames = []
    if set_id in ['A', 'R', 'V']:
        label_mask = eval("imagenet_{}_mask".format(set_id.lower()))
        if set_id == 'R':
            for i, m in enumerate(label_mask):
                if m:
                    classnames.append(classnames_all[i])
        else:
            classnames = [classnames_all[i] for i in label_mask]
    else:
        classnames = classnames_all
    return classnames

def prepare_medimeta_classnames(set_id, dataset):
    assert ID_to_DIRNAME[set_id] == 'medimeta'
    classnames = []
    if set_id in ['dr_regular', 'dr_uwf']:
        classnames = [v.split(": ")[1].replace('NPDR', 'Nonproliferative Diabetic Retinopathy').replace('PDR', 'Proliferative Diabetic Retinopathy').lower() 
                      for v in dataset.classes.values()]
    else:
        classnames = [v.lower() for v in dataset.classes.values()]

    classnames = [v.replace("–", "").replace("  ", " ") for v in classnames]
    assert len(classnames) > 0, "No class names found"
    return classnames