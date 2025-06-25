import os
from data.augs import get_transforms
from data.datautils import build_dataset

def prepare_dataset(tta_module, # model
                    set_id, # dataset identifier
                    num_views, # number of augmented views
                    resolution, # crop resolution of augmented views 
                    dataset_mode, # dataset specific task: Binary/Ordinal/Multi-class classification
                    split="test", # train/val/test split
                    few_shot=None, # few-shot version of dataset
                    seed=0, # few-shot related seed
                    ):
    # main data directory
    data_folder = os.getenv('DATASET_DIR', './datasets')
    # dataset and model specific transformations
    data_transform = get_transforms(tta_module, set_id, resolution, num_views=num_views)
    # build dataset
    dataset = build_dataset(set_id, data_transform, data_folder, 
                            mode=dataset_mode, 
                            split=split,
                            few_shot=few_shot,
                            seed=seed,
                            )
    return dataset
