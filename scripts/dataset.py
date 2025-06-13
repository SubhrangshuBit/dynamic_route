import random
from medimeta import MedIMeta
from datasets import load_dataset
import test

DATAPATH = "./data"

def get_dataset(dataset_name, task_name, seed=42):
    """
    Load a dataset from Hugging Face or MedIMeta.

    Args:
        dataset_name (str): The name of the dataset to load.
        task_name (str): The name of the task.
        seed (int): Random seed for reproducibility.

    Returns:
        Dataset: The loaded dataset.
    """
    random.seed(seed)
    if dataset_name in ['dr_regular', 'dr_uwf', 'fundus', 'glaucoma', 'oct']:
        # Load the dataset from MedIMeta
        return MedIMeta(DATAPATH, dataset_name, task_name)
    elif dataset_name == 'MedTrinity-25M':
        # Load the dataset from Hugging Face
        return load_dataset("UCSC-VLAA/MedTrinity-25M", "25M_demo",
                            token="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"
                            )
    else:
        print(f"Dataset {dataset_name} not found.")
        return None
    
def prep_zeroshot_dataset(dataset, split, sample_size: int):
    """
    Prepare the dataset for zero-shot learning.

    Args:
        dataset: The dataset to prepare.
        split: The split of the dataset (train, test, etc.).
        sample_size (int): The number of samples to include in the dataset.

    Returns:
        Dataset: The prepared dataset.
    """
    labels = list(dataset.classes.values())
    if sample_size == -1:
        test_indices = dataset.get_split_indices(split=split)
    elif sample_size <= len(dataset.get_split_indices(split=split)):
        # Sample a subset of the dataset
        test_indices = random.sample(dataset.get_split_indices(split=split), sample_size)
    else:
        raise ValueError("Sample size exceeds the number of available samples.")

    test_imgs = [
        dataset[i][0]
        if dataset[i][0].shape[0] == 3
        else dataset[i][0].repeat(3, 1, 1)
        for i in test_indices
    ]

    test_labels = [
        dataset[i][1] 
        for i in test_indices
    ]
    
    return test_imgs, test_labels, labels