import os
import ast
import nibabel as nib
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import zoom
import ast

def resample(img: np.ndarray) -> np.ndarray:
    """
    Resample a 3D image to shape (128, 128, T), where T = rescaled depth.
    """
    h, w, d = img.shape
    zoom_factors = (64 / h, 64 / w, 1)  
    resized = zoom(img, zoom_factors, order=1) 
    return resized

def load_nii_image(file_path: str) -> np.ndarray:
    """Load NIfTI image and return as numpy array."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file: {file_path}")
    return nib.load(file_path).get_fdata()

def aggregate_images(file_list: list, id_folder: str) -> np.ndarray:
    """Aggregate multiple NIfTI files into a single tensor per modality."""
    images = []
    for fname in file_list:
        path = os.path.join(id_folder, fname)
        if os.path.exists(path):
            try:
                img = load_nii_image(path)
                if img.ndim == 4:
                    for i in range(img.shape[3]):
                        subvolume = img[...,i]
                        subvolume = resample(subvolume)
                        images.append(subvolume)
                else:
                    # print(img.shape)
                    img = resample(img)
                    images.append(img)
            except Exception as e:
                print(f"Error loading {path}: {e}")
    if images:
        stacked = np.concatenate(images, axis=2)
        return stacked[None, ...]



class NACCDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_root: str,
        text_fields: list,
        modalities: list,
    ):
        self.df = dataframe
        self.image_root = image_root
        self.text_fields = text_fields
        self.modalities = modalities

    def __len__(self):
        return len(self.df)
    
    def preprocess_context(self, df_row):
        
        parts = []
        for field in self.text_fields:
            if field == "NACCID":
                continue
            if field == "NACCAGE":
                field = "AGE"
            value = str(df_row.get(field, "")).strip()
            if value:  # Skip empty values
                parts.append(f"{field.upper()}: {value}")
        return " ".join(parts)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        patient_id = str(row['NACCID'])

        # print("Processing Patient: ", patient_id)
        modality_map = ast.literal_eval(row['filenames'])

        modality_images = {}
        for modality in self.modalities:
            file_list = modality_map.get(modality, [])
            # id_path = os.path.join(self.image_root, patient_id)

            # print("Processing Modality: ", modality)

            imgs = aggregate_images(file_list, self.image_root)

            if imgs is not None and imgs.any():
                modality_images[modality] = torch.tensor(imgs, dtype=torch.float32)
                

        if len(modality_images.keys()) > 0:
            text_input = self.preprocess_context(row)

            findings = row.get("findings", "")

            return {
                "id": patient_id,
                "context": text_input,
                "image": modality_images,
                "findings": findings
        }
        else:
            print(f"No images found for ID {patient_id}, skipping.")
            idx += 1

       
if __name__ == "__main__":
    nacc_df = pd.read_csv("/projectnb/vkolagrp/projects/neurovlm/data/NACC_MRIFINDINGS_T1only_split.csv")
    nacc_df = nacc_df[nacc_df['filenames'] != '{}']
    nacc_df = nacc_df[nacc_df['findings'].notna()]
    nacc_df = nacc_df[nacc_df['filenames'].notna()]


    nacc_df = nacc_df[nacc_df['filenames'].apply(
        lambda x: 'T1' in ast.literal_eval(x) if isinstance(x, str) else False
    )]

    # image_root_path = "raw/" if stripped == "" else "skullstripped/" if stripped == "_stripped" else "skullstripped_registered_MNI/" if stripped == "_stripped_MNI"

    dataset = NACCDataset(
        dataframe=nacc_df,
        image_root="/projectnb/vkolagrp/datasets/NACC/MRI/raw/",
        text_fields=["NACCID", "NACCAGE", "SEX"],
        modalities=['T1']
    )

    sample = dataset[0]
    print("ID:", sample["id"])
    print("Text:", sample["context"])
    print("Image shape:", sample["image"].keys())
    print("Image shape:", sample["image"]['T1'].shape)
    # print("Image shape:", sample["image"]['T2'].shape)
    # print("Findings:", sample["findings"])