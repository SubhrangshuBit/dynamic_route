import os
import ast
import pandas as pd
import nibabel as nib
from torch.utils.data import Dataset, DataLoader

class BMCDataset(Dataset):
    def __init__(self,
                 name: str,
                 metadata: pd.DataFrame,
                 preprocessor,
                 text_fields: list,
                 maxlen: int=None,
                 data_dir: str="/projectnb/vkolagrp/datasets/",
                 domain: str=['T1', 'T2', 'FLAIR', 'T2_GRE', 'SWI', 'DTI', 'DWI', 'MRA', 'OTHER'],
                 ) -> None:
        # name of the dataset
        self.name = name
        #TODO reports (radiology report generation task)
        self.text_fields = text_fields
        # image transforms
        self.preprocessor = preprocessor
        # length of dataset or specified number of records
        self.maxlen = maxlen
        # root data directory
        self.data_dir = data_dir
        # data split (MRI sequence specified)
        self.domain = domain
        # metadata containing image and patient info
        self.metadata = metadata

    def __len__(self) -> int:
        if self.maxlen is None:
            return len(self.metadata)
        else:
            return min(len(self.metadata), self.maxlen)

    def __getitem__(self, idx):# -> dict[str, Any]:
        record = self.metadata.iloc[idx] # select patient record
        patient_id = str(record['ID']) # patient identification id
        print("Processing Patient: ", patient_id)

        # domain: T1, T2, FLAIR, DWI
        modality_map = ast.literal_eval(record['ImageModalities'])
        image_filename = modality_map.get(self.domain, []) # path to image file
        image_dir = os.path.join(self.data_dir, patient_id)

        # store the sample details
        sample = dict()
        sample['id'] = patient_id
        sample['image_path'] = image_filename
        try:
            # image
            images = self.aggregate_images(image_filename, image_dir)
            sample['image'] = images
            #FIXME
            # sample['transform_image'] = {domain: self.preprocessor(image) for domain, image in images.items()}

            # context
            sample['context'] = self.preprocess_context(record)

            # findings report
            sample['findings'] = record.get("FINDINGS", "")

            # split info
            sample['domain'] = self.domain
            sample['split'] = record.get("split", "")
        except Exception as e:
            raise e
        return sample
    
    # --- Dataset specific utility functions --- #
    def preprocess_context(self, 
                           record
                           ) -> str:
        """Fetch additional context for input image

        Args:
            record (_type_): _description_

        Returns:
            str: patient context
        """
        context_fields = []
        for field in self.text_fields:
            if field == "ID":
                continue
            value = str(record.get(field, "")).strip()
            if value:  # Skip empty values
                context_fields.append(f"{field.upper()}: {value}")
        return "\n".join(context_fields)
    
    def aggregate_images(self,
                         file_list: list, 
                         id_folder: str,
                         ) -> dict:
        """Aggregate multiple NIfTI files into a single tensor per modality.

        Args:
            file_list (list): List of image filenames
            id_folder (str): Patient folder containing images

        Returns:
            dict: modality image array maps 
        """
        images = {}
        for i, fname in enumerate(file_list):
            path = os.path.join(id_folder, fname)
            if os.path.exists(path):
                try:
                    img = nib.load(path).get_fdata()
                    images[f"{self.domain}_{i+1}"] = img
                except Exception as e:
                    print(f"Error loading {path}: {e}")
        return images  

if __name__ == "__main__":
    domain = "T1"
    name = "bmc_mri"
    data_dir = "/projectnb/vkolagrp/datasets/BMC_1000/processed"
    bmc_metadata = pd.read_csv("/projectnb/vkolagrp/projects/neurovlm/data/BMC_processed.csv")
    max_len = 100
    text_fields=['ID', 'Age', 'Body Part', 'Additional Notes', 
                 'EXAMINATION', 'HISTORY', 'PER_EMR', 'COMPARISON', 'TECHNIQUE', 'INDICATION'
                ]

    bmc_data = BMCDataset(
        name=name,
        metadata=bmc_metadata,
        maxlen=max_len,
        data_dir=data_dir,
        domain=domain,
        text_fields=text_fields,
    )

    # create dataloader
    val_loader = DataLoader(
        bmc_data,
        batch_size=1, # episodic TTA!
        shuffle=True, # irrelevant 
        num_workers=8, 
        pin_memory=True,
        drop_last=False
    )
    print("=> Number of test samples {}".format(len(val_loader)))