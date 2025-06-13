import os
import torch
import pandas as pd
import nibabel as nib
from torch.utils.data import Dataset, DataLoader

class OASISDataset(Dataset):
    def __init__(self,
                 name: str,
                 metadata: pd.DataFrame,
                 preprocessor,
                 maxlen: int=None,
                 data_dir: str="./datasets",
                 domain: str=["all", "id", "csid", "ood"],
                 ) -> None:
        # name of dataset
        self.name = name
        # classes (classification task)
        self.classes = {0: "Control", 1: "Dementia"}
        self.num_classes = len(self.classes)
        # image transforms
        self.preprocessor = preprocessor
        # length of dataset or specified number of records
        self.maxlen = maxlen
        # root data directory
        self.data_dir = data_dir
        # data split (domain specified)
        self.domain = domain
        # metadata containing image and patient info
        if self.domain == "all":
            self.metadata = metadata
        else:
            self.metadata = metadata[metadata["DOMAIN"] == self.domain]

    def __len__(self) -> int:
        if self.maxlen is None:
            return len(self.metadata)
        else:
            return min(len(self.metadata), self.maxlen)

    def __getitem__(self, index):
        record = self.metadata.iloc[index] # select patient record
        patient_id = str(record["ID"]) # patient identification id
        print("Pre-processing Patient: ", patient_id)

        # domain: id, csid, ood and split: train, test, val, near, far
        domain_map, split = record["DOMAIN"], record["SPLIT"]
        image_filename = record["IMAGE_FILEPATH"] # path to image file
        if self.data_dir != '' and image_filename.startswith('/'):
            raise RuntimeError('image_name starts with "/"')
        image_path = os.path.join(self.data_dir, image_filename)
        
        # store the sample details
        sample = dict()
        sample['id'] = patient_id
        sample['image_path'] = image_path
        try:
            # image
            image = nib.load(image_path).get_fdata()
            sample['image'] = image
            #FIXME
            # sample['transform_image'] = self.preprocessor(image)
            
            # label
            sample["label"] = int(record["LABEL"])
            
            # generate soft label
            soft_label = torch.Tensor(self.num_classes)
            if sample['label'] < 0:
                soft_label.fill_(1.0 / self.num_classes)
            else:
                soft_label.fill_(0)
                soft_label[sample['label']] = 1
            sample['soft_label'] = soft_label

            # split info
            sample['domain'] = domain_map
            sample['split'] = split
        except Exception as e:
            raise e
        return sample
    
if __name__ == "__main__":
    domain = "id"
    name = "oasis3"
    data_dir = "./datasets"
    oasis_metadata = pd.read_csv(f"{data_dir}/{name}/oasis_metadata.csv")
    max_len=100

    oasis_data = OASISDataset(
        name=name,
        metadata=oasis_metadata,
        maxlen=max_len,
        data_dir=data_dir,
        domain=domain,
    )

    # create dataloader
    val_loader = DataLoader(
        oasis_data,
        batch_size=1, # episodic TTA!
        shuffle=True, # irrelevant 
        num_workers=8, 
        pin_memory=True,
        drop_last=False
    )
    print("=> Number of test samples {} (# classes = {})".format(len(val_loader), len(oasis_data.classes)))