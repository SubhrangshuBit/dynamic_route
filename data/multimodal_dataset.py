import os
import re
import ast
import json
import torch
import random
import numpy as np
import pandas as pd
import torch.nn.functional as F

from typing import *
from icecream import ic
from operator import itemgetter
from collections import defaultdict
from torch.utils.data import Dataset
from transforms import SeededTransform, transformsFuncd


DATA_ROOTS = {
    'NACC': '/projectnb/vkolagrp/datasets/NACC/MRI/',
    'ABVIB': '/projectnb/vkolagrp/datasets/ABVIB/MRI/',
    'BMC': '/projectnb/vkolagrp/sbit/neurovlm/data/BMC/',
    'OASIS': '/projectnb/vkolagrp/sbit/neurovlm/data/OASIS/',
    'ADNI': '/projectnb/vkolagrp/datasets/ALL_ADNI_LONIdownload/MRI/',
    'ALL': '',
}

DATA_JSONS = {
    'NACC': '/projectnb/vkolagrp/projects/neurovlm/data/modalities1.json',
    'ABVIB': '/projectnb/vkolagrp/projects/neurovlm/data/modalitiesABVIB.json',
    'ADNI': '/projectnb/vkolagrp/projects/neurovlm/data/modalitiesADNI.json',
    'ALL': '/projectnb/vkolagrp/projects/neurovlm/data/modalities.json',
}

DEMOGRAPHICS_DICT = {
    'SEX': {'ABVIB': 'SEX', 'ADNI': 'Sex', 'NACC': 'SEX', 'BMC': 'SEX'},
    'AGE': {'ABVIB': 'AGE', 'ADNI': 'Age', 'NACC': 'NACCAGE', 'BMC': 'AGE'},
}

class MultimodalImageTextContrastiveDataset(Dataset):
    def __init__(self, 
                 cohort: str, 
                 img_modal=None, 
                 json_file=None, 
                 acq_type=['2D', '3D'], 
                 stripped: str=["", "_stripped", "_stripped_MNI", "_stripped_MNI_seg"], 
                 exclude=None, 
                 random_masking=False, 
                 transform=None) -> str:
        """Create a multi-modal dataset

        Args:
            cohort (str): name of cohort
            img_modal (_type_, optional): specific imaging modality. Defaults to None.
            json_file (_type_, optional): related modalities available. Defaults to None.
            acq_type (list, optional): acquisition type. Defaults to ['2D', '3D'].
            stripped (str, optional): skull stripping. Defaults to "".
            exclude (_type_, optional): exclusion of specifics. Defaults to None.
            random_masking (bool, optional): masking strategy. Defaults to False.
            transform (_type_, optional): image transforms as preprocessings. Defaults to None.
        """
        super().__init__()
        self.cohort = cohort
        self.img_modal = img_modal
        self.json_file = DATA_JSONS[self.cohort] if not json_file else json_file
        self.acq_type = acq_type
        self.stripped = stripped
        self.exclude = exclude
        self.random_masking = random_masking
        self.transform = transform
        self.img_size = 128
        self.modal_dict = defaultdict(list)
        self.modal_json = json.load(open(self.json_file, 'r'))
        self.rootdir = DATA_ROOTS[self.cohort]
        self.rootdir += "raw/" if stripped == "" else "skullstripped/" if stripped == "_stripped" else \
                        "skullstripped_registered_MNI/" if stripped == "_stripped_MNI" else \
                        "segmentations/" if stripped == "_stripped_MNI_seg" else ""

        
        return "Initialized."
    
    def create_dataset(self, filename: str) -> None:
        """Create a dataset based on cohort

        Args:
            filename (str): filename of the specific dataset
        """
        idDescriptor = 'NACCID' if 'NACC' in self.cohort else \
                       'PTID' if self.cohort == 'ADNI' else 'ID'
        df_list = []
        if 'BMC' in filename: # BMC
            self.df = pd.read_csv(filename) #, nrows=100: load 100 samples for debug
            
            # context
            self.df['context'] = self.df.apply(create_text, 
                                             args=(["EXAMINATION", "HISTORY", "PER_EMR", "COMPARISON", "TECHNIQUE"],), 
                                             axis=1)
            # findings
            self.df['findings'] = self.df.apply(create_text, 
                                                args=(['FINDINGS', 'CLEAN IMPRESSION'],), 
                                                axis=1)
            
            # imaging
            for idx, row in self.df.iterrows():
                imgpaths = ast.literal_eval(row['ImageModalities'])
                if self.img_modal:
                    imgpaths = [imgpaths[key] for key in self.img_modal]

                # make sure each image modality has one image.
                # temporarily selecting the first in the list. 
                # can be customized to the most recent.
                imgpaths = [modimgs[0] for modimgs in imgpaths]
                
                # combine the context and report
                sep = "\n==========================\n"
                report = row['context'] + sep + row['findings']
                if len(report) > 0:
                    df_list.append((imgpaths, report))

        else: # NAAC or ADNI or ABVIB 
            # drop missing files and findings
            self.df = pd.read_csv(filename, index_col=False, low_memory=False).dropna(subset=['findings'])
            self.df = self.df[self.df['filenames'] != '{}'].dropna(subset=['filenames'])
            
            if filename.endswith('_train.csv') or filename.endswith('_val.csv') or filename.endswith('_test.csv'):
                try:
                    self.df.rename(columns={'image': 'visit'}, inplace=True)
                except:
                    pass
                data_ = self.df.to_dict(orient='records')
                data_ = [{'visit': {k:v for k,v in ast.literal_eval(datum['visit']).items() if k in self.modal}, 
                          'label': datum['label'], 
                          'ID': datum['ID']} 
                          for datum in data_]
                
                self.data = []
                for datum in data_:
                    if len(datum['visit']) == 0:
                        continue
                    else:
                        self.data.append(datum)
                del data_
                # return "Data loaded."

            data_ = []
            for idx, row in self.df.iterrows():
                datum = {}
                # context
                datum['ID'] = row[idDescriptor]
                datum['visit'] = json.loads(row['filenames'])
                datum['SEX'] = row[DEMOGRAPHICS_DICT['SEX'][self.cohort]]
                datum['AGE'] = row[DEMOGRAPHICS_DICT['AGE'][self.cohort]]
                if 'EDUC' in self.df.columns:
                    datum['EDUC'] = row['EDUC']
                # findings
                datum['findings'] = row['findings']
                data_.append(datum)

            if self.exclude:
                for _, datum in enumerate(data_):
                    remove = [k for k in datum['visit'] if any([exc in k.lower() for exc in self.exclude])]
                    for k in remove:
                        datum['visit'].pop(k)
                    for k,v in datum['visit'].items():
                        v = [fname for fname in v if fname.replace("_stripped_MNI.nii", "").replace("_stripped.nii", "").replace(".nii", "")[-1] != 'a']

            # imaging            
            self.modal_dict = defaultdict(list)
            for key in self.modal_json:
                if not any([acq in self.modal_json[key] for acq in self.acq_type]):
                    continue
                for acq in self.acq_type:
                    if acq in self.modal_json[key]:
                        self.modal_dict[key].extend([re.compile("^"+pattern+"$", re.IGNORECASE) for pattern in self.modal_json[key][acq]])
                    self.modal_dict[key].append(re.compile("^"+key+"$", re.IGNORECASE))
            
            self.data = []
            for _, datum in enumerate(data_):
                if not any(datum['visit'].values()):
                    continue
                mapped_visit = {}
                for k,v in datum['visit'].items():
                    # removing nans that might have been added during generating the csv file
                    v = [fp for fp in v if fp == fp] 
                    if len(v) == 0:
                        continue
                    if self.cohort == 'ADNI':
                        v = [fp.replace("./dataset/ADNI/", "./") for fp in v]

                    k = k.replace("_", " ")
                    for mod in self.img_modal:
                        if any([pattern.search(k) for pattern in self.modal_dict[mod]]):
                            if mod == 'SWI' and len(v) > 1:
                                basefname = '_'.join(v[0].replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', '').split('_')[:-1])
                                echo_nums = [os.path.basename(fname).replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '').replace('.nii', '').split('_')[-1] for fname in v]
                                # check if it is a multi-echo sequence or multiple SWI images
                                if any([not re.compile(r'^e\d$').search(n) for n in echo_nums]): 
                                    # get the most recent scan. temporary code. 
                                    # TODO: need to fix according to AcquisitionTime in JSON but still be efficient.
                                    filenums = [int(n.replace('.','')) for n in echo_nums]
                                    index, element = max(enumerate(filenums), key=itemgetter(1))
                                    savefname = v[index]
                                else:
                                    echo_nums = sorted([int(enum[-1]) for enum in echo_nums])
                                    savefname = basefname + f"_e{echo_nums[0]}{self.stripped}.nii"
                                savefname = savefname.replace('./', self.rootdir)
                                if not os.path.exists(savefname.replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', '') + self.stripped + ".nii"):
                                    continue
                                if mod not in mapped_visit:
                                    mapped_visit[mod] = []
                                mapped_visit[mod].append(savefname + f"_e{echo_nums[0]}_stripped.nii")
                            else:
                                if not os.path.exists(v[0].replace('./', self.rootdir).replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', '') + self.stripped + ".nii"):
                                    continue
                                v[0] = v[0].replace('./', self.rootdir).replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', '') + self.stripped + ".nii"
                                if mod not in mapped_visit:
                                    mapped_visit[mod] = [v[0]]
                            break
                if not any(mapped_visit.values()):
                    continue
                datum['visit'] = mapped_visit
                self.data.append(datum)
            del data_

    def pad_img(self, img: torch.TensorType, size: int=224) -> torch.Tensor:
        """Pad image to a square shape.

        Args:
            img (torch.TensorType): input image
            size (int, optional): _desired shape of square. Defaults to 224.

        Returns:
            torch.Tensor: square padded image
        """
        x, y, z = img.shape
        img = img.unsqueeze(0).unsqueeze(0) # B, C, H, W, D
        max_size = max(x, y, z)
        new_size = (int(size*x/max_size), int(size*y/max_size), int(size*z/max_size))
        if 0 in new_size:
            new_size = tuple(1 if x==0 else x for x in new_size)
        img = F.interpolate(img, size=new_size, mode='trilinear', align_corners=True)

        x,y,z = new_size
        new_im = torch.zeros((1, 1, size, size, size))
        x_min = int((size - x) / 2)
        x_max = x_min + x
        y_min = int((size - y) / 2)
        y_max = y_min + y
        z_min = int((size - z) / 2)
        z_max = z_min + z
        new_im[:, :, x_min:x_max, y_min:y_max, z_min:z_max] = img
        
        return new_im
    
    def norm_img(self, img: torch.TensorType) -> torch.TensorType:
        return (img - img.min())/(img.max() - img.min())

    def _transform(self, data):
        """
        Fetch single data item from `self.data`.
        """
        if self.seeded_transform is not None:
            return self.seeded_transform(data)
        return self.transform(data)

    def __getitem__(self, index) -> tuple[str, Any, Any]:
        datum = self.data[index]
        demo = f"{datum['AGE']}-year-old {'Male' if datum['SEX']==1 else 'Female'}" # Demographics - context
        imgpaths = datum['visit']
        report = datum['findings']

        if self.transform:
            seed = index
            self.seeded_transform = SeededTransform(self.transform, seed)
            transformed_image = self._transform(imgpaths)
        else:
            transformed_image = imgpaths
        
        return demo, transformed_image, report

    def __len__(self) -> int:
        return len(self.data)

    def apply_random_masking(self, data, mask) -> tuple:
        B, M, C, D, H, W = data.shape
        while True:
            rand_mask = (torch.rand(B, M) > self.mask_prob).float()
            # make sure missing data is still masked (0 in mask)
            new_mask = mask * rand_mask
            # make sure at least one modality is unmasked
            if torch.any(new_mask):
                mask = new_mask
                break

        for b in range(B):
            for m in range(M):
                if mask[b, m] == 0:
                    data[b, m, :, :, :] = torch.zeros((C, D, H, W)) 

        return data, mask

    def collate_fn(self, 
                   samples_list: List[Tuple]):
        orig_len = len(samples_list) # count of examples
        # collate the different elements of a sample - parsing through a tuple or dict
        for s in samples_list:
            # check if the data is null
            if s is None:
                samples_list.remove(s)
            elif isinstance(s, tuple):
                # check if mask already generated
                if len(s) > 3:
                    _, visit, findings, mask = s
                else:
                    _, visit, findings = s
                
                # check if the imaging data is null
                if visit is None or all([v is None for _, v in visit.items()]):
                    samples_list.remove(s)
                else:
                    for k, v in visit.items():
                        # mark visit id as null when corresponding image is available
                        if v is not None and (torch.isnan(v).any() or v.size(0) != 1):
                            visit[k] = None
                    # remove if all imaging data is null
                    if all([v is None for _, v in visit.items()]):
                        samples_list.remove(s)
            else:
                # same checks when s is a dict and not a tuple
                if all([k in s for k in ['visit', 'mask']]):
                    if torch.isnan(s['visit']).any() or torch.all(s['mask'] == 0):
                        samples_list.remove(s)
                else:    
                    for k, v in s.items():
                        if any([torch.isnan(vi).any() for vi in v]):
                            s[k] = None
                    if all([v is None for k,v in s.items()]):
                        samples_list.remove(s)

        # concatenate all and double check for null elements
        samples_list = [s for s in samples_list if not s is None]
        diff = orig_len - len(samples_list) # removed null data point count
        if diff > 0:
            # recursive call to collate the non-null data points from the updated sample list
            return self.collate_fn(samples_list + [self.__getitem__(random.randint(0, len(self.data)-1)) for _ in range(diff)])
        
        masks = []
        demos = []
        image_visits_stacked = []
        for sample in samples_list:
            if isinstance(sample, tuple):
                visit = sample[1]
            else:
                visit = sample
            v = []
            mask = []
            # stack the images in a tensor with a mask
            for _, mod in enumerate(self.img_modal):
                # mask missing modalities or visits
                if not mod in visit or visit[mod] is None or torch.isnan(visit[mod]).any():
                    mask.append(False)
                    demos.append(sample[0])
                    v.append(torch.zeros(1, self.img_size, self.img_size, self.img_size))
                else:
                    mask.append(True)
                    demos.append(sample[0])
                    v.append(visit[mod])
            image_visits_stacked.append(torch.stack(v))
            masks.append(torch.LongTensor(mask))
        
        image_visits_stacked = torch.stack(image_visits_stacked)
        masks = torch.stack(masks)

        # masking -- augmentation
        if self.random_masking and self.random_masking != 'none':
            masked_data, rand_mask = self.apply_random_masking(visits_stacked, masks)
            if self.random_masking == 'augment':
                visits_stacked = torch.cat((visits_stacked, masked_data), dim=1) # along the modality dimension ??
                masks = torch.cat((masks, rand_mask.long()), dim=1)
            else:
                visits_stacked = masked_data
                masks = rand_mask
        
        findings = [s[2] for s in samples_list]
        return demos, image_visits_stacked, findings, masks
        

def create_text(row: pd.Series, columns: list) -> str:
    """Creates a concatenated text from the specified columns in a DataFrame row.

    Args:
        row (pd.Series): _row of the DataFrame.
        columns (list, optional): columns to concatenate.

    Returns:
        str: concatenated text.
    """
    context = ""
    for col in columns:
        if pd.notna(row[col]):
            if col == "CLEAN IMPRESSION":
                context += f"IMPRESSION:\n {row[col]}\n\n"
            else:
                context += f"{col}:\n {row[col]}\n\n"
    return context.strip()

if __name__ == "__main__":
    from icecream import install
    install()
    ic.configureOutput(includeContext=True)
    csv_fpath = "./data/NACC_MRIFINDINGS_T1only_split.csv"
    transforms = transformsFuncd('test', 128, keys=['T1'])
    print(transforms)
    dataset = MultimodalImageTextContrastiveDataset(csv_fpath, cohort='NACC', img_modal=['T1'], transform=transforms)
    ic(len(dataset), len(dataset.data))
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        pin_memory=True,
        num_workers=2,
        collate_fn=dataset.collate_fn)

    for i, data in enumerate(dataloader):
        print(i)
        imgs, reports, masks = data 
        ic(imgs.size(), reports, masks)
        if i == 2:
            break