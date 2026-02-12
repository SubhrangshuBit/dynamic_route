import os
import re
import copy
import random
import numpy as np
from typing import List, Dict, Optional, Any
from collections import defaultdict
import itertools
from operator import itemgetter
import torch.nn.functional as F
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import json
import ast
from tqdm import tqdm
import time
# import matplotlib.pyplot as plt
# import matplotlib.ticker as ticker
# import matplotlib.patches as mpatches
from utils.data_utils import read_csv_robust, safe_load_visit, load_nii_image_safe, aggregate_images_list
from .transforms import SeededTransform, transformsFuncd
from config import MyConfig
from icecream import ic
import logging
log = logging.getLogger(__name__)

IGNORE_INDEX = -100

data_rootdirs = {
    'ADNI': '/projectnb/vkolagrp/datasets/ALL_ADNI_LONIdownload/MRI/',
    'NACC': '/projectnb/vkolagrp/datasets/NACC/MRI/',
    'ABVIB': '/projectnb/vkolagrp/datasets/ABVIB/MRI/',
    'BMC': '/projectnb/vkolagrp/datasets/BMC_1000/',
    'ALL': '',
}

data_jsondirs = {
    'ADNI': '/projectnb/ivc-ml/dlteif/multimodalMRI/data/modalitiesADNI.json',
    'NACC': '/projectnb/ivc-ml/dlteif/multimodalMRI/data/modalitiesNACC.json',
    'ABVIB': '/projectnb/ivc-ml/dlteif/multimodalMRI/data/modalitiesABVIB.json',
    'ALL': '/projectnb/ivc-ml/dlteif/multimodalMRI/data/modalities.json',
    'BMC': '/projectnb/ivc-ml/dlteif/multimodalMRI/data/modalitiesBMC.json',
}

vars_dict = {
    'AGE': {'ABVIB': 'AGE', 'ADNI': 'Age', 'NACC': 'NACCAGE', 'BMC': 'AGE'},
    'SEX': {'ABVIB': 'SEX', 'ADNI': 'Sex', 'NACC': 'SEX', 'BMC': 'SEX'},
    'GT': {'NACC': 'findings', 'ADNI': 'FINDINGS', 'ABVIB': 'findings', "BMC": "FINDINGS"}
}

def _is_valid_tensor(t: torch.Tensor) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.numel() > 0
        and not torch.isnan(t).any()
        and torch.any(t != 0)   # reject all-zero volumes.
    )

def combo_from_mask(img_modal, mask_bool):
    # ic(img_modal, mask_bool)
    names = [m for m,ok in zip(img_modal, list(mask_bool)) if ok]
    # ic(names)
    if not names:
        return "none", []
    names_sorted = sorted(names)
    return "+".join(names_sorted), names_sorted

class VLSupervisedDataset(Dataset):
    def __init__(self, cfg: MyConfig, datalist=None, split="train", json_file=None, exclude=None, transform=None) -> None:
        super().__init__()
        # imgpath, report
        filename = cfg.train_path if split == "train" else cfg.val_path if split == "val" else cfg.test_path if split == "test" else datalist
        assert filename is not None, "Filename must be provided for the dataset."
        
        self.img_modal = cfg.img_modal
        self.img_size = cfg.img_size
        self.modal_dict = defaultdict(list)
        self.random_masking = cfg.random_masking
        self.apply_mask = cfg.apply_mask
        self.acq_type = cfg.acq_type
        self.labels = cfg.labels
        self.context = cfg.context
        self.cohort = cfg.name if split != "test" else cfg.test_name
        self.stripped = cfg.stripped
        self.inflate = cfg.inflate
        self.exclude = cfg.exclude
        self.transform = transform
        self.json_file = data_jsondirs[self.cohort] if not json_file else json_file
        modal_json = json.load(open(self.json_file, 'r'))

        if self.cohort == 'BMC':
            self.rawdir = data_rootdirs[self.cohort] + "processed/"
            self.datadir = "/processed/" if self.stripped == "" else "/skullstripped/" if self.stripped == "_stripped" else "/skullstripped_registered_MNI/" if self.stripped == "_stripped_MNI" else "/segmentations/" if self.stripped == "_stripped_MNI_seg" else ""
        else:
            self.rawdir = data_rootdirs[self.cohort] + "raw/"
            self.datadir = "/raw/" if self.stripped == "" else "/skullstripped/" if self.stripped == "_stripped" else "/skullstripped_registered_MNI/" if self.stripped == "_stripped_MNI" else "/segmentations/" if self.stripped == "_stripped_MNI_seg" else ""

        idDescriptor = 'NACCID' if 'NACC' in self.cohort else 'PTID' if self.cohort == 'ADNI' else 'ID'

        df_list = []
        if isinstance(filename, list):
            self.data = []
            assert [k in filename[0].keys() for k in ['visit', 'ID']]
            self.data = filename
            return
        
        print('load data from', filename)
       
        self.df = read_csv_robust(filename, index_col=False).dropna(subset=[vars_dict['GT'][self.cohort]])
        if filename.endswith('_train.csv') or filename.endswith('_val.csv') or filename.endswith('_test.csv'):
            try:
                self.df.rename(columns={'image': 'visit'}, inplace=True)
            except:
                pass
            data_ = self.df.to_dict(orient='records')
            for idx, datum in enumerate(data_):
                try:
                    datum['visit'] = safe_load_visit(datum['visit'], row_id=idx)
                except ValueError as e:
                    print(e)
                    continue
                try:
                    datum['label'] = ast.literal_eval(datum['label']) if 'label' in datum else []
                except:
                    pass
            
            self.data = []
            for datum in data_:
                # ic(datum)
                if len(datum['visit']) == 0:
                    continue
                if self.apply_mask is not None:
                    # ic(type(self.apply_mask))
                    common_keys = set(datum['visit'].keys()).intersection(set(self.apply_mask))
                    # ic(common_keys, self.apply_mask, datum['visit'].keys())
                    if len(common_keys) < len(self.apply_mask):
                        continue
                    datum['visit'] = {k:datum['visit'][k] for k in common_keys}
                    self.data.append(datum)
                elif self.inflate:
                    modalities = list(datum['visit'].keys())
                    combs = []
                    for r in range(1, len(modalities) + 1):
                        combs.extend(itertools.combinations(modalities, r))
                    combs = [list(c) for c in combs]
                    for comb in combs:
                        new_datum = copy.deepcopy(datum)
                        new_datum['visit'] = {k:datum['visit'][k] for k in comb}
                        self.data.append(new_datum)
                else:
                    self.data.append(datum)
            del data_
            return

        if self.cohort == "BMC":
            self.df.rename(columns={'ImageModalities': 'filenames'}, inplace=True)
        elif self.cohort == 'NACC':
            self.df.rename(columns={'NACCAGE': 'AGE'}, inplace=True)

        self.df = self.df[self.df['filenames'] != '{}'].dropna(subset=['filenames'])
        ic("df len: ", len(self.df.values))
        data_ = []
        for idx, row in self.df.iterrows():
            datum = {}
            datum['ID'] = row[idDescriptor]
            
            try:
                datum['visit'] = json.loads(row['filenames'])
            except:
                datum['visit'] = ast.literal_eval(row['filenames'])
                for k in datum['visit']:
                    abspaths = [f"{self.rawdir}{datum['ID']}/{v}" for v in datum['visit'][k]]
                    datum['visit'][k] = abspaths

                        
            if self.context:
                for col in self.context:
                    datum[col] = row[col] #row[vars_dict[col][self.cohort]]
                    if col.lower() == 'sex':
                        datum[col] = 'male' if datum[col] == 1 else 'female'

            if 'EDUC' in self.df.columns:
                datum['EDUC'] = row['EDUC']
            

            # GET FINDINGS
            datum[vars_dict['GT'][self.cohort]] = row[vars_dict['GT'][self.cohort]]

            if self.labels:
                datum['label'] = {}
                for label in self.labels:
                    if label in row:
                        datum['label'][label] = row[label]

            ic(datum)
            data_.append(datum)

        if self.exclude:
            for idx, datum in enumerate(data_):
                remove = [k for k in datum['visit'] if any([exc in k.lower() for exc in self.exclude])]
                for k in remove:
                    # ic('Removing ', k, visit[k])
                    datum['visit'].pop(k)
                for k,v in datum['visit'].items():
                    v = [fname for fname in v if fname.replace("_stripped_MNI.nii", "").replace("_stripped.nii", "").replace(".nii.gz", "").replace(".nii", "")[-1] != 'a']
                    
        self.modal_dict = defaultdict(list)
        for key in modal_json:
            if not any([acq in modal_json[key] for acq in self.acq_type]):
                continue
            for acq in self.acq_type:
                if acq in modal_json[key]:
                    self.modal_dict[key].extend([re.compile("^" + re.escape(pattern) + "$", re.IGNORECASE) for pattern in modal_json[key][acq]])
                self.modal_dict[key].append(re.compile("^"+key+"$", re.IGNORECASE))
        
        # exit()
        self.data = []
        for idx, datum in enumerate(data_):
            if not any(datum['visit'].values()):
                continue
            mapped_visit = {}
            ic(f"{idx}: visit: {datum['visit']}")
            for k,v in datum['visit'].items():
                # print(k, len(v))
                v = [fp for fp in v if fp == fp] # removing nans that might have been added during generating the csv file
                if len(v) == 0:
                    continue
                if self.cohort == 'ADNI':
                    v = [fp.replace("./dataset/ADNI/", "./") for fp in v]
                ic(v)
                k_ = k.replace("_", " ")
                for mod in self.img_modal:
                    # if k != "Pha_Images":
                    
                    if any([pattern.search(k) or pattern.search(k_) for pattern in self.modal_dict[mod]]):
                        if self.cohort != 'BMC' and mod == 'SWI' and len(v) > 1:
                            # ic(set(['_'.join(fname.replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', '').split('_')[:-1]) for fname in v]))
                            # assert len(set(['_'.join(fname.replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', '').split('_')[:-1]) for fname in v])) == 1, "Multiple multi-echo SWI scans!"
                            basefname = '_'.join(v[0].replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii.gz', '').replace('.nii', '').split('_')[:-1])
                            ic(basefname)
                            echo_nums = [os.path.basename(fname).replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '').replace('.nii.gz', '').replace('.nii', '').split('_')[-1] for fname in v]
                            ic(echo_nums)
                            # check if it is a multi-echo sequence or multiple SWI images
                            if any([not re.compile(r'^e\d$').search(n) for n in echo_nums]): 
                                # get the most recent scan. Temporary code. Need to fix according to AcquisitionTime in JSON but still be efficient.
                                filenums = [int(n.replace('.','')) for n in echo_nums]
                                # ic(filenums)
                                index, element = max(enumerate(filenums), key=itemgetter(1))
                                savefname = v[index]
                            else:
                                echo_nums = sorted([int(enum[-1]) for enum in echo_nums])
                                # ic(echo_nums)
                                savefname = basefname + f"_e{echo_nums[0]}{self.stripped}.nii"
                            savefname = savefname.replace('./', self.rawdir).replace("/raw/", self.datadir)
                            if not os.path.exists(savefname.replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', '') + self.stripped + ".nii"):
                                continue
                            if mod not in mapped_visit:
                                mapped_visit[mod] = []
                            mapped_visit[mod].append(savefname + f"_e{echo_nums[0]}_stripped.nii")
                            # ic(mapped_visit[mod])
                        else:
                            # ic(v[0].replace('./', self.rawdir).replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', '') + stripped + ".nii")
                            fpath = v[0].replace('./', self.rawdir).replace('/raw/', self.datadir).replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', f'{self.stripped}.nii')
                            if not os.path.exists(fpath):
                                ic("Does not exist. Skipping: ", fpath, os.path.exists(fpath.strip()))
                                continue
                            v[0] = v[0].replace('./', self.rawdir).replace('/raw/', self.datadir).replace('_stripped.nii','.nii').replace('_stripped_MNI.nii', '.nii').replace('.nii', f'{self.stripped}.nii')
                            if mod not in mapped_visit:
                                mapped_visit[mod] = [v[0]]
                            # mapped_visit[mod].append(v[0])
                            # mapped_visit[mod].extend(v)
                        break
                    # else:
                    #     if mod == 'T1':
                    #         ic(k, mod, any([pattern.search(k) or pattern.search(k_) for pattern in self.modal_dict[mod]]), v)
            if not any(mapped_visit.values()):
                # ic("No mappings found.")
                continue
            # ic(mapped_visit)
            datum['visit'] = mapped_visit
            self.data.append(datum)
            # ic(self.mapped_visits[-1])
        
        # ic(len(self.visits), len(self.mapped_visits))
        del data_
        ic("final len: ", len(self.data))

        # if self.apply_mask is not None:
        #     data_ = []
        #     for idx, datum in enumerate(self.data):
        #         common_keys = set(datum['visit'].keys()).intersection(set(self.apply_mask))
        #         # ic(common_keys, self.apply_mask, datum['visit'].keys())
        #         if len(common_keys) < len(self.apply_mask):
        #             continue
        #         datum['visit'] = {k:datum['visit'][k] for k in common_keys}
        #         data_.append(datum)

        #     self.data = data_
        if self.cohort == 'ADNI':
            self.data = self.build_valid_data_list()

    def build_valid_data_list(self):
        """
        Skips over corrupt NifTI files.
        Returns only valid data items.
        """
        valid = []
        for i in tqdm(range(len(self.data))):
            try:
                x = self._apply_transform(self.data[i]['visit'], i)
                if x is None:
                    continue
                filtered = {m: t for m,t in x.items() if _is_valid_tensor(t)}
                if len(filtered) == 0:
                    continue

                valid.append(self.data[i])
            except Exception as e:
                print(f"[build_valid_data_list] idx={i} dropped: {e}")
                print(self.data[i])
                continue
        return valid

    def _apply_transform(self, imgs, idx):
        """
        Fetch single data item from `self.data`.
        """
        if self.transform is None:
            return imgs
            
        self.seeded_transform = SeededTransform(self.transform, seed=idx)
        
        try:
            return self.seeded_transform(imgs)
        except Exception as e:
            # import traceback
            print(f"[transforms] idx={idx} failed: {e}")
            # log.debug(traceback.format_exc())
            return None

    def __getitem__(self, index):

        datum = self.data[index]
        visit = datum['visit']
        ic(datum)
        text = datum[vars_dict['GT'][self.cohort]]
        pid = datum['ID']
        # ic(imgpaths, text)
        start = time.perf_counter()

        _visit = {}
        for mod, fnames in visit.items():
            vols = aggregate_images_list(fnames)
            ic(len(vols), [v.shape for v in vols])
            if len(vols) > 0:
                vols = self._apply_transform(vols, index)
                ic(len(vols), [(type(v),v.shape) for v in vols])
                _visit[mod] = vols
        del visit
        end = time.perf_counter()
        print("transforms time elapsed: ", (end-start))

        if _visit is None:
            index = random.randint(0,len(self.data)-10)
            return self.__getitem__(index)

        mask = []
        sample_mod_tensors = {}
        for mod in self.img_modal:
            tnsr = _visit.get(mod, None)
            ic(mod, tnsr is None)
            if tnsr is None or (torch.is_tensor(tnsr) and torch.isnan(torch.sum(tnsr))) or np.isnan(np.sum(tnsr)): # isnan on the sum is faster
                sample_mod_tensors[mod] = None
                mask.append(False)
            else:
                sample_mod_tensors[mod] = tnsr
                mask.append(True)
            
        out = {
            "images_by_modality": sample_mod_tensors,
            "modality_mask": torch.tensor(mask, dtype=torch.bool),
            "text": text,
            "id": pid,
            "index": index,
        }
        
        if self.context:
            out["context"] = {col: datum[col] for col in self.context}
            

        return out

    def __len__(self):
        return len(self.data)

    def apply_random_masking(self, data, mask):
        ic(data.shape)
        B, M, C, D, H, W = data.shape
        while True:
            rand_mask = (torch.rand(B, M) > self.mask_prob).float()

            ic(mask, rand_mask)
            # make sure missing data is still masked (0 in mask)
            new_mask = mask * rand_mask
            ic(mask)
            # make sure at least one modality is unmasked
            if torch.any(new_mask):
                mask = new_mask
                break

        for b in range(B):
            for m in range(M):
                if mask[b,m] == 0:
                    data[b,m,:,:,:] = torch.zeros((C,D,H,W)) 
        
        return data, mask

    def get_data_stats(self):
        """Get statistics of the dataset."""
        print('------------def get_data_stats--------------')
        self._get_numbers(pd.DataFrame(self.data), self.img_modal)
        # Label distribution
        if self.labels:
            df = pd.DataFrame(self.data)
            records = []
            for idx, row in df.iterrows():
                for mod in row['visit']:
                    if len(row['visit'][mod]) > 0:
                        for label in row['label']:
                            records.append({"modality": mod, "finding": label})
            cooccurence_df = pd.DataFrame(records)
            # ic(records)
            ic(cooccurence_df)

            # pivot table to count occurences
            pivot_df = cooccurence_df.pivot_table(index='modality', columns='finding', aggfunc=len, fill_value=0)    

            ax = pivot_df.plot(kind="bar", stacked=True, figsize=(10, 6), colormap="Set3")
            import matplotlib.pyplot as plt
            plt.title("Finding Distribution per Modality")
            plt.xlabel("Imaging Modality")
            plt.ylabel("Number of Occurrences")
            plt.xticks(rotation=45)
            plt.legend(title="Findings", bbox_to_anchor=(1.05, 1), loc="upper left")
            plt.tight_layout()

            plt.savefig(f"./{self.cohort}_{'_'.join(self.img_modal)}_{self.stripped}_findingsmodalities.pdf", bbox_inches="tight")
            
        
        combinations = defaultdict(list)
        for idx in range(self.__len__()):
            data = self.data[idx]['visit']
            # if self.labels:
            #     data, label = data
            mask = [mod for mod in self.img_modal if mod in data]
            mask = '-'.join(mask)
            # ic(mask)
            combinations[mask].append(data)
        
        for comb in combinations:
            print(f"{comb}: {len(combinations[comb])}")

        
        if len(combinations) > 1:
            import upsetplot
            from upsetplot import UpSet, from_memberships
            import matplotlib.pyplot as plt

            comb_list = [comb.split("-") for comb in combinations]
            ic(comb_list)
            vals = [len(v) for k,v in combinations.items()]

            example = from_memberships(
                comb_list,
                data=vals
            )

            upset = UpSet(example, orientation='horizontal', facecolor='black', show_counts="%d", show_percentages=False)
            upset.style_subsets(min_degree=1, facecolor="black")
            upset.style_subsets(min_degree=2, facecolor="darkblue")
            upset.style_subsets(min_degree=3, facecolor="green")

            plot = upset.plot()
            plot["intersections"].set_ylabel("Visit counts")
            plt.savefig(f"./{self.cohort}_{'_'.join(self.img_modal)}_{self.stripped}_upsetplot.pdf", bbox_inches="tight")

    def _get_numbers(self, data, keys):
        ic(data.columns)
        total = 0
        for k in keys:
            totalP = sum([len(datum['visit'][k])>0  for _,datum in data.iterrows() if k in datum['visit']])
            totalPi = [sum([len(datum['visit'][k])==i  for _,datum in data.iterrows() if k in datum['visit']]) for i in range(1,6)]
            # ic(totalPi)
            totalMRI = [len(datum['visit'][k]) for _,datum in data.iterrows() if k in datum['visit'] and len(datum['visit'][k])>0]
            total += len(totalMRI)
            avg = sum(totalMRI)/len(totalMRI) if len(totalMRI) > 0 else 0
            # ic(len(totalMRI))
            print(f"Number of visits with {k}: {totalP}")
            print(f"Number of {k} scans: {sum(totalMRI)}")
            print(f"Average number of {k} scans per visit: {avg}")
        print("Total number of MRI scans: ", total)
        print("Total number of patients: ", len(set(data['ID'])))
        print("Total number of visits: ", len(data.values))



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

class VLDataCollatorForPipeline:
    def __init__(
            self, 
        img_modal: List[str],
        img_size: int,
        tokenizer,
        instruction: str = (
            "You are given MRI scans. Describe the observed findings based on the available modalities."
        ),
        use_modality_prompt: bool = False,
        modality_prompt_template: str = "Modalities available: {modalities}.",
        add_context: bool = True,               # include tabular context if present
        max_length: int = 512,
        ignore_index: int = -100,
    ):
        self.img_modal = img_modal
        self.img_size = img_size
        self.tokenizer = tokenizer
        self.instruction = instruction
        self.use_modality_prompt = use_modality_prompt
        self.modality_prompt_template = modality_prompt_template
        self.add_context = add_context
        self.max_length = max_length
        self.ignore_index = ignore_index

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenzier.eos_token

    def _build_prompt(self, f: Dict[str, Any]) -> str:
        parts = [self.instruction]

        if self.use_modality_prompt:
            # turn mask → list of available modality names in the configured order
            mmask: torch.Tensor = f["modality_mask"].to(torch.bool)
            avail = [m for m, ok in zip(self.img_modal, mmask.tolist()) if ok]
            parts.append(self.modality_prompt_template.format(modalities=", ".join(avail) if avail else "none"))

        if self.add_context and "context" in f and f["context"]:
            # f["context"] may be a dict or string
            if isinstance(f["context"], dict):
                ctx = ", ".join([f"{k}: {v}" for k, v in f["context"].items()])
            else:
                ctx = str(f["context"])
            parts.append(f"Clinical context: {ctx}")

        parts.append("Findings:")
        return "\n".join(parts).strip() + " "

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 1) stack images & modality masks
        vols_b, masks_b = [], []
        for f in features:
            vols = []
            for mod in self.img_modal:
                tnsr = f["image_volumes"].get(mod, None)
                if tnsr is None or (not torch.is_tensor(tnsr) and torch.isnan(torch.sum(tnsr))) or torch.isnan(np.sum(tnsr)):
                    vols.append(torch.zeros(1, self.img_size, self.img_size, self.img_size))
                else:
                    ic(mod, tnsr.shape)
                    # workaround for modalities with more than one MRI, select one for now
                    if tnsr.size(0) > 1:
                        tnsr = tnsr[0,:,:,:].unsqueeze(0)
                        ic(tnsr.shape)

                    vols.append(tnsr)
            vols_b.append(torch.stack(vols, dim=0))                 # [M,1,D,H,W]
            masks_b.append(f["modality_mask"].to(torch.bool))       # [M]
        pixel_values   = torch.stack(vols_b, dim=0)                 # [B,M,1,D,H,W]
        modality_mask  = torch.stack(masks_b, dim=0)                # [B,M]

        # 2) build prompts & targets (strings)
        prompts = None #[self._build_prompt(f) for f in features]
        targets = [f["text"] for f in features]                     # your GT report per sample
        contexts = [f.get("context") for f in features]   
        ids = [f.get("id") for f in features]


        # 3) tokenize labels for metrics
        # We only need the ground-truth text tokenized as labels (not used for loss in predict)
        lab = self.tokenizer(
            targets,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).input_ids                                                    # [B, T]
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        labels = lab.clone()
        labels[labels == pad_id] = self.ignore_index        

        # Carry on any meta fields
        meta_combo_keys, meta_modalities = [], []
        for b in range(modality_mask.size(0)):
            key, names = combo_from_mask(self.img_modal, modality_mask[b].tolist())    
            meta_combo_keys.append(key)
            meta_modalities.append(names)

        # to follow which combos are coming from which ID/case
        meta_uids = [f"{sid}::{ck}" for sid, ck in zip(ids, meta_combo_keys)]

        indices = torch.tensor([f["index"] for f in features], dtype=torch.long)

        batch = {
            "pixel_values": pixel_values,
            "modality_mask": modality_mask,
            "prompt": prompts,
            "target": targets,
            "context": contexts,
            "ids": ids,
            "labels": labels,
            # meta data to collect with a callback
            "meta_ids": ids,
            "meta_combo_key": meta_combo_keys,
            "meta_modalities": meta_modalities,
            "meta_uid": meta_uids,
            "sample_index": indices,

        }
        return batch

if __name__ == '__main__':
    from tqdm import tqdm
    from omegaconf import OmegaConf
    from data.transforms import transformsFuncd
    from hydra.utils import instantiate
    from icecream import ic, install
    ic.enable()
    install()
    ic.configureOutput(includeContext=True)
    
    adnicfg = OmegaConf.load('/projectnb/ivc-ml/dlteif/neurovlm/configs/dataset/adni.yaml')
    ds_cfg = adnicfg.cfg
    keys = ds_cfg.img_modal

    test_transforms = transformsFuncd('test', ds_cfg.img_size, keys=keys, allow_missing_keys=True, normalize=True, segmentation=ds_cfg.load_segmentations)

    build_dset = instantiate(adnicfg)

    dset = build_dset(split="test", transform=test_transforms)

    # dataloader = DataLoader(
    #     dset,
    #     num_workers=2,
    #     batch_size=1,
    # )

    for idx in tqdm(range(len(dset.data))):
        sample = dset.__getitem__(idx)
        ic(idx, sample.keys())
        ic([type(v) for k,v in sample["images_by_modality"].items()])
