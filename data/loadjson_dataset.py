import os
import ast
import random
import nibabel as nib
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import ast
import json

from config import MyConfig
from data.sft_dataset import combo_from_mask, defaultdict
from utils.data_utils import resample, _get_unscaled_array, load_nii_image_safe, aggregate_images_list
from typing import Tuple, Union, Any, Dict, List, Optional

IGNORE_INDEX = -100

class RadiologyDataset(Dataset):
    def __init__(
        self,
        cfg: MyConfig,
        datalist: str = None,
        split: str = "train",
        transform=None,
    ):
        super().__init__()
        if datalist:
            _data = datalist
        else:
            self.file_path = cfg.train_path if split == "train" else cfg.val_path if split == "val" else cfg.test_path if split == "test" else None
            assert self.file_path is not None, "Filename must be provided for the dataset."

            with open(self.file_path, 'r') as file:
                _data = json.load(file)

        self.dataset_name = cfg.test_name if split == "test" else cfg.name
        self.img_size = cfg.img_size
        self.loadQA = cfg.loadQA

        if self.loadQA:
            assert _data[0].get('QAs', None) is not None, "loadQA is True but 'QAs' field not found in data."
        
        self.data = []
        for idx in range(len(_data)):
            row = _data[idx]

            if len(row['3Dimage']) == 0:
                print(f"Skipping idx {idx} with empty 3Dimage list.")
                continue
            if not "ID" in row:
                if self.dataset_name.replace("QA", "") == "BMC":
                    row["ID"] = str(row['3Dimage'][0].split("/")[-2])
                elif self.dataset_name.replace("QA", "") == "SimonMed":
                    row["ID"] = str(row['3Dimage'][0].split("/")[6])
                else:
                    row["ID"] = str(row['3Dimage'][0].split("/")[7])

            if self.dataset_name.replace("QA", "") in ["BMC", "SimonMed", "LHMC", "GradientHealth", "NACC"]:
                modality_map = row['modality_map']
                # ic(modality_map)
                new_modality_map = {}
                for file_name in modality_map:
                    modality = modality_map[file_name]
                    if not modality in cfg.img_modal:
                        continue
                    if modality in new_modality_map:
                        new_modality_map[modality].append(file_name)
                    else:
                        new_modality_map[modality] = [file_name]
            else:
                new_modality_map = {}
                new_modality_map["T1"] = row['3Dimage']

            # NACC478079 has no incorrect modality mappings, skipping.
            if len(new_modality_map) == 0 or row["ID"] == "NACC478079":
                with open("./skipped.txt", "a") as f:
                    f.write(f"Skipping idx {idx} (ID: {row['ID']}) with no valid modalities: {row['modality_map']}\n")
                continue
            row['modality_map'] = new_modality_map
            row['_orig_json_idx'] = idx
            self.data.append(row)


    def __len__(self):
        return len(self.data)
    
    
    def __getitem__(self, idx):
        row = self.data[idx]
    
        patient_id = row['ID']

        modality_map = row.get('modality_map', {})


        modality_volumes = {}
        for modality in modality_map:
            file_list = modality_map.get(modality, [])
            vols = aggregate_images_list(file_list, self.img_size)
            if len(vols) > 0:
                modality_volumes[modality] = vols
            
            
        if len(modality_volumes.keys()) > 0:
            if self.dataset_name == "BMC":
                sentence_to_remove = "Based on the complete set of provided images and the clinical context above, please provide a detailed radiological FINDINGS section as you would in a formal radiology report."

            else:
                sentence_to_remove = "Based on the complete set of provided images and the clinical context above, please provide a detailed radiological FINDINGS as you would in a formal radiology report."

            text_input = row['conversations'][0]['value']
            text_input = text_input.replace(sentence_to_remove, "")

            findings = row['conversations'][1]['value']

            data_item = {
                "id": patient_id,
                "context": text_input,
                "image_volumes": modality_volumes,
                "findings": findings,
                "sample_index": idx,
            }

            if self.loadQA:
                qa_pairs = row['QAs']
                if len(qa_pairs) > 1:
                    qa_idx = random.randrange(len(qa_pairs))
                    assert 0 <= qa_idx < len(qa_pairs), f"[Item {idx}] qa_idx {qa_idx} out of range for {len(qa_pairs)} QA pairs."
                else:
                    ic("no sampling, only one QA pair available.")
                    qa_idx = 0  # no sampling

                qa = qa_pairs[qa_idx]
                data_item["qa"] = qa
                data_item["qa_idx"] = qa_idx
                # also copy the fields you’ll need for eval
                data_item["qa_question"] = qa.get("Question", "")
                data_item["qa_answer"] = qa.get("Answer", "")
                if self.dataset_name.replace("QA", "") == "NACC":
                    data_item["qa_type"] = qa.get("Source Variable", "")
                    #NOTE: Hardcoded to MCQA for NACC
                    data_item["qa_type_id"] = 3
                else:
                    data_item["qa_type"] = qa.get("Question Type", "")
                    data_item["qa_type_id"] = qa.get("Question Type ID", -1)

            return data_item
        else:
            print(f"No images found for ID {patient_id}, skipping.")
            idx += 1


    def get_data_stats(self):
        print(f"Dataset size: {len(self)} samples")
        modality_counts = defaultdict(int)
        pt_per_modality = defaultdict(int)
        for item in self.data:
            modality_map = item.get('modality_map', {})
            for k,v in modality_map.items():
                modality_counts[k] += len(v)
                pt_per_modality[k] += 1
        print("Modality distribution:")
        for mod, count in modality_counts.items():
            print(f"  {mod}: {count} MRIs")
        print("Patients per modality:")
        for mod, count in pt_per_modality.items():
            print(f"  {mod}: {count} patients")
        total_patients = len(self.data)
        print(f"Total patients: {total_patients}")
        total_mris = sum(modality_counts.values())
        print(f"Total MRIs: {total_mris}")
        
class RadiologyCollator:
    def __init__(
        self,
        img_modal: List[str],
        img_size: int,
        tokenizer,
        max_length: int = 512,
        ignore_index: int = IGNORE_INDEX,
        loadQA: bool = False,
        flatten_volumes: bool = False,   # if True, use keys like "T1_0", "FLAIR_1", ...
        return_meta: bool = False,
        enable_ablation: bool = False,
        ablate_modalities: Optional[List[str]] = None,
        ablate_family: Optional[str] = None,
        family_map: Optional[Dict[str, List[str]]] = None,
        drop_ablated_volumes: bool = True,
    ):
        self.img_modal = img_modal
        self.img_size = img_size
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.ignore_index = ignore_index
        self.loadQA = loadQA
        self.flatten_volumes = flatten_volumes
        self.return_meta = return_meta
        self.enable_ablation = enable_ablation
        self.ablate_modalities = [m.upper() for m in (ablate_modalities or [])]
        self.ablate_family = ablate_family
        self.family_map = family_map or {}
        self.drop_ablated_volumes = drop_ablated_volumes

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:

        # --- Build pixel_values as list of per-sample dicts ---
        pixel_values: List[Dict[str, Any]] = []
        modality_mask_rows: List[torch.Tensor] = []
        meta_combo_keys, meta_modalities = [], []

        features = [f for f in features if f is not None]
        B = len(features)
        
        for f in features:
            # Prefer explicit per-volume lists if provided
            vols_by_mod_in = f.get("image_volumes", None)
            ic(vols_by_mod_in is None)
            assert vols_by_mod_in is not None
            if vols_by_mod_in is None:
                # Fall back to single merged tensor per modality found in f["image"]
                
                vols_by_mod_in = f.get("image", {})  # Dict[str, Tensor[1,H,W,D]]

            # avoid mutating in-place
            vols_by_mod = {k: list(v) for k,v in vols_by_mod_in.items()}
            
            for mod in self.img_modal:
                t = vols_by_mod.get(mod, None)
                # ic(mod, type(t))
                _newlist = []
                if t:
                    for tnsr in t:
                        # ic(type(tnsr), tnsr.shape)
                        if isinstance(tnsr, torch.Tensor) and tnsr.ndim == 4 and tnsr.size(0) == 1:
                            _newlist.append(tnsr)  # wrap as 1-element list
                vols_by_mod[mod] = _newlist
            
            if self.enable_ablation:
                to_drop = set(self.ablate_modalities)
                if self.ablate_family:
                    to_drop.update([m.upper() for m in self.family_map.get(self.ablate_family, [])])
                
                if to_drop:
                    for mod in self.img_modal:
                        if mod.upper() in to_drop:
                            if self.drop_ablated_volumes:
                                vols_by_mod[mod] = []
                                


            # modality_mask: any volume present for this modality
            present = [(len(vols_by_mod.get(mod, [])) > 0) for mod in self.img_modal]
            modality_mask_rows.append(torch.tensor(present, dtype=torch.bool))

            # per-sample pixel_values dict
            if self.flatten_volumes:
                # {"T1_0": vol0, "T1_1": vol1, "FLAIR_0": vol0, ...}
                flat = {}
                for mod in self.img_modal:
                    lst = vols_by_mod.get(mod, [])
                    for i, v in enumerate(lst):
                        flat[f"{mod}_{i}"] = v  # keep as [1,H,W,Dk], no permute/pad/stack
                pixel_values.append(flat)
            else:
                # {"T1": [vol0, vol1, ...], "FLAIR": [...], ...}
                # Ensure all listed tensors are 4D [1,H,W,Dk]
                safe = {}
                for mod in self.img_modal:
                    safe[mod] = []
                    for v in vols_by_mod.get(mod, []):
                        if isinstance(v, torch.Tensor) and v.ndim == 4 and v.size(0) == 1:
                            safe[mod].append(v)
                pixel_values.append(safe)

            key, names = combo_from_mask(self.img_modal, present)
            meta_combo_keys.append(key)
            meta_modalities.append(names)

        modality_mask = torch.stack(modality_mask_rows, dim=0)  # [B, M]

        # --- Text / labels (unchanged) ---
        prompts = None
        if self.loadQA:
            prompts = [f["qa"]["Question"] for f in features]
            targets = [f["qa"]["Answer"] for f in features]
        else:
            targets = [f.get("findings", "") for f in features]
        contexts = [f.get("context") for f in features]
        

        lab = self.tokenizer(
            targets, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).input_ids
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        labels = lab.clone()
        labels[labels == pad_id] = self.ignore_index

        batch = {
            "pixel_values": pixel_values,        # List[Dict[str, List[Tensor]]] or List[Dict[str, Tensor]]
            "modality_mask": modality_mask,      # [B, M] (any volume present)
            "labels": labels,
            "prompt": prompts,
            "target": targets,
            "context": contexts,
        }

        if self.return_meta:
            ids = [f.get("id") for f in features]
            batch["ids"] = ids
            batch["prompt"] = prompts
            batch["meta_combo_key"] = meta_combo_keys
            batch["meta_modalities"] = meta_modalities
            meta_uids = [f"{sid}::{ck}" for sid, ck in zip(ids, meta_combo_keys)]
            batch["meta_uid"] = meta_uids
            # print(meta_uids, meta_combo_keys, meta_modalities)
            if "sample_index" in features[0]:
                batch["sample_index"] = torch.tensor([f["sample_index"] for f in features], dtype=torch.long)

            if self.loadQA:
                qa_list = [f['qa'] for f in features]
                batch['qas'] = qa_list
                batch["qa_idx"] = torch.tensor([f.get("qa_idx", -1) for f in features], dtype=torch.long)
                batch["qa_question"] = [f.get("qa_question", "") for f in features]
                batch["qa_answer"] = [f.get("qa_answer", "") for f in features]
                batch["qa_type"] = [f.get("qa_type", "") for f in features]
                batch["qa_type_id"] = torch.tensor([f.get("qa_type_id", -1) for f in features], dtype=torch.long)

        return batch