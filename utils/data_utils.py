from collections import Counter, defaultdict
import argparse
import os
from pathlib import Path
import re
import json
import torch
import torch.distributed as dist
from torch import nn
import pickle
import numpy as np
from numpy.random import randint
import pandas as pd
import monai
# from monai.utils.type_conversion import convert_to_tensor
# from torch.utils.data._utils.collate import default_collate 
# from PIL import ImageFilter, ImageOps
from scipy.ndimage import zoom
# import functools
# from functools import reduce

from monai.data import DistributedSampler
from data.transforms import transformsFuncd, FlipJitterd, MinMaxNormalized
from data.sampler import StratifiedBatchSampler

# import statistics
# from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
import nibabel as nib

from typing import Tuple, Union, Any, Dict, List, Optional


def resample(img: np.ndarray, img_size: int) -> np.ndarray:
    """
    Resample a 3D image to shape (128, 128, T), where T = rescaled depth.
    """
    h, w, d = img.shape
    zoom_factors = (img_size / h, img_size / w, 1)  
    resized = zoom(img, zoom_factors, order=1) 
    return resized

def _get_unscaled_array(img: nib.spatialimages.SpatialImage):
    """
    Return the unscaled ndarray behind img.dataobj without triggering ArrayProxy.__array__ scaling.
    Prefer public .get_unscaled(); fall back to private ._get_unscaled() if needed.
    """
    ap = img.dataobj  # ArrayProxy
    # Nibabel >=3.2 exposes get_unscaled(); older versions only have _get_unscaled().
    if hasattr(ap, "get_unscaled"):
        return ap.get_unscaled()               # type: ignore[attr-defined]
    if hasattr(ap, "_get_unscaled"):
        return ap._get_unscaled()              # type: ignore[attr-defined]
    # Last resort: this will scale (undesired), but keeps function working.
    return np.asanyarray(ap)

def _get_zooms_first3(header: nib.spatialimages.SpatialHeader) -> Tuple[float, float, float]:
    # header zooms: (dx, dy, dz, dt?) depending on dimensionality
    z = header.get_zooms()
    if len(z) < 3:
        raise ValueError(f"Expected >=3 zooms, got {z}")
    return float(z[0]), float(z[1]), float(z[2])

def _through_plane_axis_from_zooms(
    zooms_xyz: Tuple[float, float, float],
    orig_shape_hwd: Tuple[int, int, int],
    img_size: int,
) -> int:
    """
    Decide which array axis corresponds to through-plane (slice direction).
    We pick the axis with largest effective voxel spacing after in-plane resampling.
    Resampling axes 0 and 1 to img_size changes their voxel spacing by (orig_dim/img_size).
    -> axis 2 spacing is unchanged.
    """
    zx, zy, zz = zooms_xyz
    h, w, d = orig_shape_hwd

    eff = np.array([zx * (h/img_size), zy * (w/img_size), zz], dtype=np.float64)
    return int(np.argmax(eff))

def _move_axis_to_last(vol3: np.ndarray, axis:int) -> np.ndarray:
    if vol3.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {vol3.shape}")
    if axis == 2:
        return vol3
    if axis == 0:
        return np.transpose(vol3, (1,2,0)) #(D,H,W) -> (H,W,D)
    if axis == 1:
        return np.transpose(vol3, (0,2,1))
    raise ValueError(f"axis must be 0/1/2, got {axis}")


def load_nii_image_safe(
    file_path: str,
    *,
    rgb_mode: str = "grayscale",   # "grayscale" or "rgb"
    out_dtype = np.float32,
    scale_rgb_to_0_1: bool = True,
    return_affine: bool = False,
    return_header=False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Robust NIfTI loader that handles both scalar and RGB volumes.

    - Scalar images: uses get_fdata(dtype=out_dtype) to respect header scaling.
    - RGB images (dtype with fields R,G,B or trailing channel=3 uint8): bypasses scaling by
      fetching the unscaled proxy buffer, then converts to grayscale/RGB float arrays.
    """
    img = nib.load(file_path)
    hdr = img.header
    dtype = hdr.get_data_dtype()
    shape = hdr.get_data_shape()

    def finish(x: np.ndarray):
        if return_affine:
            return x, img.affine
        return x

    # Detect structured RGB (e.g., DT_RGB24 → dtype with fields 'R','G','B')
    is_struct_rgb = (dtype.fields is not None) and {"R", "G", "B"}.issubset(dtype.fields.keys())
    # Detect trailing-channel RGB (e.g., shape (..., 3) with uint8)
    is_trailing_rgb = (len(shape) >= 1) and (shape[-1] == 3) and (dtype == np.uint8)

    if is_struct_rgb or is_trailing_rgb:
        # Get unscaled raw array to avoid nibabel's apply_read_scaling on a structured dtype
        raw = _get_unscaled_array(img)

        if is_struct_rgb:
            # raw is structured with fields 'R','G','B'
            R = np.asarray(raw["R"], dtype=np.float32)
            G = np.asarray(raw["G"], dtype=np.float32)
            B = np.asarray(raw["B"], dtype=np.float32)
        else:
            # trailing-channel last dim = 3 uint8
            R = raw[..., 0].astype(np.float32, copy=False)
            G = raw[..., 1].astype(np.float32, copy=False)
            B = raw[..., 2].astype(np.float32, copy=False)

        if rgb_mode == "rgb":
            rgb = np.stack([R, G, B], axis=-1)
            if scale_rgb_to_0_1:
                rgb /= 255.0
            return finish(rgb.astype(np.float32, copy=False))

        if rgb_mode == "grayscale":
            # ITU-R BT.601 luma coefficients
            gray = 0.2989 * R + 0.5870 * G + 0.1140 * B
            if scale_rgb_to_0_1:
                gray /= 255.0
            return finish(gray.astype(out_dtype, copy=False))

        raise ValueError(f"rgb_mode must be 'grayscale' or 'rgb', got {rgb_mode!r}")

    # Otherwise, standard scalar volume → safe to apply header scaling
    vol = img.get_fdata(dtype=out_dtype)
    if return_header:
        return finish(vol), hdr
    return finish(vol)

def aggregate_images(file_list: list, img_size: int) -> np.ndarray:
    """Aggregate multiple NIfTI files into a single tensor per modality."""
    images = []
    for fname in file_list:
        path = fname
        if os.path.exists(path):
            try:
                img = load_nii_image_safe(path, rgb_mode="grayscale")
                if img.ndim == 4:
                    for i in range(img.shape[3]):
                        subvolume = img[...,i]
                        subvolume = resample(subvolume, img_size)
                        images.append(subvolume)
                else:
                    # print(img.shape)
                    img = resample(img, img_size)
                    images.append(img)
            except Exception as e:
                print(f"Error loading {path}: {e}")
    if images:
        stacked = np.concatenate(images, axis=2)
        return stacked[None, ...]
    
def aggregate_images_list(file_list: list, img_size: Optional[int] = None) -> list:
    """Return a list of [1,H,W,Dk] tensors, one per 3D/4D subvolume."""
    vols = []
    for fname in file_list:
        path = fname
        if not os.path.exists(path):
            continue
        try:
            img, hdr = load_nii_image_safe(path, return_header=True)
            zooms_xyz = _get_zooms_first3(hdr)
            if img.ndim == 4:
                for i in range(img.shape[3]):
                    sub = img[..., i]
                    if sub.ndim != 3:
                        continue
                    # through-plane axis (acquisition axis)
                    # if img_size is not None:
                    #     tp_axis = _through_plane_axis_from_zooms(zooms_xyz, sub.shape, img_size)
                    # else:
                    tp_axis = int(np.argmax(np.array(zooms_xyz)))
                    # ic(Path(path).name, tp_axis, img.shape, zooms_xyz)

                    sub = _move_axis_to_last(sub, tp_axis)
                    sub = resample(sub, img_size) if img_size else sub # resample H,W only.
                    vols.append(torch.tensor(sub[None, ...], dtype=torch.float32))  # [1,H,W,Dk]
            
            elif img.ndim == 3:
                # if img_size is not None:
                    # tp_axis = _through_plane_axis_from_zooms(zooms_xyz, img.shape, img_size)
                # else:
                tp_axis = int(np.argmax(np.array(zooms_xyz)))
                # ic(Path(path).name, tp_axis, img.shape, zooms_xyz)
                
                img3 = _move_axis_to_last(img, tp_axis)
                img3 = resample(img3, img_size) if img_size else img3
                vols.append(torch.tensor(img3[None, ...], dtype=torch.float32))
            else:
                continue
        except Exception as e:
            print(f"Error loading {path}: {e}")
            continue
    
    return vols

def read_csv_robust(p, **kwargs):
    try:
        return pd.read_csv(p, engine="c", sep=",", quotechar='"', escapechar="\\", **kwargs)
    except pd.errors.ParserError:
        return pd.read_csv(p, engine="python", sep=",", quotechar='"', escapechar="\\", on_bad_lines="warn", **kwargs)

def safe_load_visit(raw: str, row_id=None):
    """
    Robustly parse a JSON dict stored in CSV. Handles:
      - double-dumped JSON (needs json.loads twice)
      - doubled quotes from CSV ("" -> ")
      - missing outer braces in `"DWI": [...]`
      - concatenated top-level objects -> uses the first and warns
    Returns a dict[str, list[str]] or raises ValueError.
    """
    def _validate(d):
        if not isinstance(d, dict):
            raise ValueError("visit must be a dict")
        for k, v in d.items():
            if not isinstance(k, str):
                raise ValueError(f"non-str key: {k!r}")
            if not isinstance(v, (list, tuple)):
                raise ValueError(f"value for {k} not list/tuple")
            for p in v:
                if not isinstance(p, str):
                    raise ValueError(f"non-str path in {k}: {p!r}")
        return d

    s = (raw or "").strip()

    # 1) quick CSV quote cleanup
    s = s.replace('""', '"')

    # 2) if without braces, wrap it
    if not (s.startswith("{") and s.endswith("}")) and re.match(r'^\s*"\w+"\s*:', s):
        s = "{" + s + "}"

    # 3) try direct JSON
    try:
        return _validate(json.loads(s))
    except json.JSONDecodeError:
        pass

    # 4) try double-dumped: outer is a JSON string that contains JSON text
    try:
        inner = json.loads(s)  # may return a string like '{"DWI":[...]}'
        if isinstance(inner, str):
            return _validate(json.loads(inner))
    except Exception:
        pass

    # 5) handle concatenated objects: {"a":1}{"b":2} -> take first object
    m = re.search(r'}\s*{', s)
    if m:
        first = s[:m.start()+1]
        try:
            return _validate(json.loads(first))
        except Exception:
            pass

    rid = f" (row={row_id})" if row_id is not None else ""
    raise ValueError(f"Failed to parse visit{rid}; sample: {s[:160]!r}")

def map_report_image(id: str, images_dir) -> list:
    """Fetch list of all images corresponding to a ID/report

    Args:
        id (str): patient/participant id
        images_dir (_type_): directory containing images of all participants

    Returns:
        list: list of all images
    """
    all_images = list(images_dir.glob(f"{id}/*.nii.gz"))

    return all_images

def parse_sections(text: str, section_titles: list=["EXAMINATION", "HISTORY", "Per EMR", "COMPARISON", "TECHNIQUE", "FINDINGS", "IMPRESSION", "INDICATION"]) -> dict:
    """Parses through a report to generate a dictionary of all sections specified

    Args:
        text (str): report
        section_titles (list, optional): list of sections. Defaults to ["EXAMINATION", "HISTORY", "COMPARISON", "TECHNIQUE", "FINDINGS", "IMPRESSION", "INDICATION"].

    Returns:
        dict: dictionary of parsed sections
    """
    sections = {}
    
    # Create a regex pattern to identify section headers
    pattern = rf"(?i)(?:{'|'.join(section_titles)}):"

    matches = list(re.finditer(pattern, text))
    
    if not matches:
        return {"Full Text": text.strip()}  # No sections found, return entire text

    for i, match in enumerate(matches):
        section_name = match.group(0).strip(":").strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[section_name] = text[start:end].strip()

    return sections

def append_dataframe_with_new_columns(df_new, csv_path):
    if os.path.exists(csv_path):
        df_existing = pd.read_csv(csv_path)
        
        # Union of all columns
        all_columns = sorted(set(df_existing.columns).union(df_new.columns))
        
        # Reindex both DataFrames to have the same columns
        df_existing = df_existing.reindex(columns=all_columns)
        df_new = df_new.reindex(columns=all_columns)
        
        # Append and save
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_combined.to_csv(csv_path, index=False)
    else:
        # File doesn't exist yet — just save the new DataFrame
        df_new.to_csv(csv_path, index=False)

def bool_flag(s):
    """
    Parse boolean arguments from the command line.
    """
    FALSY_STRINGS = {"off", "false", "0"}
    TRUTHY_STRINGS = {"on", "true", "1"}
    if s.lower() in FALSY_STRINGS:
        return False
    elif s.lower() in TRUTHY_STRINGS:
        return True
    else:
        raise argparse.ArgumentTypeError("invalid value for a boolean flag")

def minmax_normalize(x):
    eps = torch.finfo(torch.float32).eps if isinstance(x, torch.Tensor) else np.finfo(np.float32).eps
    return (x - x.min()) / (x.max() - x.min() + eps)


def pklsave(file, data):
    with open(file, 'wb') as f:
        pickle.dump(data, f)


def pkload(file):
    with open(file, 'rb') as f:
        return pickle.load(f)
    
def seed_worker(worker):
    import random
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def rand_bbox(size, lam, minW=10, minH=10, minZ=10):
    W = size[-3]
    H = size[-2]
    Z = size[-1]
    ic(W,H,Z)

    cut_rat = np.cbrt(1.0 - lam)
    ic(cut_rat)
    cut_w = np.int32(W * cut_rat)
    cut_h = np.int32(H * cut_rat)
    cut_z = np.int32(Z * cut_rat)
    ic(cut_w, cut_h, cut_z)
    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    cz = np.random.randint(Z)

    ic(cx, cy, cz)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbz1 = np.clip(cz - cut_z // 2, 0, Z)
    bbx2 = np.clip(cx + cut_w // 2, minW, W)
    bby2 = np.clip(cy + cut_h // 2, minH, H)
    bbz2 = np.clip(cz + cut_z // 2, minZ, Z)

    return bbx1, bby1, bbz1, bbx2, bby2, bbz2



def patch_rand_drop(args, x, x_rep=None, max_drop=0.3, max_block_sz=0.25, tolr=0.05):
    c, h, w, z = x.size()
    n_drop_pix = np.random.uniform(0, max_drop) * h * w * z
    mx_blk_height = int(h * max_block_sz)
    mx_blk_width = int(w * max_block_sz)
    mx_blk_slices = int(z * max_block_sz)
    tolr = (int(tolr * h), int(tolr * w), int(tolr * z))
    total_pix = 0
    while total_pix < n_drop_pix:
        rnd_r = randint(0, h - tolr[0])
        rnd_c = randint(0, w - tolr[1])
        rnd_s = randint(0, z - tolr[2])
        rnd_h = min(randint(tolr[0], mx_blk_height) + rnd_r, h)
        rnd_w = min(randint(tolr[1], mx_blk_width) + rnd_c, w)
        rnd_z = min(randint(tolr[2], mx_blk_slices) + rnd_s, z)
        if x_rep is None:
            x_uninitialized = torch.empty(
                (c, rnd_h - rnd_r, rnd_w - rnd_c, rnd_z - rnd_s), dtype=x.dtype, device=dist.get_rank()
            ).normal_()
            x_uninitialized = (x_uninitialized - torch.min(x_uninitialized)) / (
                torch.max(x_uninitialized) - torch.min(x_uninitialized)
            )
            x[:, rnd_r:rnd_h, rnd_c:rnd_w, rnd_s:rnd_z] = x_uninitialized
        else:
            x[:, rnd_r:rnd_h, rnd_c:rnd_w, rnd_s:rnd_z] = x_rep[:, rnd_r:rnd_h, rnd_c:rnd_w, rnd_s:rnd_z]
        total_pix = total_pix + (rnd_h - rnd_r) * (rnd_w - rnd_c) * (rnd_z - rnd_s)
    return x


def rot_rand(args, x_s):
    img_n = x_s.size()[0]
    ic(x_s.size(), img_n)
    x_aug = x_s.detach().clone()
    device = x_s.device
    x_rot = torch.zeros(img_n).long().to(device)
    ic(x_rot.size())
    for i in range(img_n):
        x = x_s[i]
        orientation = np.random.randint(0, 4)
        if orientation == 0:
            pass
        elif orientation == 1:
            x = x.rot90(1, (2, 3))
        elif orientation == 2:
            x = x.rot90(2, (2, 3))
        elif orientation == 3:
            x = x.rot90(3, (2, 3))
        x_aug[i] = x
        x_rot[i] = orientation
    return x_aug, x_rot


def aug_rand(args, samples):
    img_n = samples.size()[0]
    x_aug = samples.detach().clone()
    for i in range(img_n):
        x_aug[i] = patch_rand_drop(args, x_aug[i])
        idx_rnd = randint(0, img_n)
        if idx_rnd != i:
            x_aug[i] = patch_rand_drop(args, x_aug[i], x_aug[idx_rnd])
    return x_aug

def get_sampler(dataset, dname, sampling, labels, batch_size, smote_strategy=None, seed=52, image_size=128, modal=None, transformsFunc=None, cfg=None):
    data_list = dataset.data if not isinstance(dataset, list) else dataset
    DATASETCLS = type(dataset) 
    if sampling == 'weighted':
        weights, counts = dataset.get_sample_weights()
        sampler = torch.utils.data.sampler.WeightedRandomSampler(weights, num_samples=len(data_list), replacement=True)
    elif sampling == 'SMOTE':
        suffix = 'notmaj' if smote_strategy != 'minority' else 'min'
        if isinstance(dataset, MultiChannelDataset) and os.path.exists(f"./data/{'_'.join(dataset.modal)}_{dname}_{'_'.join(labels)}_{suffix}_X_sm.npy"):
            X_sm = np.load(f"./data/{'_'.join(dataset.modal)}_{dname}_{'_'.join(labels)}_{suffix}_X_sm.npy")
            y_sm = list(np.load(f"./data/{'_'.join(dataset.modal)}_{dname}_{'_'.join(labels)}_{suffix}_y_sm.npy"))
            masks_sm = np.load(f"./data/{'_'.join(dataset.modal)}_{dname}_{'_'.join(labels)}_{suffix}_masks_sm.npy")

        elif not isinstance(dataset, MultiChannelDataset) and os.path.exists(f"./data/{dname}_{'_'.join(labels)}_{suffix}_X_sm.npy"):
            X_sm = np.load(f"./data/{dname}_{'_'.join(labels)}_{suffix}_X_sm.npy")
            y_sm = list(np.load(f"./data/{dname}_{'_'.join(labels)}_{suffix}_y_sm.npy"))
            masks_sm = np.load(f"./data/{dname}_{'_'.join(labels)}_{suffix}_masks_sm.npy")
        else:    
            ic("Running SMOTE")
            smote = SMOTE(sampling_strategy=smote_strategy.replace('-',' ').replace('_',' '), random_state=seed + dist.get_rank())
            raw_mris = []
            y = []
            keys = dataset.modal
            transform = transformsFuncd('val', image_size, keys=keys)
            masks = []
            for d in tqdm(data_list):
                y.append(d['label'])
                mask = []
                v = []
                for idx, mod in enumerate(dataset.modal):
                    d = transform(d)
                    if not mod in d or d[mod] is None or torch.isnan(d[mod]).any():
                        v.append(torch.zeros((1, image_size, image_size, image_size)))
                        mask.append(False)
                    else:
                        # ic(visit[mod].size())
                        v.append(visit[mod])
                        mask.append(True)
                stacked_v = torch.stack(v)
                raw_mris.append(stacked_v)
                masks.append(torch.LongTensor(mask))

                
            ic(len(raw_mris), len(y), len(masks))
            X = torch.cat(raw_mris).numpy().reshape(-1,len(dataset.modal)*image_size*image_size*image_size)
            ic(X.shape)
            # y = [d['label'] for d in data_list]
            X_sm, y_sm = smote.fit_resample(X, y)
            ic(X_sm.shape, len(y_sm))

            
        
            masks = torch.stack(masks)
            num_synthetic_samples = len(y_sm) - len(y)
            # generate random masks for the synthetic samples
            synthetic_masks = np.random.choice([0,1], size=(num_synthetic_samples, len(dataset.modal)))
            # synthetic_masks = np.tile(masks.mean(axis=0), (num_synthetic_samples, len(dataset.modal))).round().astype(int) 
            ic(synthetic_masks.shape)
            masks_sm = np.vstack([masks, synthetic_masks])
            ic(masks_sm.shape)
            np.save(f"./data/{'_'.join(dataset.modal)}_{dname}_{'_'.join(labels)}_{suffix}_masks_sm.npy", masks_sm)
            np.save(f"./data/{'_'.join(dataset.modal)}_{dname}_{'_'.join(labels)}_{suffix}_X_sm.npy", X_sm)
            np.save(f"./data/{'_'.join(dataset.modal)}_{dname}_{'_'.join(labels)}_{suffix}_y_sm.npy", np.asarray(y_sm))
            
        X_sm = torch.from_numpy(X_sm)
        masks_sm = torch.from_numpy(masks_sm)
        # y_sm = torch.LongTensor(y_sm)
        ic(X_sm.size(), masks_sm.size(), len(y_sm))
        data_list_sm = [{'visit':X_sm[idx,...].reshape(len(dataset.modal),image_size,image_size,image_size), 'label':l, 'mask': masks_sm[idx]} for (idx,l) in enumerate(y_sm)]
    
        keys = dataset.modal
        del dataset

        sm_transforms = Compose([ToMetaTensord(keys=keys, allow_missing_keys=True),
                                 FlipJitterd(keys=keys, allow_missing_keys=True),
                                 monai.transforms.RandGaussianSmoothd(keys=keys, prob=0.5, allow_missing_keys=True),
                                 MinMaxNormalized(keys=keys),
                                 ])
       
        dataset = DATASETCLS(cfg, datalist=data_list_sm, transform=sm_transforms)
        ic(dataset.get_sample_weights()[1])
        sampler = DistributedSampler(
            dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True
        )
        # sampler = StratifiedBatchSampler(torch.tensor(y_sm, dtype=int), batch_size=batch_size, shuffle=True)
    elif sampling == 'over':
        ros = RandomOverSampler(random_state=seed + dist.get_rank())
        X = torch.Tensor([i for i in range(len(data_list))]).unsqueeze(1) # to avoid loading data here, we just need the indices
        y = [d['label'] for d in data_list]
        X_ros, y_ros = ros.fit_resample(X, y)
        # retrieve the filenames from the generated indices 
        print(sorted(Counter(y_ros).items()))
        X_ros = X_ros.astype(int)
        ic(X_ros.shape, X_ros[4], y_ros[4])
        ic(data_list[int(X_ros[4])])
        data_list_ros = [data_list[int(X_ros[i])] for i in range(X_ros.shape[0])]
        ic(data_list_ros[0])
        dataset = DATASETCLS(cfg, datalist=data_list_ros, split="train", modal=cfg.modal, transform=dataset.transform)
        
        sampler = DistributedSampler(
            dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True
        )
        # train_sampler = StratifiedBatchSampler(torch.tensor(y_ros, dtype=int), batch_size=batch_size, shuffle=True)
    elif sampling == 'under':
        rus = RandomUnderSampler(random_state=seed + dist.get_rank())
        X = torch.Tensor([i for i in range(len(data_list))]).unsqueeze(1) # to avoid loading data here, we just need the indices
        y = [d['label'] for d in data_list]
        X_rus, y_rus = rus.fit_resample(X, y)
        # retrieve the filenames from the generated indices 
        print(sorted(Counter(y_rus).items()))
        X_rus = X_rus.astype(int)
        ic(X_rus.shape, X_rus[4], y_rus[4])
        ic(data_list[int(X_rus[4])])
        data_list_rus = [data_list[int(X_rus[i])] for i in range(X_rus.shape[0])]
        dataset = DATASETCLS(cfg, datalist=data_list_rus, split="train", transform=transformsFunc)
       
        # train_sampler = DistributedSampler(
        #     train_dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True
        # )
        weights, counts = dataset.get_sample_weights()
        print(weights,counts)
        # sampler = StratifiedBatchSampler(torch.tensor(y_rus, dtype=int), batch_size=batch_size, shuffle=True)
        sampler = DistributedSampler(
            dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True
        )
    elif sampling == 'stratified':
        y = [d["label"] for d in data_list]
        sampler = StratifiedBatchSampler(torch.tensor(y, dtype=int), batch_size=batch_size, shuffle=True)
    else:
        sampler = DistributedSampler(
            dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True
        )

    return sampler, dataset

def patient_level_split(dataset, split_ratio, criterion="majority", seed=42, idDescriptor="ID", labels=None):
    patient_labels = defaultdict(list)
    # get patient labels (aggregate by mode for example)
    
    df = pd.DataFrame(dataset.data)
    patient_ids = df[idDescriptor].unique()
    np.random.shuffle(patient_ids)

    # Split patient IDs into train/val/test
    num_total = len(patient_ids)
    num_train = int(split_ratio * num_total)
    num_val = (num_total - num_train) // 2
    
    train_pts = patient_ids[:num_train]
    val_pts = patient_ids[num_train:num_train + num_val]
    test_pts = patient_ids[num_train + num_val:]

    train_data = [datum for datum in dataset.data if datum[idDescriptor] in train_pts]
    val_data = [datum for datum in dataset.data if datum[idDescriptor] in val_pts]
    test_data = [datum for datum in dataset.data if datum[idDescriptor] in test_pts]

    ic(len(train_data), len(val_data), len(test_data))
    return train_data, val_data, test_data
    
class MultiEpochsDataLoader(torch.utils.data.DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False
        self.batch_sampler = _RepeatSampler(self.batch_sampler)
        self._DataLoader__initialized = True
        self.iterator = super().__iter__()
    def __len__(self):
        return len(self.batch_sampler.sampler)
    def __iter__(self):
        for i in range(len(self)):
            yield next(self.iterator)

class _RepeatSampler(object):
    def __init__(self, sampler):
        self.sampler = sampler
    def __iter__(self):
        while True:
            yield from iter(self.sampler)