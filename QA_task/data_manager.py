# coding=utf-8

import os
import ast
import nibabel as nib
from typing import Tuple, Union, Any, Dict, List

import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset


def is_black_slice(arr: np.ndarray, threshold: int = 1) -> bool:
    return arr.max() <= threshold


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


def load_nii_image_safe(
    file_path: str,
    *,
    rgb_mode: str = "grayscale",   # "grayscale" or "rgb"
    out_dtype = np.float32,
    scale_rgb_to_0_1: bool = True,
    return_affine: bool = False,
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
    return finish(vol)


class LoadNACCData(Dataset):
    def __init__(self, file_path):
        self.data = pd.read_csv(file_path)

    def __len__(self):
        return len(self.data)

    def aggregate_images(self, file_list: list) -> np.ndarray:
        """Aggregate multiple NIfTI files into a single tensor per modality."""
        images = []
        for fname in file_list:
            path = fname
            if os.path.exists(path):
                try:
                    img = load_nii_image_safe(path)

                    # print("The loaded img size: ", img.shape)
                    if img.ndim == 3:
                        smallest_dim_index = np.argmin(img.shape)

                        # Build new axes: move smallest to the end
                        new_axes_order = [i for i in range(img.ndim) if i != smallest_dim_index] + [smallest_dim_index]

                        # Transpose the array as per new axes order
                        img = np.transpose(img, axes=new_axes_order)

                        # Sampled slices
                        i = img.shape[-1]

                        img_min = img.min()
                        img_max = img.max()
                        if img_max > img_min:
                            img = 255 * (img - img_min) / (img_max - img_min)
                        else:
                            img = img * 0

                        for k in range(img.shape[-1]):
                            slice_ = img[..., k].astype(np.uint8)

                            # Skip black slices
                            if is_black_slice(slice_):
                                continue

                            images.append(Image.fromarray(slice_))

                    elif img.ndim == 4:
                        H, W, D, C = img.shape

                        # Iterate over channels
                        for c in range(C):
                            channel_img = img[..., c]

                            # Find smallest dimension
                            smallest_dim_index = np.argmin(channel_img.shape)

                            # Move smallest dimension to the end
                            new_axes_order = [i for i in range(channel_img.ndim) if i != smallest_dim_index] + [smallest_dim_index]
                            channel_img = np.transpose(channel_img, axes=new_axes_order)

                            # Normalize each channel
                            img_min = channel_img.min()
                            img_max = channel_img.max()
                            if img_max > img_min:
                                channel_img = 255 * (channel_img - img_min) / (img_max - img_min)
                            else:
                                channel_img = channel_img * 0

                            # Append slices to list
                            for k in range(channel_img.shape[-1]):
                                slice_ = channel_img[..., k].astype(np.uint8)

                                # 🔴 Skip black slices
                                if is_black_slice(slice_):
                                    continue

                                images.append(Image.fromarray(slice_))

                    else:
                        slice_ = img.astype(np.uint8)
                        if not is_black_slice(slice_):
                            images.append(Image.fromarray(slice_))

                except Exception as e:
                    print(f"Error loading {path}: {e}")

        return images

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # Get patient id
        naccid = str(row['naccid'])
        context = row['context']
        if isinstance(context, str):
            context = ast.literal_eval(context)

        # Extract fields with defaults if missing
        age = context.get('age', 'unknown')
        sex = context.get('sex', 'unknown')
        race = context.get('race', 'unknown')
        educ = context.get('education', 'unknown')

        # Format into natural-language sentence
        context = f"The patient is a {age}-year-old {race} {sex} with {educ} years of education."

        question = str(row['question'])
        options = str(row['options'])
        gt = str(row['correct_answer'])

        # Get modality map
        modality_map = row['image']
        if isinstance(modality_map, str):
            modality_map = ast.literal_eval(modality_map)

        # Load images for each modality
        # start_time = time.time()
        modality_images = {}
        for modality in modality_map:
            file_list = modality_map.get(modality, [])
            imgs = self.aggregate_images(file_list)
            if imgs is not None:
                modality_images[modality] = imgs

        # end_time = time.time()
        # elapsed_time = end_time - start_time
        # print(f"Program took {elapsed_time:.4f} seconds")

        # Compose prompt and k-shot if needed
        if len(modality_images.keys()) > 0:
            return {
                "naccid": naccid,
                "context": context,
                "image_path": row['image'],
                "image": modality_images,
                "question": question,
                "options": options,
                "gt": gt,
            }
        else:
            print(f"No images found for ID {naccid}, skipping.")
            return None
