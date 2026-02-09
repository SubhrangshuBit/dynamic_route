import os

VIT_ARCH = 'ViT-B-16-CLIP'                               # Model Architecture
MODEL_DIR = ''                                           # Model Directory
CACHE_DIR = '/projectnb/vkolagrp/sbit/huggingface'       # Where to cache HF pretrained checkpoints
HEAD_DIR = '/projectnb/vkolagrp/sbit/KnOTS/dataset/classification_heads'    # CLIP Head Directory

if VIT_ARCH == 'ViT-B-16-CLIP':
    BASE_TYPE = "openai/clip-vit-base-patch16"
elif VIT_ARCH == 'ViT-B-32-CLIP':
    BASE_TYPE = "openai/clip-vit-base-patch32"

config = {
    'dataset': 
    [
        {                                                
            'name': "dr_regular",
            'shuffle_train': True,                           
            'crop_ratio': 1.0,
            'clip_encodings': os.path.join(HEAD_DIR, VIT_ARCH, 'dr_regular_head.pt'),
            'val_fraction': .0,
            'batch_size': 32,
            'num_workers': 16,
            'task': 'DR level',
            'bin_task': False,
        },
        {                                                
            'name': "fundus",
            'shuffle_train': True,                           
            'crop_ratio': 1.0,
            'clip_encodings': os.path.join(HEAD_DIR, VIT_ARCH, 'fundus_head.pt'),
            'val_fraction': .0,
            'batch_size': 32,
            'num_workers': 16,
            'task': 'disease presence',
            'bin_task': True,
        },
        {                                                
            'name': "bus",
            'shuffle_train': True,                           
            'crop_ratio': 1.0,
            'clip_encodings': os.path.join(HEAD_DIR, VIT_ARCH, 'bus_head.pt'),
            'val_fraction': .0,
            'batch_size': 32,
            'num_workers': 16,
            'task': 'case category',
            'bin_task': False,
        },
        {                                                
            'name': "mammo_calc",
            'shuffle_train': True,                           
            'crop_ratio': 1.0,
            'clip_encodings': os.path.join(HEAD_DIR, VIT_ARCH, 'mammo_calc_head.pt'),
            'val_fraction': .0,
            'batch_size': 32,
            'num_workers': 16,
            'task': 'pathology',
            'bin_task': True,
        },
        {                                                
            'name': "mammo_mass",
            'shuffle_train': True,                           
            'crop_ratio': 1.0,
            'clip_encodings': os.path.join(HEAD_DIR, VIT_ARCH, 'mammo_mass_head.pt'),
            'val_fraction': .0,
            'batch_size': 32,
            'num_workers': 16,
            'task': 'pathology',
            'bin_task': True,
        },
    ],
    'model': 
    {
        'name': 'hf_clip',
        'base_type': BASE_TYPE,
        'cachedir': CACHE_DIR,
        'bases': [],
        'ft_config': 
        {
            'type': 'lora',
            'r': 16,
            'lora_alpha': 16,
            'target_modules': ["q_proj", "k_proj", "v_proj", "out_proj"],
            'lora_dropout': 0.1,
            'bias': "none",
        },
    },
    'eval_type': 'clip'
}