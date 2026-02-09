import os

VIT_ARCH = 'ViT-B-16-CLIP'                               # Model Architecture
MODEL_DIR = '/projectnb/vkolagrp/sbit/KnOTS/models/medimeta/lora_rank16'                                           # Model Directory
CACHE_DIR = '/projectnb/vkolagrp/sbit/huggingface'       # Where to cache HF pretrained checkpoints
HEAD_DIR = '/projectnb/vkolagrp/sbit/KnOTS/dataset/classification_heads'    # CLIP Head Directory


config = {
    'dataset': [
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
    'model': {
        'name': 'hf_clip',
        'base_type': "openai/clip-vit-base-patch16",
        'cachedir': CACHE_DIR,
        'bases': [
            # Path to model checkpoints stored locally - ViT-B-16, rank-16 models
            f'{MODEL_DIR}/dr_regular_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt',  
            f'{MODEL_DIR}/fundus_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt',
            f'{MODEL_DIR}/bus_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt',  
            f'{MODEL_DIR}/mammo_calc_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt',  
            f'{MODEL_DIR}/mammo_mass_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt',  
        ],
        'ft_config': {
            'type': 'lora',
            'r': 16,
            'lora_alpha': 16,
            'target_modules': ["q_proj", "k_proj", "v_proj", "out_proj"],
            'lora_dropout': 0.1,
            'bias': "none",
        },
    },
    'task_merge_config': {
        'representation': 'svd-vector',
        'sign_resolve_mode': 'sum_of_values',
        'scaling_coeffs': .7, #[.6],
        'topK': 100,
        'merge_method': 'ties',
        'merging_type': 'mean',
        'concat_across_output': True,   # When True: U is of size O x nI; False: U is of size I x nO
        'dare': True,
        'dare_pruning_coeffs' : 0.1,
        'dare_seed': 421,
        # --- Our hyperparameters --- #
        'similarity_metric': 'mahalanobis',
        'similarity_threshold': 0.10,
        'per_layer_topK': 2,
        'token_mode': 'cls',
        'projection_filter': None,
        # ---------------------------- #        
    },
    'eval_type': 'clip',
}

