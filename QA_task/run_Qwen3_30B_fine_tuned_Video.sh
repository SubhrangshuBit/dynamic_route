#!/bin/sh

mamba activate H200_vLLM
export TRANSFORMERS_CACHE=/projectnb/vkolagrp/brucejia/.cache
export HF_HOME=/projectnb/vkolagrp/brucejia/.cache
export HF_DATASETS_CACHE=/projectnb/vkolagrp/brucejia/.cache
export TRITON_CACHE_DIR=/projectnb/vkolagrp/brucejia/triton/.triton
export VLLM_CACHE_DIR="/projectnb/vkolagrp/brucejia/.cache"
export TORCH_COMPILE_CACHE_DIR="/projectnb/vkolagrp/brucejia/.cache"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export UV_CACHE_DIR=/projectnb/vkolagrp/brucejia/.cache/UV_CACHE
module load java/21.0.4
module load gcc/12.2.0

CUDA_VISIBLE_DEVICES=1 python run_NACC_Video.py --model_name "/projectnb/vkolagrp/brucejia/Diala/VLM_VIDEO/save_folder/checkpoint-125" --dataset_path "nacc_mcq_pairs_new_0.csv" --video_folder "/scratch/checkpoint-125/1043864.100000.h200"
CUDA_VISIBLE_DEVICES=1 python run_NACC_Video.py --model_name "/projectnb/vkolagrp/brucejia/Diala/VLM_VIDEO/save_folder/checkpoint-125" --dataset_path "nacc_mcq_pairs_new_1.csv" --video_folder "/scratch/checkpoint-125/1043864.100000.h200"
CUDA_VISIBLE_DEVICES=1 python run_NACC_Video.py --model_name "/projectnb/vkolagrp/brucejia/Diala/VLM_VIDEO/save_folder/checkpoint-125" --dataset_path "nacc_mcq_pairs_new_2.csv" --video_folder "/scratch/checkpoint-125/1043864.100000.h200"
CUDA_VISIBLE_DEVICES=1 python run_NACC_Video.py --model_name "/projectnb/vkolagrp/brucejia/Diala/VLM_VIDEO/save_folder/checkpoint-125" --dataset_path "nacc_mcq_pairs_new_3.csv" --video_folder "/scratch/checkpoint-125/1043864.100000.h200"
CUDA_VISIBLE_DEVICES=1 python run_NACC_Video.py --model_name "/projectnb/vkolagrp/brucejia/Diala/VLM_VIDEO/save_folder/checkpoint-125" --dataset_path "nacc_mcq_pairs_new_4.csv" --video_folder "/scratch/checkpoint-125/1043864.100000.h200"
