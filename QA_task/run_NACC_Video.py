#!/usr/bin/env python
# coding=utf-8

import os
import sys
import io
import re
import json
import uuid
import yaml
import base64
import random
import logging
import argparse
import tempfile
from datetime import datetime

import cv2
import torch
import imageio
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from vllm import LLM, SamplingParams

from data_manager import LoadNACCData
from utils import (
    CustomStream,
    select_slices,
    pil_to_base64_url,
    extract_answer,
    set_seeds,
)


def generate_unique_video_path(video_folder, prefix="temp_video", ext=".mp4"):
    os.makedirs(video_folder, exist_ok=True)

    while True:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        rand = uuid.uuid4().hex  # 32 hex chars (~128 bits)
        filename = f"{prefix}_{timestamp}_{rand}{ext}"
        path = os.path.join(video_folder, filename)

        if not os.path.exists(path):
            return path


def images_to_video(images, video_folder="/scratch/1043864.1.h200"):
    """
    Convert a list of PIL images to a video file using all images as frames.
    Ensures Qwen3-VL minimum frame and size requirements.
    Tries OpenCV first; if it produces only one frame, falls back to imageio.
    """
    if not images:
        raise ValueError("No images provided for video creation.")

    os.makedirs(video_folder, exist_ok=True)

    # --- Convert and ensure consistent RGB + minimum size ---
    safe_images = []
    for img in images:
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        if w < 32 or h < 32:
            img = img.resize((max(32, w), max(32, h)), Image.BICUBIC)
        safe_images.append(img)

    # --- Determine target (uniform) size ---
    # Use the largest width/height to avoid cropping or padding mismatches
    # max_w = max(img.width for img in safe_images)
    # max_h = max(img.height for img in safe_images)
    max_w = 112
    max_h = 112

    # --- Resize all images to same size (if needed) ---
    uniform_images = [img.resize((max_w, max_h), Image.BICUBIC) for img in safe_images]

    # --- Ensure ≥ 2 frames ---
    if len(uniform_images) == 1:
        print("⚠️ Only one image provided — duplicating it for video creation.")
        uniform_images.append(uniform_images[0].copy())

    # --- Unique video filename ---
    video_path = generate_unique_video_path(video_folder)
    # print(f"Saving video to: {video_path}")

    # --- Try OpenCV first ---
    fps = 1
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, fps, (max_w, max_h))
    for img in uniform_images:
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        out.write(frame)
    out.release()

    # --- Check frame count ---
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # --- Fallback to imageio if OpenCV failed ---
    if frame_count < 2:
        print(f"⚠️ OpenCV video has only {frame_count} frame(s); falling back to imageio...")
        frames = [np.array(img) for img in uniform_images]
        imageio.mimsave(video_path, frames, format="FFMPEG", fps=2)

        # Verify again
        try:
            reader = imageio.get_reader(video_path)
            frame_count = reader.count_frames()
            reader.close()
        except Exception:
            frame_count = len(uniform_images)

    if frame_count < 2:
        raise ValueError(f"❌ Video file only contains {frame_count} frame(s); at least 2 required by Qwen3-VL.")

    # print(f"✅ Saved valid video ({frame_count} frames, {max_w}×{max_h}) to: {video_path}")
    return video_path


def main(args, dataset, llm, video_folder):
    predictions = []
    ground_truths = []
    all_results = []

    batch_size = 1024
    num_samples = len(dataset)
    for start_idx in range(0, num_samples, batch_size):
        batch = []
        batch_predictions = []
        batch_ground_truths = []
        results = []
        for idx in range(start_idx, min(start_idx + batch_size, num_samples)):
            sample = dataset[idx]
            if sample is not None:
                batch.append(sample)

        prompts = []
        for sample_id, sample in enumerate(batch):
            sample_id += start_idx

            # Initialize the conversation
            conversation = [{"role": "user", "content": []}]

            # Test sample
            print(f"\n[Sample {sample_id}] ID: {sample['naccid']}")

            # Get all the modalities
            image_keys = list(sample['image'].keys())
            modalities_str = ", ".join(image_keys)
            content = [{
                "type": "text",
                "text": f"Patient information and medical imaging ({modalities_str}): {sample['context'].strip()} "
            }]

            if len(image_keys) > 10:
                num_slice = args.max_num_slices // 2
            else:
                num_slice = args.max_num_slices
            
            if args.max_num_slices == 1:
                num_slice = 1

            keys, selected = select_slices(sample=sample, num_slice=num_slice)
            for index, item in enumerate(selected):
                content.append({"type": "text", "text": f"\nThe following are the MRI {keys[index]} imaging series: "})
                video_file = images_to_video(item, video_folder)  # item is a list of PIL Images
                video_file = os.path.abspath(video_file)

                # Add to vLLM content
                content.append({
                    "type": "video_url",
                    "video_url": {
                        "url": f"file://{video_file}"
                    }
                })

                print(f"The selected number of {keys[index]} slices: ", len(item))

            content.append({
                "type": "text",
                "text": f"\nQuestion: {sample['question']}\n{sample['options']}\n"
                        f"Directly answer the best option, followed by a clear explanation that incorporates the patient’s context and any relevant imaging findings."
            })
            for item in content:
                conversation[0]["content"].append(item)
            prompts.append(conversation)

        # Run vLLM inference
        outputs = llm.chat(prompts, sampling_params, use_tqdm=True)
        for response, sample in zip(outputs, batch):
            response = response.outputs[0].text
            prediction = extract_answer(completion=response, option_range="a-dA-D")
            if prediction is None:
                prediction = "unknown"
            print(f"Response: {response}\nPrediction: {prediction}\n")
            predictions.append(prediction)
            batch_predictions.append(prediction)

            # Get ground truth
            print(f"Ground truth: {sample['gt']}\n")
            ground_truths.append(sample['gt'])
            batch_ground_truths.append(sample['gt'])

            # Save the case as well as the response using JSON
            temp = {
                "id": sample['naccid'],
                "context": sample['context'],
                "image": sample['image_path'],
                "question": sample['question'],
                "options": sample['options'],
                'response': response,
                'prediction': prediction,
                'answer': sample['gt']
            }
            results.append(temp)
            all_results.append(temp)

        # Classification metrics
        accuracy = accuracy_score(batch_ground_truths, batch_predictions)
        precision = precision_score(batch_ground_truths, batch_predictions, average="macro", zero_division=0)
        recall = recall_score(batch_ground_truths, batch_predictions, average="macro", zero_division=0)
        f1 = f1_score(batch_ground_truths, batch_predictions, average="macro", zero_division=0)
        print(f"BATCH Accuracy:  {accuracy:.4f}")
        print(f"BATCH Precision: {precision:.4f}")
        print(f"BATCH Recall:    {recall:.4f}")
        print(f"BATCH F1-score:  {f1:.4f}")
        print("-" * 100, "\n\n\n\n")

        dataset_name = os.path.basename(args.dataset_path)
        dataset_name = dataset_name.replace(".csv", "")
        save_dir = f"vLLM_NACC_Video_results/{args.model_name}/{dataset_name}"
        os.makedirs(save_dir, exist_ok=True)
        save_path = f"{save_dir}/results_{start_idx}_{min(start_idx + batch_size, num_samples)}.json"
        with open(save_path, 'w', encoding='utf-8') as file:
            json.dump(results, file, ensure_ascii=False, indent=4)
        print('Successfully save the batch output.')

    # Classification metrics
    accuracy = accuracy_score(ground_truths, predictions)
    precision = precision_score(ground_truths, predictions, average="macro", zero_division=0)
    recall = recall_score(ground_truths, predictions, average="macro", zero_division=0)
    f1 = f1_score(ground_truths, predictions, average="macro", zero_division=0)
    print(f"FINAL Accuracy:  {accuracy:.4f}")
    print(f"FINAL Precision: {precision:.4f}")
    print(f"FINAL Recall:    {recall:.4f}")
    print(f"FINAL F1-score:  {f1:.4f}")

    save_path = f"{save_dir}/all_results.json"
    with open(save_path, 'w', encoding='utf-8') as file:
        json.dump(all_results, file, ensure_ascii=False, indent=4)
    print('Successfully save all the output.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multimodal inference and evaluate results.")
    parser.add_argument("--model_name", type=str, default="google/medgemma-27b-it")

    # Dataset
    parser.add_argument("--dataset_path", type=str, default="/projectnb/vkolagrp/sbit/vlm_mri/dataset/nacc/nacc_mcq_pairs_0.csv")
    parser.add_argument("--result_dir", type=str, default="vLLM_Video_logs")
    parser.add_argument("--video_folder", type=str, default="/scratch/1043864.100000.h200")
    parser.add_argument("--max_num_slices", type=int, default=256)
    args = parser.parse_args()

    # Get the current date and time
    time = datetime.now()

    # Create a subdirectory with the current date
    dir = os.path.join(args.result_dir, time.strftime("%Y-%m-%d"))
    os.makedirs(dir, exist_ok=True)

    # Create a log file with the exact time as the file name
    name = time.strftime("%H-%M-%S.log.txt")
    path = os.path.join(dir, name)

    # Configure the logging module to write to the log file
    logging.basicConfig(
        filename=path,
        level=logging.INFO,  # Adjust the log level as needed
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Redirect sys.stdout to the custom stream
    stream = CustomStream(path, sys.stdout)
    sys.stdout = stream

    print(f"Model: {args.model_name}")
    print(f"Dataset: {os.path.basename(args.dataset_path)}")
    print(f"The maximum number of slices: {args.max_num_slices}")

    # Set a seed to avoid randomness
    set_seeds()

    num_gpus = torch.cuda.device_count()
    print(f"Number of GPUs available: {num_gpus}")

    if num_gpus > 0:
        for i in range(num_gpus):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("No GPU detected.")

    print("\n\n\n\n")
    if "medgemma" in args.model_name:
        # https://huggingface.co/google/medgemma-4b-it/blob/main/config.json#L61
        max_model_len = 131072
        max_tokens = 8192
    elif "Qwen" in args.model_name:
        # https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct/blob/main/tokenizer_config.json#L234
        # https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-VL.html#qwen3-vl-235b-a22b-instruct
        max_model_len = 262144
        max_tokens = 8192
    else:
        # https://huggingface.co/chaoyinshe/llava-med-v1.5-mistral-7b-hf/blob/main/config.json#L22q
        max_model_len = 262144
        max_tokens = 8192

    # Load sampling parameters with vLLM
    sampling_params = SamplingParams(
        temperature=0,
        top_p=1,
        max_tokens=max_tokens,
    )
    video_folder = args.video_folder
    os.makedirs(video_folder, exist_ok=True)

    llm = LLM(
        model=args.model_name,
        trust_remote_code=True,
        max_model_len=max_model_len,
        tensor_parallel_size=num_gpus,
        allowed_local_media_path=video_folder
    )

    # Load NACC dataset
    dataset = LoadNACCData(file_path=args.dataset_path)

    main(args, dataset, llm, video_folder)
    sys.stdout = sys.__stdout__
