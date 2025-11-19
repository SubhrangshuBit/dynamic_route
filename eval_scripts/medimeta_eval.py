#!/usr/bin/env python3
"""
Evaluation script for MedIMeta datasets.
Evaluates both pretrained CLIP and fine-tuned models on medical imaging datasets.
"""

import os
import torch
import numpy as np
from tqdm import tqdm
import pandas as pd
from datetime import datetime
from icecream import ic
# Import project modules
from utils import *
from models.huggingface_clip import get_model_from_config


def print_confusion_matrix(test_confusion, dataset_name, class_names=None):
    """
    Print confusion matrix as a nicely formatted contingency table.
    
    Args:
        test_confusion: List of accuracies for each class
        dataset_name: Name of the dataset
        class_names: Optional list of class names
    """
    if not test_confusion or len(test_confusion) == 0:
        print(f"No confusion matrix data available for {dataset_name}")
        return
    
    num_classes = len(test_confusion)
    
    # Generate class names if not provided
    if class_names is None:
        if dataset_name == 'dr_regular':
            class_names = [
                'Grade 0 (No DR)',
                'Grade 1 (Mild NPDR)', 
                'Grade 2 (Moderate NPDR)',
                'Grade 3 (Severe NPDR)',
                'Grade 4 (PDR)'
            ]
        elif dataset_name == 'fundus':
            class_names = ['Normal', 'Abnormal']
        elif dataset_name == 'bus':
            class_names = ['Normal', 'Benign', 'Malignant']
        elif dataset_name == 'mammo_calc':
            class_names = ['Benign', 'Malignant']
        elif dataset_name == 'mammo_mass':
            class_names = ['Benign', 'Malignant']
        else:
            class_names = [f'Class {i}' for i in range(num_classes)]
    
    # Ensure we have the right number of class names
    if len(class_names) != num_classes:
        class_names = [f'Class {i}' for i in range(num_classes)]
    
    print(f"\n{dataset_name.upper()} - Per-Class Accuracy (Confusion Matrix):")
    print("=" * 60)
    
    # Print header
    print(f"{'Class':<25} {'Accuracy':<10} {'Percentage':<10}")
    print("-" * 60)
    
    # Print each class accuracy
    for i, (class_name, accuracy) in enumerate(zip(class_names, test_confusion)):
        percentage = accuracy * 100
        print(f"{class_name:<25} {accuracy:<10.4f} {percentage:<10.2f}%")
    
    # Print summary statistics
    mean_accuracy = np.mean(test_confusion)
    std_accuracy = np.std(test_confusion)
    min_accuracy = np.min(test_confusion)
    max_accuracy = np.max(test_confusion)
    
    print("-" * 60)
    print(f"{'MEAN':<25} {mean_accuracy:<10.4f} {mean_accuracy*100:<10.2f}%")
    print(f"{'STD':<25} {std_accuracy:<10.4f} {std_accuracy*100:<10.2f}%")
    print(f"{'MIN':<25} {min_accuracy:<10.4f} {min_accuracy*100:<10.2f}%")
    print(f"{'MAX':<25} {max_accuracy:<10.4f} {max_accuracy*100:<10.2f}%")
    print("=" * 60)

def evaluate_pretrained_clip(config, device='cuda'):
    """
    Evaluate pretrained CLIP model on all datasets.
    
    Args:
        config: Experiment configuration
        device: Device to run evaluation on
    
    Returns:
        dict: Results for each dataset
    """
    print("Evaluating pretrained CLIP model...")
    
    # Load pretrained model
    model_config = config['model'].copy()
    model_config['bases'] = []  # No fine-tuned models
    pretrained_model = get_model_from_config(model_config, device)
    
    results = {}
    
    for dataset_config in config['dataset']:
        dataset_name = dataset_config['name']
        print(f"\nEvaluating {dataset_name} with pretrained CLIP...")
        
        # Load class vectors
        class_vectors = get_clip_encodings(dataset_config['clip_encodings']).to(device)
        if class_vectors is None:
            print(f"Skipping {dataset_name} - no class vectors found")
            continue
        
        # Prepare test loader
        test_config = dataset_config.copy()
        test_config['train_preprocess'] = pretrained_model.train_preprocess
        test_config['eval_preprocess'] = pretrained_model.val_preprocess
        
        try:
            test_loader = prepare_data(test_config)['test']['test']
            
            # Evaluate model
            test_acc, test_confusion, test_loss = evaluate_cliphead(pretrained_model, test_loader, 
                                      class_vectors=class_vectors, 
                                      return_loss = True, return_confusion = True,
                                      bin_task=test_config['bin_task'])
            
            results[f'{dataset_name}_pretrained'] = {
                'accuracy': test_acc*100.0, 
                'loss': test_loss, 
                'confusion': test_confusion, 
                'error': ''
            }
            print(f"{dataset_name} pretrained accuracy: {test_acc*100.0}")
            print(f"{dataset_name} pretrained loss: {test_loss}")
            print_confusion_matrix(test_confusion, dataset_name)
            
        except Exception as e:
            print(f"Error evaluating {dataset_name} with pretrained model: {e}")
            results[f'{dataset_name}_pretrained'] = {
                'accuracy': 0.0, 
                'loss': 0.0, 
                'confusion': [], 
                'error': str(e)
            }
    
    return results


def evaluate_finetuned_models(config, model_paths, device='cuda'):
    """
    Evaluate fine-tuned models on their respective datasets.
    
    Args:
        config: Experiment configuration
        model_paths: Dict mapping dataset names to model paths
        device: Device to run evaluation on
    
    Returns:
        dict: Results for each dataset
    """
    print("Evaluating fine-tuned models...")
    
    results = {}
    
    for dataset_config in config['dataset']:
        dataset_name = dataset_config['name']
        
        if dataset_name not in model_paths:
            print(f"No fine-tuned model found for {dataset_name}")
            continue
        
        print(f"\nEvaluating {dataset_name} with fine-tuned model...")
        
        try:
            # Load fine-tuned model
            model_path = model_paths[dataset_name]
            if not os.path.exists(model_path):
                print(f"Model not found: {model_path}")
                continue
            
            # Load model
            model_config = config['model'].copy()
            finetuned_model = get_model_from_config(model_config, device)
            finetuned_model.load_state_dict(torch.load(model_path, map_location=device))
            
            # Load class vectors
            class_vectors = get_clip_encodings(dataset_config['clip_encodings']).to(device)
            if class_vectors is None:
                print(f"Skipping {dataset_name} - no class vectors found")
                continue
            
            # Prepare test loader
            test_config = dataset_config.copy()
            test_config['train_preprocess'] = finetuned_model.train_preprocess
            test_config['eval_preprocess'] = finetuned_model.val_preprocess
            test_loader = prepare_data(test_config)['test']['test']
            
            # Evaluate model
            test_acc, test_confusion, test_loss = evaluate_cliphead(finetuned_model, test_loader, 
                                      class_vectors=class_vectors, 
                                      return_loss = True, return_confusion = True,
                                      bin_task=test_config['bin_task'])
            
            results[f'{dataset_name}_finetuned'] = {
                'accuracy': test_acc*100.0, 
                'loss': test_loss, 
                'confusion': test_confusion, 
                'error': ''
            }
            print(f"{dataset_name} fine-tuned accuracy: {test_acc*100.0}")
            print(f"{dataset_name} fine-tuned loss: {test_loss}")
            print_confusion_matrix(test_confusion, dataset_name)
            
        except Exception as e:
            print(f"Error evaluating {dataset_name} with fine-tuned model: {e}")
            results[f'{dataset_name}_finetuned'] = {
                'accuracy': 0.0, 
                'loss': 0.0, 
                'confusion': [], 
                'error': str(e)
            }
    
    return results

def evaluate_cross_dataset(config, model_paths, device='cuda'):
    """
    Evaluate cross-dataset performance of the model.
    """
    results = {}
    
    for dataset_config in config['dataset']:
        dataset_name = dataset_config['name']
        print(f"\nEvaluating {dataset_name} with cross finetuned models...")
        
        try:
            # Load cross finetuned model paths
            cross_model_paths = model_paths.copy()
            cross_model_paths.pop(dataset_name)
            ic(cross_model_paths)
            if len(cross_model_paths) == 0:
                print(f"No cross-dataset models found for {dataset_name}")
                continue

            # Load class vectors
            class_vectors = get_clip_encodings(dataset_config['clip_encodings']).to(device)
            if class_vectors is None:
                print(f"Skipping {dataset_name} - no class vectors found")
                continue
            
            # Prepare test loader
            for cross_model_name, cross_model_path in cross_model_paths.items():
                print(f"\nEvaluating {dataset_name} with cross finetuned model: {cross_model_name}...")
                # Load model
                cross_model = get_model_from_config(config['model'], device)
                cross_model.load_state_dict(torch.load(cross_model_path, map_location=device))
                
                test_config = dataset_config.copy()
                test_config['train_preprocess'] = cross_model.train_preprocess
                test_config['eval_preprocess'] = cross_model.val_preprocess
                test_loader = prepare_data(test_config)['test']['test']
                
                # Evaluate model
                test_acc, test_confusion, test_loss = evaluate_cliphead(cross_model, test_loader, 
                                      class_vectors=class_vectors, 
                                      return_loss = True, return_confusion = True,
                                      bin_task=test_config['bin_task'])
            
                results[f'{dataset_name}_cross_{cross_model_name}'] = {
                    'accuracy': test_acc*100.0, 
                    'loss': test_loss, 
                    'confusion': test_confusion,
                    'error': ''
                }
                print(f"Cross-dataset model: {cross_model_name} accuracy: {test_acc*100.0}, loss: {test_loss}")
                print_confusion_matrix(test_confusion, dataset_name)
                print("="*50)

        except Exception as e:
            print(f"Error evaluating {dataset_name} with cross-dataset model: {e}")
            results[f'{dataset_name}_cross_{cross_model_name}'] = {
                'accuracy': 0.0, 
                'loss': 0.0, 
                'confusion': [], 
                'error': str(e)
            }
    
    return results

def save_results(results, output_dir):
    """
    Save evaluation results to CSV file.
    
    Args:
        results: Dictionary of results
        output_dir: Directory to save results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare data for CSV
    data = []
    for key, result in results.items():
        if 'error' in result:
            data.append({
                'model': key,
                'accuracy': 0.0,
                'loss': 0.0,
                'confusion': [],
                'total': 0,
                'error': result['error']
            })
        else:
            data.append({
                'model': key,
                'accuracy': result['accuracy']*100.0,
                'loss': result['loss'],
                'confusion': result['confusion'],
                'error': ''
            })
    
    # Create DataFrame and save
    df = pd.DataFrame(data)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f'medimeta_eval_results_{timestamp}.csv')
    df.to_csv(output_file, index=False)
    
    print(f"Results saved to: {output_file}")
    return output_file


def main():
    """
    Main evaluation function.
    """
    # Configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load configuration
    config_name = 'medimeta_train'
    config = get_config_from_name(config_name, device=device)
    
    print("Configuration loaded:")
    print(f"Datasets: {[d['name'] for d in config['dataset']]}")
    print(f"Model: {config['model']['base_type']}")
    
    # Define paths to fine-tuned models (update these paths as needed)
    model_dir = "/projectnb/vkolagrp/sbit/KnOTS/models/medimeta/lora_rank16"  # Update this path
    model_paths = {
        'dr_regular': os.path.join(model_dir, 'dr_regular_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt'),
        'fundus': os.path.join(model_dir, 'fundus_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt'),
        'bus': os.path.join(model_dir, 'bus_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt'),
        'mammo_calc': os.path.join(model_dir, 'mammo_calc_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt'),
        'mammo_mass': os.path.join(model_dir, 'mammo_mass_lr_0.0003_wd_0.1_max_steps_10000_early_stopping_patience_5.pt'),
    }
    
    # Check which models exist
    existing_models = {k: v for k, v in model_paths.items() if os.path.exists(v)}
    print(f"Found fine-tuned models: {list(existing_models.keys())}")
    
    # Evaluate pretrained CLIP
    print("\n" + "="*50)
    print("EVALUATING PRETRAINED CLIP")
    print("="*50)
    pretrained_results = evaluate_pretrained_clip(config, device)
    
    # Evaluate fine-tuned models
    if existing_models:
        print("\n" + "="*50)
        print("EVALUATING FINE-TUNED MODELS")
        print("="*50)
        finetuned_results = evaluate_finetuned_models(config, existing_models, device)
        print("\n" + "="*50)
        print("EVALUATING CROSS-DATASET MODELS")
        print("="*50)
        cross_results = evaluate_cross_dataset(config, existing_models, device)
    else:
        print("No fine-tuned models found, skipping fine-tuned evaluation")
        finetuned_results = {}
    
    # Combine results
    all_results = {**pretrained_results, **finetuned_results, **cross_results}

    # Print summary
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    
    for dataset_name in [d['name'] for d in config['dataset']]:
        print(f"\n{dataset_name.upper()}:")
        
        pretrained_key = f'{dataset_name}_pretrained'
        if pretrained_key in all_results:
            acc = all_results[pretrained_key]['accuracy']
            print(f"  Pretrained CLIP: {acc:.4f}")
        
        finetuned_key = f'{dataset_name}_finetuned'
        if finetuned_key in all_results:
            acc = all_results[finetuned_key]['accuracy']
            print(f"  Fine-tuned:      {acc:.4f}")
        
        for cross_model_name in [k for k in all_results.keys() if k.startswith(f'{dataset_name}_cross_')]:
            acc = all_results[cross_model_name]['accuracy']
            print(f"  Cross-dataset:   {cross_model_name}: {acc:.4f}")
        
        print("="*50)

    # Save results
    # output_dir = "/projectnb/vkolagrp/sbit/KnOTS/results/medimeta"
    # save_results(all_results, output_dir)
    
    print("\nEvaluation completed!")


if __name__ == '__main__':
    main()
