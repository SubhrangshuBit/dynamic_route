import torch
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

from pathlib import Path
from ttas import get_tta_module
from data import prepare_dataset
from utils.reliability_diag import *
from attention_lora_analysis import *
from utils.tools import (print, seed_everything, accuracy)
warnings.filterwarnings(action="ignore")

def setup_experiment(expert, seed=0, set_id="dr_regular", arch="ViT-B/16", rank=8, alpha=1, dropout=0.25):
    """
    Setup the routing experiment with given parameters.
    
    Args:
        expert: Expert checkpoint path
        seed: Random seed for reproducibility
        set_id: Dataset ID to use
        arch: Model architecture
        rank: LoRA rank
        alpha: LoRA alpha
        dropout: Dropout rate
    
    Returns:
        tuple: (tta_module, val_loader, device)
    """
    # reproducibility
    seed_everything(seed)
    cudnn.benchmark = True
    device = 0
    torch.use_deterministic_algorithms(True, warn_only=True)
    
    # setup context initialization
    ctx_init = "a_photo_of_a"
    print(f"=> Dataset [{set_id}] with the prompt [{ctx_init}]")
    
    # model parameters
    pretrained = "openai" if "hf-hub" not in arch else "huggingface"
    position = "all"
    params = ["q", "k", "v"]
    
    # create TTA-ed module
    tta_module = get_tta_module(
        "Adapt",
        **dict(
            gpu=device,
            arch=arch, 
            seed=seed,
            model="clip", 
            ctx_init=ctx_init,
            
            # lora - only relevant for Adapt
            r=rank,
            lr=1e-4,
            eval=1,
            alpha=alpha,
            params=params,
            k_shot=4,
            n_iters=25,
            encoder="vision",
            position=position,
            dropout_rate=dropout,
            
            # weights
            pretrained="openai",
            lora_weights=[expert],
            routing_strategy="default"
        )
    )
    tta_module = tta_module.to(device)
    
    # create dataset
    val_dataset = prepare_dataset(
        tta_module,
        set_id,
        1,  # num_views of augmentations (1 => original image only)
        224,  # crop_resolution
        "DR level"  # task (classification)
    )
    
    # create dataloader
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,  # episodic TTA!
        shuffle=True,  # irrelevant 
        num_workers=1, 
        pin_memory=True,
        drop_last=False
    )
    
    # prepare the model for the current dataset
    tta_module.prepare_for_training(set_id, val_dataset)
    tta_module.eval()
    
    return tta_module, val_loader, device


def run_routing_experiment(seed=0, set_id="dr_regular", arch="ViT-B/16", rank=8, alpha=1, dropout=0.25):
    """
    Run the complete routing experiment.
    
    Args:
        seed: Random seed for reproducibility
        set_id: Dataset ID to use
        arch: Model architecture
        rank: LoRA rank
        alpha: LoRA alpha
        dropout: Dropout rate
    
    Returns:
        dict: Analysis results
    """
    # Low rank checkpoints (Experts)
    k_shot = None
    expert_dir = Path(f"./experts/{arch.replace('-', '').replace('/', '').lower()}")
    experts = [str(expert_file) for expert_file in expert_dir.glob(f"*/*/{k_shot}shots/seed{seed}/*_LoRA.pt")]
    print(f"Available set of {len(experts)} experts")
    
    results = {}
    summaries = {}
    for expert in experts:
        expert_name = expert.split("/")[2]
        print(f"Setting up routing experiment...{expert_name}")
        tta_module, val_loader, device = setup_experiment(expert, seed, set_id, arch, rank, alpha, dropout)
    
        print("Running attention embedding and LoRA analysis...")
        result = analyze_attention_embeddings_and_lora(tta_module, val_loader, device)
        results[expert_name] = result
        # Get summary
        summary = get_analysis_summary(result)
        summaries[expert_name] = summary
        
        # Print summary
        print(f"\nAnalysis complete!")
        print(f"Number of layers analyzed: {summary['num_layers']}")
        print(f"Number of layers with embeddings: {summary['layers_with_embeddings']}")
        print(f"Number of layers with similarities: {summary['layers_with_similarities']}")
        
        # Print first layer statistics
        if summary['layer_statistics']:
            first_layer = summary['layer_statistics'][0]
            print(f"\nFirst layer statistics:")
            for proj_type in ['q', 'k', 'v']:
                sim_stats = first_layer['similarity_stats'][proj_type]
                was_stats = first_layer['wasserstein_stats'][proj_type]
                sv_stats = first_layer['singular_value_stats'][proj_type]
                print(f"{proj_type.upper()} projection:")
                print(f"  Similarity - mean: {sim_stats['mean']:.4f}, std: {sim_stats['std']:.4f}")
                print(f"  Wasserstein - mean: {was_stats['mean']:.4f}")
                print(f"  Top 5 singular values: {sv_stats['top_5'][:3]}...")
    
    return results, summaries


def main():
    """
    Main function to run the routing experiment.
    """
    print("="*60)
    print("ROUTING EXPERIMENT")
    print("="*60)
    parser = argparse.ArgumentParser()
    parser.add_argument("--set_id", type=str, default="dr_regular")
    parser.add_argument("--arch", type=str, default="ViT-B/16")
    args = parser.parse_args()

    # Run the experiment
    results, summaries = run_routing_experiment(
        seed=0,
        set_id=args.set_id,
        arch=args.arch,
        rank=8,
        alpha=1,
        dropout=0.25,
    )
    
    for dist_metric in ["wasserstein", "similarity"]:
        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, sharey=True)
        q_ax, k_ax, v_ax = axes
        if dist_metric == "similarity":
            l = "Cosine"
        else:
            l = "OT"

        for expert_name, summary in summaries.items():
            layer_indices = [layer_stat['layer_idx'] for layer_stat in summary['layer_statistics']]
            mean_q = [layer_stat[f'{dist_metric}_stats']['q']['mean'] for layer_stat in summary['layer_statistics']]
            mean_k = [layer_stat[f'{dist_metric}_stats']['k']['mean'] for layer_stat in summary['layer_statistics']]
            mean_v = [layer_stat[f'{dist_metric}_stats']['v']['mean'] for layer_stat in summary['layer_statistics']]
            q_ax.plot(layer_indices, mean_q, marker='o', label=f'{expert_name}')
            k_ax.plot(layer_indices, mean_k, marker='s', label=f'{expert_name}')
            v_ax.plot(layer_indices, mean_v, marker='^', label=f'{expert_name}')

        for ax, name in zip(axes, ['Q', 'K', 'V']):
            ax.set_xlabel('Layer Index')
            ax.set_ylabel(f'Mean Absolute {l} Similarity')
            ax.set_title(f'{name} Mean {l} Similarity')
            ax.grid(True, alpha=0.3)
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.suptitle(f'Trend of Mean {l} Similarity Across Layers (All Experts)', fontsize=16)
        plt.tight_layout()
        plt.savefig(f"./results/routing_experiment_{args.arch.replace('-', '').replace('/', '').lower()}_{args.set_id}_{dist_metric}.png", 
                    dpi=300)
    
    print("\nExperiment completed successfully!")

    return results, summary


if __name__ == "__main__":
    main() 