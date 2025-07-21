import ot
import torch
import numpy as np
import torch.nn.functional as F
from tqdm.auto import tqdm
from typing import Dict, List, Tuple, Any


def analyze_attention_embeddings_and_lora(tta_module, val_loader, device):
    """
    Analyze attention embeddings and LoRA adapters in ViT attention layers.
    
    This function:
    1. Registers forward hooks to store input token embeddings before QKV projection
    2. Calculates SVD of each LoRA expert adapter in q, k, v projections
    3. Calculates cosine similarity between token embeddings and first right singular vector
    4. Processes all batches and stores only the averages for the dataset
    
    Args:
        tta_module: The TTA module containing the CLIP model with LoRA adapters
        val_loader: DataLoader for validation data
        device: Device to run computations on (torch.device)
    
    Returns:
        dict: Dictionary containing:
            - token_embeddings: List of embeddings for each layer
            - lora_svd_results: SVD results for LoRA adapters in each layer
            - cosine_similarities: Average cosine similarities for each layer across all batches
    """
    # Lists to store results
    token_embeddings = []  # Store input embeddings before QKV projection
    lora_svd_results = []  # Store SVD results for LoRA adapters
    cosine_similarities = []  # Store cosine similarities
    wasserstein_distances = []  # Store Wasserstein distances
    
    # Get the image encoder from the CLIP model
    image_encoder = tta_module.model.image_encoder
    transformer = image_encoder.transformer
    
    # Register hooks for all attention layers
    hooks = []
    
    def create_hook_fn(layer_idx):
        def hook_fn(module, input, output):
            # input[0] contains the embeddings before QKV projection
            # Store the embeddings for this layer
            if len(token_embeddings) <= layer_idx:
                token_embeddings.append([])
            token_embeddings[layer_idx].append(input[0])
        return hook_fn
    
    # Register hooks on LayerNorm before attention (ln_1) for each layer
    for i, block in enumerate(transformer.resblocks):
        hook = block.ln_1.register_forward_hook(create_hook_fn(i))
        hooks.append(hook)
    
    # Process all batches to collect embeddings
    print("Collecting token embeddings from all batches...")
    total_batches = len(val_loader)
    for batch_idx, (images, target) in enumerate(val_loader):
        if batch_idx % 10 == 0:  # Progress indicator every 10 batches
            print(f"Processing batch {batch_idx}/{total_batches}")
            
        images = [img.to(torch.device(device), non_blocking=True) for img in images]
        images = torch.cat(images, dim=0)

        
        # Forward pass to trigger hooks
        with torch.cuda.amp.autocast() and torch.no_grad():
            _ = tta_module(images)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Calculate SVD for LoRA adapters, cosine similarities, and Wasserstein distances
    print("Calculating SVD, similarities, and Wasserstein distances...")
    for layer_idx, block in enumerate(transformer.resblocks):
        # Get LoRA adapters for this layer
        attn = block.attn
        
        # Extract LoRA weights for q, k, v projections
        q_lora = attn.q_proj.w_lora_A.data, attn.q_proj.w_lora_B.data
        k_lora = attn.k_proj.w_lora_A.data, attn.k_proj.w_lora_B.data
        v_lora = attn.v_proj.w_lora_A.data, attn.v_proj.w_lora_B.data
        
        # Calculate LoRA adapter matrices (B * A)
        q_adapter = q_lora[1] @ q_lora[0]  # Shape: [embed_dim, embed_dim]
        k_adapter = k_lora[1] @ k_lora[0]  # Shape: [embed_dim, embed_dim]
        v_adapter = v_lora[1] @ v_lora[0]  # Shape: [embed_dim, embed_dim]
        
        # Calculate SVD for each adapter
        q_U, q_S, q_Vh = torch.linalg.svd(q_adapter)
        k_U, k_S, k_Vh = torch.linalg.svd(k_adapter)
        v_U, v_S, v_Vh = torch.linalg.svd(v_adapter)
        
        # Store SVD results
        layer_svd = {
            'q': {'U': q_U, 'S': q_S, 'Vh': q_Vh},
            'k': {'U': k_U, 'S': k_S, 'Vh': k_Vh},
            'v': {'U': v_U, 'S': v_S, 'Vh': v_Vh}
        }
        lora_svd_results.append(layer_svd)
        
        # Calculate cosine similarities and Wasserstein distances for this layer
        if layer_idx < len(token_embeddings) and len(token_embeddings[layer_idx]) > 0:
            q_similarities = []
            k_similarities = []
            v_similarities = []
            q_wassersteins = []
            k_wassersteins = []
            v_wassersteins = []
            
            for batch_embeddings in tqdm(token_embeddings[layer_idx], total=len(token_embeddings[layer_idx])):
                # Cosine similarity with all right singular vectors, then mean
                q_sims = [torch.cosine_similarity(batch_embeddings, q_Vh[:, i], dim=-1) for i in range(q_Vh.shape[1])]
                k_sims = [torch.cosine_similarity(batch_embeddings, k_Vh[:, i], dim=-1) for i in range(k_Vh.shape[1])]
                v_sims = [torch.cosine_similarity(batch_embeddings, v_Vh[:, i], dim=-1) for i in range(v_Vh.shape[1])]
                q_sim = torch.stack(q_sims, dim=-1).mean(dim=-1)
                k_sim = torch.stack(k_sims, dim=-1).mean(dim=-1)
                v_sim = torch.stack(v_sims, dim=-1).mean(dim=-1)
                q_similarities.append(torch.abs(q_sim))
                k_similarities.append(torch.abs(k_sim))
                v_similarities.append(torch.abs(v_sim))
                
                # Wasserstein distance between all token embeddings and all principal components
                batch_emb_np = batch_embeddings.cpu().numpy().squeeze()  # shape: [num_tokens, embed_dim]
                q_vh_np = q_Vh.cpu().numpy().T  # shape: [embed_dim, embed_dim]
                k_vh_np = k_Vh.cpu().numpy().T
                v_vh_np = v_Vh.cpu().numpy().T
                
                # Uniform weights for both distributions
                a = np.ones(batch_emb_np.shape[0]) / batch_emb_np.shape[0]  # uniform weights for tokens
                b_q = np.ones(q_vh_np.shape[0]) / q_vh_np.shape[0]  # uniform weights for principal components
                b_k = np.ones(k_vh_np.shape[0]) / k_vh_np.shape[0]
                b_v = np.ones(v_vh_np.shape[0]) / v_vh_np.shape[0]
                
                # Compute Wasserstein distance between full matrices
                q_wass = ot.sliced_wasserstein_distance(batch_emb_np, q_vh_np, a, b_q)
                k_wass = ot.sliced_wasserstein_distance(batch_emb_np, k_vh_np, a, b_k)
                v_wass = ot.sliced_wasserstein_distance(batch_emb_np, v_vh_np, a, b_v)
                q_wassersteins.append(q_wass)
                k_wassersteins.append(k_wass)
                v_wassersteins.append(v_wass)
            
            # Average cosine similarities across batches
            q_similarity_avg = torch.stack(q_similarities).mean(dim=0)  # Average across batches
            k_similarity_avg = torch.stack(k_similarities).mean(dim=0)  # Average across batches
            v_similarity_avg = torch.stack(v_similarities).mean(dim=0)  # Average across batches
            
            layer_similarities = {
                'q': q_similarity_avg,
                'k': k_similarity_avg,
                'v': v_similarity_avg
            }
            cosine_similarities.append(layer_similarities)
            
            # Average Wasserstein distances across batches
            q_wass_avg = np.mean(q_wassersteins)
            k_wass_avg = np.mean(k_wassersteins)
            v_wass_avg = np.mean(v_wassersteins)
            wasserstein_distances.append({'q': q_wass_avg, 'k': k_wass_avg, 'v': v_wass_avg})
        else:
            wasserstein_distances.append({'q': None, 'k': None, 'v': None})
    
    return {
        'token_embeddings': token_embeddings,
        'lora_svd_results': lora_svd_results,
        'cosine_similarities': cosine_similarities,
        'wasserstein_distances': wasserstein_distances
    }


def visualize_analysis_results(results, layer_idx=0, save_path=None):
    """
    Visualize the analysis results for a specific layer.
    
    Args:
        results: Results from analyze_attention_embeddings_and_lora
        layer_idx: Layer index to visualize (default: 0)
        save_path: Path to save the plot (optional)
    """
    import matplotlib.pyplot as plt
    
    if layer_idx >= len(results['cosine_similarities']):
        print(f"Layer {layer_idx} not available. Max layer: {len(results['cosine_similarities'])-1}")
        return
    
    # Get data for the specified layer
    layer_similarities = results['cosine_similarities'][layer_idx]
    layer_svd = results['lora_svd_results'][layer_idx]
    
    # Create subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(f'Attention Analysis - Layer {layer_idx}', fontsize=16)
    
    # Plot absolute cosine similarities for all projections in a single plot
    sim_q = layer_similarities['q'].numpy()
    sim_k = layer_similarities['k'].numpy()
    sim_v = layer_similarities['v'].numpy()
    
    token_positions = np.arange(len(sim_q))
    
    axes[0].scatter(token_positions, sim_q, label='Q',)
    axes[0].scatter(token_positions, sim_k, label='K',)
    axes[0].scatter(token_positions, sim_v, label='V',)
    axes[0].set_title('Absolute Cosine Similarity vs Token Position')
    axes[0].set_xlabel('Token Position')
    axes[0].set_ylabel('|Cosine Similarity|')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot singular values for all projections in a single plot
    sv_q = layer_svd['q']['S'].numpy()
    sv_k = layer_svd['k']['S'].numpy()
    sv_v = layer_svd['v']['S'].numpy()
    
    sv_indices = np.arange(len(sv_q))
    
    axes[1].semilogy(sv_indices, sv_q, label='Q', linewidth=2)
    axes[1].semilogy(sv_indices, sv_k, label='K', linewidth=2)
    axes[1].semilogy(sv_indices, sv_v, label='V', linewidth=2)
    axes[1].set_title('Singular Values (log scale)')
    axes[1].set_xlabel('Singular Value Index')
    axes[1].set_ylabel('Singular Value')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def get_analysis_summary(results):
    """
    Get a summary of the analysis results.
    
    Args:
        results: Results from analyze_attention_embeddings_and_lora
    
    Returns:
        dict: Summary statistics
    """
    summary = {
        'num_layers': len(results['lora_svd_results']),
        'layers_with_embeddings': len(results['token_embeddings']),
        'layers_with_similarities': len(results['cosine_similarities']),
        'layers_with_wassersteins': len(results['wasserstein_distances']),
        'layer_statistics': []
    }
    
    for layer_idx in range(len(results['cosine_similarities'])):
        layer_sim = results['cosine_similarities'][layer_idx]
        layer_was = results['wasserstein_distances'][layer_idx]
        layer_svd = results['lora_svd_results'][layer_idx]
        
        layer_stats = {
            'layer_idx': layer_idx,
            'similarity_stats': {},
            'wasserstein_stats': {},
            'singular_value_stats': {}
        }
        
        # Calculate statistics for each projection type
        for proj_type in ['q', 'k', 'v']:
            sim = layer_sim[proj_type]
            was = layer_was[proj_type]
            sv = layer_svd[proj_type]['S']
            
            layer_stats['similarity_stats'][proj_type] = {
                'mean': float(sim.mean()),
                'std': float(sim.std()),
                'max': float(sim.max()),
                'min': float(sim.min()),
            }
            
            layer_stats['wasserstein_stats'][proj_type] = {
                'mean': float(was) if was is not None else None,
            }
            
            layer_stats['singular_value_stats'][proj_type] = {
                'top_5': sv[:5].tolist(),
                'sum': float(sv.sum()),
                'max': float(sv.max())
            }
        
        summary['layer_statistics'].append(layer_stats)
    
    return summary


# Example usage function
def run_attention_analysis_example(tta_module, val_loader, device):
    """
    Example function showing how to use the analysis functions.
    
    Args:
        tta_module: The TTA module
        val_loader: DataLoader
        device: Device
    """
    print("Running attention embedding and LoRA analysis...")
    
    # Run the main analysis
    results = analyze_attention_embeddings_and_lora(tta_module, val_loader, device)
    
    # Get summary
    summary = get_analysis_summary(results)
    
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
            sv_stats = first_layer['singular_value_stats'][proj_type]
            print(f"{proj_type.upper()} projection:")
            print(f"  Similarity - mean: {sim_stats['mean']:.4f}, std: {sim_stats['std']:.4f}")
            print(f"  Top 5 singular values: {sv_stats['top_5'][:3]}...")
    
    # Visualize first layer
    try:
        visualize_analysis_results(results, layer_idx=0)
    except Exception as e:
        print(f"Visualization failed: {e}")
    
    return results, summary


def plot_cosine_similarities_single(results, layer_idx=0, save_path=None):
    """
    Plot absolute cosine similarities for q, k, v projections in a single plot.
    
    Args:
        results: Results from analyze_attention_embeddings_and_lora
        layer_idx: Layer index to visualize (default: 0)
        save_path: Path to save the plot (optional)
    """
    import matplotlib.pyplot as plt
    
    if layer_idx >= len(results['cosine_similarities']):
        print(f"Layer {layer_idx} not available. Max layer: {len(results['cosine_similarities'])-1}")
        return
    
    # Get data for the specified layer
    layer_similarities = results['cosine_similarities'][layer_idx]
    
    # Create single plot
    plt.figure(figsize=(10, 6))
    
    # Plot absolute cosine similarities for all projections
    sim_q = layer_similarities['q'].numpy()
    sim_k = layer_similarities['k'].numpy()
    sim_v = layer_similarities['v'].numpy()
    
    token_positions = np.arange(len(sim_q))
    
    plt.plot(token_positions, sim_q, label='Q', linewidth=2, marker='o', markersize=4)
    plt.plot(token_positions, sim_k, label='K', linewidth=2, marker='s', markersize=4)
    plt.plot(token_positions, sim_v, label='V', linewidth=2, marker='^', markersize=4)
    
    plt.title(f'Absolute Cosine Similarity vs Token Position - Layer {layer_idx}')
    plt.xlabel('Token Position')
    plt.ylabel('|Cosine Similarity|')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()