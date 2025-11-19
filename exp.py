import os
import torch
import numpy as np
from icecream import ic
from copy import deepcopy

from utils import *
from masking_ops import masked_merge
from task_merger import get_merge_handler

# ------------------------------------------------------------ #
# --------------------- Main function ------------------------ #
# ------------------------------------------------------------ #
EVAL_SPLIT = 'test'
BIGSEED = 420
set_seed(BIGSEED)
# Get config
CONFIG_NAME = 'vitL_r16_knots_ties'
# CONFIG_NAME = 'vitL_r16_knots_dare_ties'
print("Running with config: ", CONFIG_NAME)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
raw_config = get_config_from_name(CONFIG_NAME, device=device)
# Get clip encodings
all_clip_encodings = [get_clip_encodings(i['clip_encodings']) for i in raw_config['dataset']]
config = prepare_experiment_config(raw_config)
dataset_names = np.array([i['name'] for i in raw_config['dataset']])
dataloaders = np.array([i for i in config['data']])

fine_tuned_acc_rank16_ViTB16 = {
        'dr_regular' : 62.75,
        'fundus' : 90.16,
        'bus' : 80.77,
        'mammo_calc' : 70.55,
        'mammo_mass' : 64.81,
    }
fine_tuned_acc = fine_tuned_acc_rank16_ViTB16

# Create the merge class
with torch.no_grad():
    all_results = deepcopy(config['task_merge_config'])
    print('Creating Merge')
    # iniitalize merging function
    models = np.array([i.cpu() for i in config['models']['bases']])
    MergeClass = get_merge_handler(config['task_merge_config']['representation'])
    Merge = MergeClass(
            deepcopy(models), 
            pretrained_model=deepcopy(config['models']['new']), # The new model where merged adapters are added
            param_handler=config['param_handler'],
            device=device,
            merge_config=config['task_merge_config'],
        )
    Merge.transform(config['task_merge_config'])

    # Get ingredients
    ingredients = Merge.ingredients
    ftms_others = ingredients['ftms_others']
    ptm_reference_params = ingredients['ptm_reference_params']
    U = ingredients['U']
    task_Ss = ingredients['task_Ss']
    task_sVs = ingredients['task_sVs']

    # Apply DARE if needed
    if config['task_merge_config'].get('dare', False):
        print("Applying DARE")
        task_sVs = Merge.apply_dare(
            task_sVs, 
            config['task_merge_config']['dare_pruning_coeffs'], 
            config['task_merge_config']['dare_seed']
        )
    
    # -------------------- FIRST PASS ---------------------- #
    # -------------------- SETUP ---------------------- #
    # Get our hyperparameters
    token_mode = config['task_merge_config'].get('token_mode', 'cls')
    per_layer_top_k = config['task_merge_config'].get('per_layer_topK', 3)
    similarity_threshold = config['task_merge_config'].get('similarity_threshold', 0.01)
    similarity_metric = config['task_merge_config'].get('similarity_metric', 'cosine')
    projection_filter = config['task_merge_config'].get('projection_filter', None)  # e.g., ['q_proj', 'k_proj'] or None for all
    
    # Filter layer names by projection type if specified (before computing principal components)
    all_layer_names = list(task_sVs[0].keys()) if len(task_sVs) > 0 else []
    if projection_filter is not None:
        if isinstance(projection_filter, str):
            projection_filter = [projection_filter]
        # Filter to only include layers with specified projections
        filtered_layer_names = []
        for layer_name in all_layer_names:
            # Check if layer name contains any of the specified projections
            if any(f'.{proj}.' in layer_name or f'.{proj}.base_layer' in layer_name 
                   for proj in projection_filter):
                filtered_layer_names.append(layer_name)
        all_layer_names = filtered_layer_names
        print(f"Filtered to {len(all_layer_names)} layers matching projections: {projection_filter}")
    
    # Pre-compute principal components for filtered layers only
    print("Computing principal components for all layers...")
    # Filter task_sVs to only include filtered layers
    if projection_filter is not None:
        filtered_task_sVs = []
        for task_sV_dict in task_sVs:
            filtered_dict = {k: v for k, v in task_sV_dict.items() if k in all_layer_names}
            filtered_task_sVs.append(filtered_dict)
        principal_components = compute_principal_components_per_layer(filtered_task_sVs)
    else:
        principal_components = compute_principal_components_per_layer(task_sVs)

    print('Evaluate Merged Model on Each Dataset')
    print("Using config: ", config['task_merge_config'])
    avg_accuracy = 0.
    avg_norm_accuracy = 0.
    for i, loader_dict in enumerate(dataloaders):
        loader = loader_dict['test'][EVAL_SPLIT]
        class_vectors = all_clip_encodings[i].to(device)
        # Initialize counters for overall accuracy
        correct = 0
        total = 0
        # Initialize counters for each class
        totals = np.array([0] * class_vectors.shape[0])
        corrects = np.array([0] * class_vectors.shape[0])


        losses = []
        loss_fn = CrossEntropyLoss()
        
        # Storage for layer inputs (captured via hooks)
        layer_inputs = {}
        hook_handles = []
        def create_hook_fn(layer_name):
            """Create a hook function to capture layer inputs."""
            def hook_fn(module, input, output):
                if isinstance(input, tuple):
                    x = input[0]
                else:
                    x = input
                layer_inputs[layer_name] = x.detach()
            return hook_fn
        
        # -------------------- DATA COLLECTION ---------------------- #
        print("Registering hooks to capture layer inputs...")
        base_model = deepcopy(Merge.pretrained_model).to(device)
        vision_model = base_model.vision_model
        
        # Use filtered layer names (already filtered above if projection_filter was specified)
        layer_names = all_layer_names
        
        # Register hooks for each layer
        for layer_name in layer_names:
            # Parse layer name to get module path
            # Format: vision_model.base_model.model.encoder.layers.{i}.self_attn.{proj_name}.base_layer
            module_path = layer_name.replace('.base_layer', '')
            if module_path.startswith('vision_model.'):
                module_path = module_path[len('vision_model.'):]
            
            try:
                module = recursively_getattr(vision_model, module_path)
                hook_fn = create_hook_fn(layer_name)
                handle = module.register_forward_hook(hook_fn)
                hook_handles.append(handle)
            except Exception as e:
                print(f"Warning: Could not register hook for {layer_name}: {e}")
        
        print(f"Registered {len(hook_handles)} hooks")
        
        # -------------------- SECOND PASS ---------------------- #
        for inputs, labels in tqdm(loader, 'Evaluating with per-layer adapter selection'):
            if isinstance(inputs, dict):
                x = inputs['pixel_values']
            else:
                x = inputs
            
            # Clear layer inputs from previous iteration
            layer_inputs.clear()
            
            # Forward pass to capture layer inputs
            with torch.no_grad():
                _ = base_model(inputs.to(device))
            
            # Now we have layer inputs captured in layer_inputs dict
            # Generate masks for each layer based on captured inputs
            layer_masks = {}
            for layer_name in layer_names:
                if layer_name not in layer_inputs:
                    continue
                
                if layer_name not in principal_components:
                    continue
                
                # Extract token from layer input
                layer_input = layer_inputs[layer_name]
                layer_token = extract_token(layer_input, token_mode=token_mode)
                
                # Get principal components for this layer
                pcs_list = principal_components[layer_name]
                
                # Generate mask for this layer
                mask = topk_similar_mask_per_layer(
                    layer_token, 
                    pcs_list, 
                    topK=per_layer_top_k, 
                    similarity_threshold=similarity_threshold,
                    similarity_metric=similarity_metric
                )
                layer_masks[layer_name] = mask
            
            # Merge adapters per layer using masks
            # Convert task_sVs to representations per layer
            merged_sVs_per_layer = {}
            for layer_name in layer_names:
                if layer_name not in layer_masks:
                    continue

                mask = layer_masks[layer_name]
                if mask.sum() == 0:  # No adapters selected
                    continue
                
                # Get task_sVs for this layer from all adapters
                layer_sVs = [task_sV_dict[layer_name] for task_sV_dict in task_sVs if layer_name in task_sV_dict]
                
                # Select only the adapters indicated by mask
                selected_indices = torch.where(mask)[0].tolist()
                
                selected_sVs = [layer_sVs[idx] for idx in selected_indices]
                
                if len(selected_sVs) == 0:
                    continue
                
                # Convert to representations (flattened vectors) for merging
                selected_reps = torch.stack([sv.flatten() for sv in selected_sVs], dim=0)  # [num_selected, param_dim]
                
                # Get weights for selected adapters
                selected_weights = None
                if isinstance(config['task_merge_config']['scaling_coeffs'], (list, np.ndarray, torch.Tensor)):
                    if len(selected_indices) <= len(config['task_merge_config']['scaling_coeffs']):
                        if isinstance(config['task_merge_config']['scaling_coeffs'], torch.Tensor):
                            selected_weights = config['task_merge_config']['scaling_coeffs'][selected_indices]
                        else:
                            selected_weights = torch.tensor(config['task_merge_config']['scaling_coeffs'])[selected_indices]
                
                # Merge selected adapters
                # masked_merge expects vectors as a tensor where dim=0 is the adapter dimension
                merged_sV_flat = masked_merge(
                    merge_func=config['task_merge_config'].get('merging_type', 'mean'),
                    vectors=selected_reps,  # Tensor [num_selected, param_dim]
                    weights=selected_weights
                )
                
                # Reshape back to original sV shape
                merged_sVs_per_layer[layer_name] = merged_sV_flat.reshape(selected_sVs[0].shape)
            
            # Reconstruct merged state dict per layer
            # First, create a template from task_sVs[0]
            template_sV_dict = task_sVs[0].copy()
            for layer_name in merged_sVs_per_layer:
                template_sV_dict[layer_name] = merged_sVs_per_layer[layer_name]
            
            # Convert to state dict format
            pre_merge_sVs_dict = Merge.representation_helper.rep_to_state_dict(
                Merge.representation_helper.directions_to_reps([template_sV_dict])[0],
                task_sVs[0]
            )
            
            # Apply Ss on Vs
            rescaled_Vs = Merge.apply_Ss_on_Vs([pre_merge_sVs_dict], task_Ss)[0]
            
            # Reconstruct merged state dict
            merged_sd = Merge.reconstruct_merged_sd(U, rescaled_Vs)
            
            # Merge other parameters if needed
            merging_fn = lambda x: get_merging_fn(config['task_merge_config']['merge_method'])(
                x, **config['task_merge_config'], weights=config['task_merge_config']['scaling_coeffs']
            )
            if config['task_merge_config'].get('merge_other_params', False):
                merged_others, _ = Merge.representation_helper(ftms_others, merging_fn=merging_fn)
                merged_sd = Merge.add_others(merged_sd, merged_others)
            
            # Convert to state dict format
            merged_sd = Merge.matrix_to_state_dict(merged_sd, ptm_reference_params)
            
            # Add merged sd to the pretrained model
            merged_base = deepcopy(Merge.pretrained_model)
            merged_model = Merge.add_task_parameters(
                merged_base, 
                merged_sd, 
                concat_across_output=config['task_merge_config'].get('concat_across_output', True),
                scaling_coeffs=config['task_merge_config']['scaling_coeffs']
            )

            # Evaluate the merged model
            merged_model.eval()
            merged_model = merged_model.to(device)
            encodings = merged_model(inputs.to(device))
            normed_encodings = encodings / encodings.norm(dim=-1, keepdim=True)
            outputs = normed_encodings @ class_vectors.T
            pred = outputs.argmax(dim=1)
            remapped_labels = labels
            if config['dataset'][i]['bin_task']:
                remapped_labels = F.one_hot(remapped_labels, num_classes=2).float().squeeze()
            
            loss = loss_fn(outputs, remapped_labels.to(device))
            losses += [loss.item()]

            for gt, p in zip(labels.to(device), pred):
                idx = gt
                
                is_correct = (gt == p).item()
                correct += is_correct
                totals[idx] += 1
                corrects[idx] += is_correct

            total += encodings.shape[0]
        
        # Remove hooks
        for handle in hook_handles:
            handle.remove()            
        overall_loss = np.mean(losses)
        
        acc = correct / sum(totals)
        confusion_matrix = list(map(lambda a: a[0] / a[1], zip(corrects, totals)))
        print(f"{dataset_names[i]} accuracy is {np.round(acc * 100, 3)}")
        print(f"{dataset_names[i]} Normalized accuracy is {np.round((acc * 100)/ fine_tuned_acc[dataset_names[i]] *100, 3)}")
        print_confusion_matrix(confusion_matrix, dataset_names[i])
        print("="*50)
        all_results[dataset_names[i]] = acc * 100
        all_results[dataset_names[i]+'_norm_acc'] = (acc * 100) / fine_tuned_acc[dataset_names[i]] *100    
        avg_accuracy += acc * 100
        avg_norm_accuracy += (acc * 100)/ fine_tuned_acc[dataset_names[i]] *100        
    avg_accuracy /= len(dataloaders)
    avg_norm_accuracy /= len(dataloaders)

    print(f'Average Accuracy is {np.round(avg_accuracy, 3)}')
    print(f'Average Normalized Accuracy is {np.round(avg_norm_accuracy, 3)}')
    all_results['Average_acc'] = avg_accuracy
    all_results['Average_norm_acc'] = avg_norm_accuracy
    all_results.update(config['task_merge_config'])
    print('Finished!')
        
# ------------------------------------------------------------ #
# ------------------- Understanding the code ----------------- #
# ------------------------------------------------------------ #
# # Understanding the transform function
# # 1. Get the pretrained model parameters
# # These are all zeros since we are working with LoRA adapters, which are already task vectors
# ptm_reference_params = deepcopy(Merge.param_handler(Merge.pretrained_model).get_ft_parameters())
# # Check if all parameters are zeros
# assert all([torch.allclose(ptm_reference_params[key], torch.zeros_like(ptm_reference_params[key])) \
#     for key in ptm_reference_params.keys()]), "All parameters are not zeros"

# # 2. Get the fine-tuned model parameters
# # These are exactly the fine-tuned LoRA parameters
# # Note: The dictionary stores the layer names with .base_layer = BA
# ftms_relevant_params = [ftm.get_ft_parameters() for ftm in Merge.ftms_params]

# # 3. Get the task directions
# # \tau = \theta_{pt} - \theta_{ft}
# ftms_task_dirs = Merge.get_task_directions(ptm_reference_params, ftms_relevant_params)
# # Check if the task directions are same as the fine-tuned parameters
# assert all([torch.allclose(ftms_relevant_params[i][key], ftms_task_dirs[i][key]) \
#     for i in range(len(ftms_relevant_params)) \
#     for key in ftms_relevant_params[i].keys()]), "Task directions are not same as the fine-tuned parameters"

# # 4. Conver the task directions to matrices
# # Irrelevant for the weight parameters since they are already matrices
# ftms_task_mats = Merge.directions_to_matrices(ftms_task_dirs)
# ftms_others, ftms_mats = Merge.remove_others(ftms_task_mats)

# # Concatenating the matrices across the input/output dimension
# # Choice of output described in paper Appendix
# # Apply SVD to the concatenated matrices
# U, task_Ss, task_sVs, UsV_dict = Merge.apply_svd(
#     ftms_mats,
#     concat_across_output = True,
# )
# Merge.ingredients = {
#     'ftms_relevant_params': ftms_relevant_params,
#     'ftms_others': ftms_others,
#     'ptm_reference_params': ptm_reference_params,
#     'U': U,
#     'task_Ss': task_Ss,
#     'task_sVs': task_sVs,
#     'UsV_dict': UsV_dict,
# }

# # Merging the adapters
# representations = Merge.representation_helper.directions_to_reps(task_sVs)
# ftms_reps = representations
# ic([representations[i].shape for i in range(len(representations))])

# # Masking function depending on the merge method
# import masking_ops
# masking_fns = dict([(k.replace('_masking', ''), v) for (k, v) in getmembers(masking_ops, isfunction) \
#     if '_masking' in k])
# mask_fn = get_mask_fn(config['task_merge_config']['merge_method'])
# ic(mask_fn)
# masks = mask_fn(ftms_reps, **config['task_merge_config'])
# ftms_reps = torch.vstack(ftms_reps).clone()
# masked_sVs = ftms_reps * masks
# pre_merge_sVs_dict = Merge.representation_helper.rep_to_state_dict(masked_sVs, task_sVs[0])
# rescaled_Vs = Merge.apply_Ss_on_Vs(pre_merge_sVs_dict, task_Ss)

