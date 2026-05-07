# coding=utf-8
"""
Register backward hooks to zero gradients at masked positions during training.

Call apply_gradient_masks() after the model is loaded and BEFORE trainer.train().
Keep the returned handle list in scope for the full training duration — Python's
garbage collector removes hooks when their handles are collected.
"""

import torch


def apply_gradient_masks(model, masks: dict[str, torch.Tensor]) -> list:
    """
    Attach gradient hooks implementing TALOS element-level sparsity.

    For each named parameter matching a key in masks, registers a backward
    hook that multiplies the incoming gradient tensor by the binary mask.
    Elements where mask=False receive zero gradient and never update.

    Name matching handles common framework prefixes (DDP 'module.',
    DeepSpeed, Accelerate) by trying exact name, 'module.' prefix, and
    suffix matching in that order.

    Args:
        model:  Model being trained (full fine-tuning, use_lora=False).
        masks:  {param_name: bool Tensor} from compute_weight_masks().
                True  = allow gradient (low sensitivity).
                False = zero gradient  (high sensitivity, frozen).

    Returns:
        List of RemovableHandle objects. Caller must keep this list alive
        for the entire training run to keep hooks active.
    """
    handles = []
    param_dict = dict(model.named_parameters())

    for mask_name, mask in masks.items():
        # Add .weight/.bias to the mask
        if "weight" not in mask_name:
            mask_name = mask_name + ".weight"
        # Try name as-is, then with 'module.' prefix, then by suffix.
        param = param_dict.get(mask_name)
        if param is None:
            param = param_dict.get("module." + mask_name)
        if param is None:
            for pname, p in param_dict.items():
                if pname == mask_name or pname.endswith("." + mask_name):
                    param = p
                    break
        if param is None:
            print(f"[masked_trainer] WARNING: '{mask_name}' not found in model " f"— mask skipped.")
            continue

        mask_bool = mask.bool().cpu()

        def _hook(grad, m=mask_bool):
            if grad is None:
                return None
            return grad * m.to(dtype=grad.dtype, device=grad.device)

        handles.append(param.register_hook(_hook))

    n_frozen = sum((~m).sum().item() for m in masks.values())
    n_total = sum(m.numel() for m in masks.values())
    print(
        f"[masked_trainer] Hooks registered on {len(handles)}/{len(masks)} parameters. "
        f"Frozen elements: {n_frozen:,} / {n_total:,} "
        f"({100.0 * n_frozen / max(n_total, 1):.1f}%)"
    )
    return handles
