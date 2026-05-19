# coding=utf-8
"""
Register backward hooks to soft-mask gradients at frozen positions during training.

Implements the original TaLoS gradient-masking convention (vision/pruners.py
_global_copy): frozen elements (mask=False / high sensitivity) receive 0.1× their
gradient rather than a hard zero.  This matches the 0.1 mask value written to the
weight_mask buffers in the original custom layer implementation and prevents full
gradient starvation at frozen positions.

Call apply_gradient_masks() after the model is loaded and BEFORE trainer.train().
Keep the returned handle list in scope for the full training duration — Python's
garbage collector removes hooks when their handles are collected.
"""

import torch


def apply_gradient_masks(model, masks: dict[str, torch.Tensor]) -> list:
    """
    Attach gradient hooks implementing TaLoS element-level soft sparsity.

    For each named parameter matching a key in masks, registers a backward
    hook that scales the gradient:
        mask=True  (low sensitivity, updatable) → gradient × 1.0
        mask=False (high sensitivity, frozen)   → gradient × 0.1

    The 0.1 soft-mask matches the original TaLoS _global_copy convention
    (torch.where(score > t, 0.1, 1.0)) and avoids complete gradient
    starvation at frozen positions.

    Name matching handles common framework prefixes (DDP 'module.',
    DeepSpeed, Accelerate) by trying exact name, 'module.' prefix, and
    suffix matching in that order.

    Args:
        model:  Model being trained (full fine-tuning, use_lora=False).
        masks:  {param_name: bool Tensor} from compute_weight_masks().
                True  = updatable (low sensitivity).
                False = soft-frozen (high sensitivity, gradient × 0.1).

    Returns:
        List of RemovableHandle objects. Caller must keep this list alive
        for the entire training run to keep hooks active.
    """
    handles = []
    param_dict = dict(model.named_parameters())

    for mask_name, mask in masks.items():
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
            print(f"[masked_trainer] WARNING: '{mask_name}' not found in model — mask skipped.")
            continue

        # Precompute float scale: 1.0 for updatable, 0.1 for frozen (soft mask).
        scale = mask.bool().to(dtype=torch.float32).cpu()
        scale[~mask.bool()] = 0.1  # frozen positions → 0.1 (matches original TaLoS)

        def _hook(grad, s=scale):
            if grad is None:
                return None
            return grad * s.to(dtype=grad.dtype, device=grad.device)

        handles.append(param.register_hook(_hook))

    n_frozen = sum((~m).sum().item() for m in masks.values())
    n_total = sum(m.numel() for m in masks.values())
    print(
        f"[masked_trainer] Hooks registered on {len(handles)}/{len(masks)} parameters. "
        f"Soft-frozen elements (×0.1 grad): {n_frozen:,} / {n_total:,} "
        f"({100.0 * n_frozen / max(n_total, 1):.1f}%)"
    )
    return handles
