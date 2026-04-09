# coding=utf-8
"""
LoRA divergence regularization.

Patches peft.tuners.lora.layer.Linear layers (via __class__ reassignment) to
compute cosine distance between base_layer(x_bar) and full_lora(x_bar) on a
fixed probe vector x_bar stored at dataset/x_bar.pt.

Reference: peft/tuners/lora/layer.py::Linear (only forward() is overridden).
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear


def get_or_create_x_bar(in_features: int, path: str) -> torch.Tensor:
    """Load x_bar from path if shape matches; otherwise create with seed=42 and save."""
    if os.path.exists(path):
        x = torch.load(path, map_location="cpu", weights_only=True)
        if x.shape == (1, 1, in_features):
            return x
    g = torch.Generator()
    g.manual_seed(42)  # fixed seed: identical vector on all distributed ranks
    x = torch.randn(1, 1, in_features, generator=g)
    x = x / x.norm()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(x, path)
    return x


class PatchedLoraLinear(LoraLinear):
    """
    LoraLinear with cosine-divergence regularization side-channel.

    Only _init_x_bar() and forward() are added/overridden.
    All LoRA weights, scaling, dropout are inherited unchanged.
    """

    def _init_x_bar(self, path: str) -> None:
        x_bar = get_or_create_x_bar(self.in_features, path)
        self.register_buffer("x_bar", x_bar, persistent=False)
        self.reg_loss = None

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        result = super().forward(x, *args, **kwargs)  # standard LoRA forward unchanged

        if self.training and not self.merged and hasattr(self, "x_bar"):
            probe = self.x_bar  # (1, 1, in_features); device fixed by register_buffer

            base_layer = self.get_base_layer()
            probe_dtype = next(base_layer.parameters()).dtype

            with torch.no_grad():
                if isinstance(base_layer, nn.MultiheadAttention):
                    # MHA fuses QKV into in_proj_weight; use F.linear to avoid Q/K/V call
                    p = probe.to(base_layer.in_proj_weight.device, probe_dtype)
                    y_base = F.linear(
                        p.view(-1, self.in_features),
                        base_layer.in_proj_weight,
                        base_layer.in_proj_bias,
                    ).view(1, 1, -1)
                else:
                    p = probe.to(base_layer.weight.device, probe_dtype)
                    y_base = base_layer(p)

            # y_lora = y_base + lora_delta (no dropout, WITH grad through lora weights)
            y_lora = y_base.detach().clone()
            for adapter in self.active_adapters:
                if adapter not in self.lora_A:
                    continue
                lora_A, lora_B = self.lora_A[adapter], self.lora_B[adapter]
                p_cast = self._cast_input_dtype(probe.to(lora_A.weight.device), lora_A.weight.dtype)
                y_lora = y_lora + lora_B(lora_A(p_cast)).to(y_lora.dtype) * self.scaling[adapter]

            self.reg_loss = (1.0 - F.cosine_similarity(
                y_base.view(1, -1), y_lora.view(1, -1), dim=1
            )).clamp(min=0.0).squeeze()  # clamp: float32 precision can yield tiny negatives
        else:
            self.reg_loss = None

        return result


def patch_lora_layers(model: nn.Module, x_bar_path: str) -> int:
    """Replace all LoraLinear modules with PatchedLoraLinear in-place. Returns count.

    Uses strict type(m) is LoraLinear check to avoid patching DoRA/ALoRA subclasses
    which have their own forward logic.
    """
    count = 0
    for m in model.modules():
        if type(m) is LoraLinear:
            m.__class__ = PatchedLoraLinear
            m._init_x_bar(x_bar_path)
            count += 1
    print(f"[lora_reg] Patched {count} LoRA linear layers.")
    return count


def get_lora_reg_loss(model: nn.Module) -> torch.Tensor | None:
    """Average reg_loss over all PatchedLoraLinear layers. Returns None during eval."""
    losses = [
        m.reg_loss for m in model.modules()
        if isinstance(m, PatchedLoraLinear) and m.reg_loss is not None
    ]
    return torch.stack(losses).mean() if losses else None
