import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

import vfm  # noqa: F401  (registers the neurovfm package)
from neurovfm.pipelines.encoder import load_encoder


def load_backbone(weights_dir):
    logging.disable(logging.INFO)
    enc, _ = load_encoder(weights_dir, device="cpu")
    return enc.model.float(), enc.norm_module


class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


class Head(nn.Module):
    """Gated attention-MIL pooling (one attention map per variable) + one linear classifier per variable."""

    def __init__(self, n_classes, dim=768, hidden=384, drop=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.v, self.u = nn.Linear(dim, hidden), nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, len(n_classes))
        self.drop = nn.Dropout(drop)
        self.fc = nn.ModuleList(nn.Linear(dim, c) for c in n_classes)

    def forward(self, x, study_cu):
        h = self.drop(self.norm(x.float()))
        a = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h)))
        z = torch.stack([a[s:e].softmax(0).T @ h[s:e] for s, e in zip(study_cu[:-1], study_cu[1:])])
        return [fc(z[:, i]) for i, fc in enumerate(self.fc)]


class Model(nn.Module):
    def __init__(self, cfg, n_classes):
        super().__init__()
        self.vit, self.norm = load_backbone(cfg["weights_dir"])
        self.head = Head(n_classes)
        self.mode = cfg["ft_mode"]
        if self.mode == "lora":
            for name, m in list(self.vit.named_modules()):
                if any(name.endswith(t) for t in cfg["lora_targets"]):
                    parent, child = name.rsplit(".", 1)
                    setattr(self.vit.get_submodule(parent), child, LoRA(m, cfg["lora_r"], cfg["lora_alpha"]))
        for n, p in self.vit.named_parameters():
            p.requires_grad = {"head": False, "full": True, "talos": True,
                               "attn": ".mixer." in n, "lora": n.endswith((".A", ".B"))}[self.mode]
        self.theta0 = {k: v.clone().cpu() for k, v in self.backbone_state().items()}

    def forward(self, batch):
        dev = self.head.fc[0].weight.device
        cu = batch["series_cu"].to(dev)
        x = self.norm.normalize(batch["img"].to(dev), ["mri"] * (len(cu) - 1), [""] * (len(cu) - 1), cu)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.set_grad_enabled(self.mode != "head" and torch.is_grad_enabled()):
                emb = self.vit(x, batch["coords"].to(dev), cu_seqlens=cu, max_seqlen=batch["series_max"])
            return self.head(emb, batch["study_cu"].tolist())

    def backbone_state(self):
        """ViT weights with LoRA folded in, keyed like the original checkpoint."""
        sd = {}
        for n, p in self.vit.state_dict().items():
            if n.endswith((".A", ".B")):
                continue
            sd[n.replace(".base.", ".")] = p.detach().float() if p.is_floating_point() else p
        for n, m in self.vit.named_modules():
            if isinstance(m, LoRA):
                sd[n + ".weight"] = sd[n + ".weight"] + m.scale * (m.B @ m.A).detach().float()
        return sd

    def task_vector(self):
        sd = {k: v.cpu() for k, v in self.backbone_state().items()}
        return {k: v - self.theta0[k] for k, v in sd.items() if not torch.equal(v, self.theta0[k])}

    def load_task_vector(self, tv):
        self.vit.load_state_dict({k: v + tv[k] if k in tv else v for k, v in self.theta0.items()})
