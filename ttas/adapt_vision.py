import os
import torch
import torch.nn as nn
import timm.models.vision_transformer as tvis

from utils.tools import greedy_break
from clip.ctxv_clip import get_clip
from .base import BaseTTAModule, confidence_filter
from loralib.lora_moe import MultiLoRALayer, Router
from loralib.utils import INDEX_POSITIONS_TEXT, INDEX_POSITIONS_VISION
from loralib.layers import LoRALayer, PlainMultiheadAttentionLoRA, TiMMViTAttentionLoRA

class VisionAdapt(BaseTTAModule):
    
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = "VisionAdapt"
        self.routing_map = {}
        self.set_hyperparams(**kwargs)
        self.prepare_model(*args, **kwargs)
        self.apply_lora()
        self.load_lora(**kwargs)
        if not kwargs.get("eval"):
            self.prepare_optimizer(**kwargs)
            self._mark_only_prompt_as_trainable()
            self.print_trainable_parameters()
        print("=> Hyperparameters: {}".format(self.get_hyperparams()))


    def set_hyperparams(self, **kwargs):
        # data
        self.num_views: int=kwargs.get("num_views", 64)
        self.gamma: float=0.3        
        # LoRA
        self.position: str = kwargs.get("position", "")
        self.params: list[str] = kwargs.get("params", [])
        self.rank: int = kwargs.get("r", 0)
        self.alpha: int = kwargs.get("alpha", 0)
        self.dropout: float = kwargs.get("dropout_rate", 0.0)
        self.strategy: str = kwargs.get("routing_strategy", "")


    def get_hyperparams(self):
        return {
            "num_views": self.num_views,
            "gamma": self.gamma,            
            "lora-position": self.position,
            "lora-params": self.params,
            "lora-rank": self.rank,
            "lora-alpha": self.alpha,
            "lora-dropout": self.dropout,
            "routing-strategy": self.strategy
        }
    

    def prepare_model(self, *args, **kwargs):
        if kwargs.get("model") == "clip":
            self.model = get_clip(
                kwargs.get("arch"),
                kwargs.get("pretrained"),
                kwargs.get("gpu"),
                kwargs.get("ctx_init"),
                cache_text_features=True,
                use_text_templates=bool(kwargs.get("use_templates")),
                freeze_text=True,
                freeze_vision=False,
                maple_weights=kwargs.get("maple_weights"),
                maple_seed=kwargs.get("seed", 0)
            )
            #FIXME: encoder issue also in save_lora
            self.encoder = kwargs.get("encoder")
        else:
            raise NotImplementedError(f"{kwargs.get('model')} not implemented.")
        print("=> Model created: visual backbone {}".format(self.model.arch))


    def _mark_only_prompt_as_trainable(self) -> None:
        for name, param in self.model.named_parameters():
            if 'prompt_learner' not in name:
                param.requires_grad = False
            else:
                if "vision" not in name:
                    param.requires_grad(False)
        # Double check
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
                
        print(f"Parameters to be updated: {enabled}")

    def get_ctx_vision_parameters(self):
        params = []
        for name, param in self.model.named_parameters():
            if 'vision' in name:
                params.append(param)
        return params
    

    def apply_lora(self):
        self.list_lora_layers = []
        self.multi_lora_layer_map = {}
        if self.encoder in ["text", "both"]:
            indices = INDEX_POSITIONS_TEXT[self.position]
            if not self.model.text_encoder.openclip:
                text_encoder = self.model.text_encoder.transformer
                for i, block in enumerate(text_encoder.resblocks):
                    if i in indices:
                        for name, submodule in block.named_children():
                            if isinstance(submodule, nn.MultiheadAttention):
                                self.list_lora_layers.append((block, name, submodule, None))
            else:
                print("Yet to implement")

        if self.encoder in ["vision", "both"]:
            indices = INDEX_POSITIONS_VISION[self.model.arch][self.position]
            if not self.model.text_encoder.openclip:
                vision_encoder = self.model.image_encoder.transformer
                for i, block in enumerate(vision_encoder.resblocks):  # type: ignore
                    if i in indices:
                        for name, submodule in block.named_children():
                            if isinstance(submodule, nn.MultiheadAttention):
                                self.list_lora_layers.append((block, name, submodule, None))
            else:
                vision_encoder = self.model.image_encoder.trunk
                for i, block in enumerate(vision_encoder.blocks):
                    for name, submodule in block.named_children():
                        if isinstance(submodule, tvis.Attention):
                            self.list_lora_layers.append((block, name, submodule, None))
        return self.list_lora_layers
    
    def load_lora(self, **kwargs):
        load_paths = kwargs.get("lora_weights")
        if not load_paths:  # None or empty: train from scratch
            self.use_multi_lora = False
            for i, (block, name, submodule, _) in enumerate(self.list_lora_layers):
                if isinstance(submodule, tvis.Attention):
                    lora_mod = TiMMViTAttentionLoRA(
                        submodule,
                        enable_lora=self.params,
                        r=self.rank,
                        lora_alpha=self.alpha,
                        dropout_rate=self.dropout
                    )
                elif isinstance(submodule, nn.MultiheadAttention):
                    lora_mod = PlainMultiheadAttentionLoRA(
                        submodule,
                        enable_lora=self.params,
                        r=self.rank,
                        lora_alpha=self.alpha,
                        dropout_rate=self.dropout
                    )
                setattr(block, name, lora_mod)
                self.list_lora_layers[i] = (block, name, submodule, lora_mod)
            print("Initialized single LoRA expert per attention layer (training from scratch).")
            return
        assert load_paths is not None and len(load_paths) > 0, "No LoRA weight files provided."
        self.lora_modules = [] # store the different lora modules (per expert)
        for load_path in load_paths:
            if not os.path.exists(load_path):
                print(f'File {load_path} does not exist.')
                continue
            loaded_data = torch.load(load_path, map_location=torch.device(kwargs.get("gpu") or "cpu"))
            metadata = loaded_data['metadata']
            if metadata['r'] != self.rank:
                raise ValueError(f"r mismatch: expected {self.rank}, found {metadata['r']}")
            if metadata['alpha'] != self.alpha:
                raise ValueError(f"alpha mismatch: expected {self.alpha}, found {metadata['alpha']}")
            if metadata['encoder'] != self.encoder:
                raise ValueError(f"Encoder mismatch: expected {self.encoder}, found {metadata['encoder']}")
            if metadata['params'] != self.params:
                raise ValueError(f"Params mismatch: expected {self.params}, found {metadata['params']}")
            if metadata['position'] != self.position:
                raise ValueError(f"Position mismatch: expected {self.position}, found {metadata['position']}")            
            weights = loaded_data['weights']
            self.lora_modules.append(weights)
            print(f'Loaded LoRA weights from {load_path}')
        if not os.path.exists(load_paths[0]):
            raise FileNotFoundError(f'File {load_paths[0]} does not exist.')

        # Determine if we are in single-LoRA or multi-LoRA mode
        self.use_multi_lora = len(self.lora_modules) > 1

        if not self.use_multi_lora:
            # Single-LoRA: use PlainMultiheadAttentionLoRA as before
            for i, (block, name, submodule, _) in enumerate(self.list_lora_layers):
                if isinstance(submodule, tvis.Attention):
                    lora_mod = TiMMViTAttentionLoRA(
                        submodule,
                        enable_lora=self.params,
                        r=self.rank,
                        lora_alpha=self.alpha,
                        dropout_rate=self.dropout
                    )
                elif isinstance(submodule, nn.MultiheadAttention):
                    lora_mod = PlainMultiheadAttentionLoRA(
                        submodule,
                        enable_lora=self.params,
                        r=self.rank,
                        lora_alpha=self.alpha,
                        dropout_rate=self.dropout
                    )
                else:
                    raise ValueError("Not implemented.")
                # Load weights for this layer
                for param_name in ['q_proj', 'k_proj', 'v_proj', 'proj']:
                    if param_name in self.lora_modules[0].get(f'layer_{i}', {}):
                        for wname in ['w_lora_A', 'w_lora_B']:
                            w = self.lora_modules[0][f'layer_{i}'][param_name][wname]
                            getattr(getattr(lora_mod, param_name), wname).data.copy_(w)
                setattr(block, name, lora_mod)
                self.list_lora_layers[i] = (block, name, submodule, lora_mod)
            print("Loaded single LoRA expert per attention layer (single-LoRA mode).")
        else:
            # Multi-LoRA: use MultiLoRALayer with Router
            for i, (block, name, submodule, _) in enumerate(self.list_lora_layers):
                lora_experts = []
                for expert_idx, expert_weights in enumerate(self.lora_modules):
                    if isinstance(submodule, tvis.Attention):
                        lora_mod = TiMMViTAttentionLoRA(
                            submodule,
                            enable_lora=self.params,
                            r=self.rank,
                            lora_alpha=self.alpha,
                            dropout_rate=self.dropout
                        )
                        hidden_size = submodule.qkv.in_features
                    elif isinstance(submodule, nn.MultiheadAttention):                    
                        lora_mod = PlainMultiheadAttentionLoRA(
                            submodule,
                            enable_lora=self.params,
                            r=self.rank,
                            lora_alpha=self.alpha,
                            dropout_rate=self.dropout
                        )
                        hidden_size = submodule.embed_dim
                    else:
                        raise ValueError("Not implemented")
                    for param_name in ['q_proj', 'k_proj', 'v_proj', 'proj']:
                        if param_name in expert_weights.get(f'layer_{i}', {}):
                            for wname in ['w_lora_A', 'w_lora_B']:
                                w = expert_weights[f'layer_{i}'][param_name][wname]
                                getattr(getattr(lora_mod, param_name), wname).data.copy_(w)
                    lora_experts.append(lora_mod)
                router = Router(num_experts=len(lora_experts), strategy=self.strategy, k=10, hidden_size=hidden_size)
                self.routing_map[f"block_{i}"] = router.routing_map
                multi_lora_layer = MultiLoRALayer(submodule, lora_experts, router, **kwargs)
                setattr(block, name, multi_lora_layer)
                self.list_lora_layers[i] = (block, name, submodule, multi_lora_layer)
                self.multi_lora_layer_map[(block, name)] = multi_lora_layer
            print("Loaded and routed multiple LoRA experts per attention layer (multi-LoRA Arrow mode).")

    def prepare_optimizer(self, **kwargs):
        # optimizer
        self.optimizer = torch.optim.sgd(  # type: ignore
            self.get_ctx_vision_parameters(),
            lr=kwargs.get("lr", 1e-4)
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, self.total_iters or 100, eta_min=0)

    def forward(self, *args, **kwargs):
        return self.inference(*args, **kwargs)
    
    def print_trainable_parameters(self):
        total = 0
        trainable = 0
        for name, param in self.named_parameters():
            num = param.numel()
            total += num
            if param.requires_grad:
                trainable += num
        percent = 100 * trainable / total if total > 0 else 0
        print(f"Trainable parameters: {trainable:,} / {total:,} ({percent:.2f}%)")
    
    def step(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def inference(self, inputs):
        if self.num_views <= 1:
            if inputs.ndim == 3:
                inputs = inputs.unsqueeze(0)
            return self.model(inputs)
        else:
            return self.zero(inputs)