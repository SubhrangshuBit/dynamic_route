import os
import torch
import torch.nn as nn
import timm.models.vision_transformer as tvis

from .base import BaseTTAModule
from clip.custom_clip import get_clip
from loralib.utils import INDEX_POSITIONS_TEXT, INDEX_POSITIONS_VISION
from loralib.lora_moe import Router, MultiLoRALayer
from loralib.layers import LoRALayer, PlainMultiheadAttentionLoRA, TiMMViTAttentionLoRA

class Adapt(BaseTTAModule):
    
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Adapt"
        self.total_iters = kwargs.get("n_iters")
        self.set_hyperparams(**kwargs)
        self.prepare_model(*args, **kwargs)
        self.apply_lora()
        if not kwargs.get("eval"):
            self.prepare_optimizer(**kwargs)
            self._mark_only_lora_as_trainable()
            self.print_trainable_parameters()
        else:
            self.load_lora(**kwargs)
        print("=> Hyperparameters: {}".format(self.get_hyperparams()))


    def set_hyperparams(self, **kwargs):
        # data
        self.num_views=64
        self.gamma=0.3
        # LoRA
        self.position = kwargs.get("position")
        self.params = kwargs.get("params")
        self.rank = kwargs.get("r")
        self.alpha = kwargs.get("alpha")
        self.dropout = kwargs.get("dropout_rate")
        self.strategy = kwargs.get("routing_strategy")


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
                freeze_text=False if kwargs.get("encoder") in ["text", "both"] else True,
                freeze_vision=False if kwargs.get("encoder") in ["vision", "both"] else True,
                maple_weights=kwargs.get("maple_weights"),
                maple_seed=kwargs.get("seed")
            )
            #FIXME: encoder issue also in save_lora
            self.encoder = kwargs.get("encoder")
        else:
            raise NotImplementedError(f"{kwargs.get('model')} not implemented.")
        print("=> Model created: visual backbone {}".format(self.model.arch))


    def _mark_only_lora_as_trainable(self, bias: str = 'lora_only') -> None:
        for n, p in self.model.named_parameters():
            if 'lora_' not in n:
                p.requires_grad = False
        if bias == 'none':
            return
        elif bias == 'all':
            for n, p in self.model.named_parameters():
                if 'bias' in n:
                    p.requires_grad = True
        elif bias == 'lora_only':
            for m in self.model.modules():
                if isinstance(m, LoRALayer) and \
                        hasattr(m, 'bias') and \
                        m.bias is not None:
                    m.bias.requires_grad = True
        else:
            raise NotImplementedError
    

    def get_lora_parameters(self, bias='none'):
        params = []
        for name, param in self.model.named_parameters():
            if bias == 'none':
                if 'lora_' in name:
                    params.append(param)
            elif bias == 'all':
                if 'lora_' in name or 'bias' in name:
                    params.append(param)
            elif bias == 'lora_only':
                if 'lora_' in name:
                    params.append(param)
                    bias_name = name.split('lora_')[0] + 'bias'
                    if bias_name in self.model.state_dict():
                        bias_param = dict(self.model.named_parameters())[bias_name]
                        params.append(bias_param)
            else:
                raise NotImplementedError
        return params
    

    def apply_lora(self):
        self.list_lora_layers = []
        if self.encoder in ["text", "both"]:
            indices = INDEX_POSITIONS_TEXT[self.position]
            if not self.model.text_encoder.openclip:
                text_encoder = self.model.text_encoder.transformer
                for i, block in enumerate(text_encoder.resblocks):
                    if i in indices:
                        for name, submodule in block.named_children():
                            if isinstance(submodule, nn.MultiheadAttention):
                                new_multi_head_lora = PlainMultiheadAttentionLoRA(submodule, 
                                                                                  enable_lora=self.params, 
                                                                                  r=self.rank, 
                                                                                  lora_alpha=self.alpha, 
                                                                                  dropout_rate=self.dropout)
                                setattr(block, name, new_multi_head_lora)
                                self.list_lora_layers.append((block, name, submodule, new_multi_head_lora))
            else:
                print("Yet to implement")

        if self.encoder in ["vision", "both"]:
            indices = INDEX_POSITIONS_VISION[self.model.arch][self.position]
            if not self.model.text_encoder.openclip:
                vision_encoder = self.model.image_encoder.transformer
                for i, block in enumerate(vision_encoder.resblocks):
                    if i in indices:
                        for name, submodule in block.named_children():
                            if isinstance(submodule, nn.MultiheadAttention):
                                new_multi_head_lora = PlainMultiheadAttentionLoRA(submodule, 
                                                                                  enable_lora=self.params, 
                                                                                  r=self.rank, 
                                                                                  lora_alpha=self.alpha, 
                                                                                  dropout_rate=self.dropout
                                                                                  )
                                setattr(block, name, new_multi_head_lora)
                                self.list_lora_layers.append((block, name, submodule, new_multi_head_lora))
            else:
                vision_encoder = self.model.image_encoder.trunk
                for i, block in enumerate(vision_encoder.blocks):
                    for name, submodule in block.named_children():
                        if isinstance(submodule, tvis.Attention):
                            new_attention_lora = TiMMViTAttentionLoRA(submodule, 
                                                                      enable_lora=self.params, 
                                                                      r=self.rank, 
                                                                      lora_alpha=self.alpha,
                                                                      dropout_rate=self.dropout)
                            setattr(block, name, new_attention_lora)
                            self.list_lora_layers.append((block, name, submodule, new_multi_head_lora))
                            
        return self.list_lora_layers
    
    def load_lora(self, **kwargs):
        load_paths = kwargs.get("lora_weights")
        assert load_paths is not None and len(load_paths) > 0, "No LoRA weight files provided."
        
        self.lora_modules = [] # store the different lora modules
        for load_path in load_paths:
            if not os.path.exists(load_path):
                print(f'File {load_path} does not exist.')
                continue
            loaded_data = torch.load(load_path, 
                                     map_location=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
                                     )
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
            # Store the weights for each LoRA module
            self.lora_modules.append(weights)
            print(f'Loaded LoRA weights from {load_path}')
        if not os.path.exists(load_path):
            raise FileNotFoundError(f'File {load_path} does not exist.')

        if len(self.lora_modules) == 1:
            self._set_lora_weights(self.lora_modules[0])
            print("Loaded weights into single-LoRA layers.")
        else:
            #FIXME Set lora_score algorithms
            self._set_combined_lora_weights(k=3)
        
    def _set_lora_weights(self, weights):
        for i, (block, name, submodule, layer) in enumerate(self.list_lora_layers):
            for param_name in ['q_proj', 'k_proj', 'v_proj', 'proj']:
                if param_name in weights.get(f'layer_{i}', {}):
                    for wname in ['w_lora_A', 'w_lora_B']:
                        w = weights[f'layer_{i}'][param_name][wname]
                        getattr(getattr(layer, param_name), wname).data.copy_(w)
            
    def _set_combined_lora_weights(self, k=15):
        """
        Combine the top-k LoRA modules (by score) and set the combined weights.
        lora_scores: list of floats, same length as lora_modules
        """
        num_experts = len(self.lora_modules)
        
        # MoE: replace with MultiLoRALayer
        self.moe_layers = []
        router = Router(num_experts=num_experts, strategy=self.strategy, k=k, hidden_size=768)  # adjust hidden_size as needed
        for idx, (block, name, submodule, layer) in enumerate(self.list_lora_layers):
            lora_experts = []
            for expert_idx in range(num_experts):
                expert = PlainMultiheadAttentionLoRA(submodule, enable_lora=self.params, r=self.rank, lora_alpha=self.alpha, dropout_rate=self.dropout)
                weights = self.lora_modules[expert_idx]
                if f'layer_{idx}' in weights:
                    for param_name in ['q_proj', 'k_proj', 'v_proj', 'proj']:
                        if param_name in weights[f'layer_{idx}']:
                            for wname in ['w_lora_A', 'w_lora_B']:
                                w = weights[f'layer_{idx}'][param_name][wname]
                                getattr(getattr(expert, param_name), wname).data.copy_(w)
                lora_experts.append(expert)
            moe_layer = MultiLoRALayer(submodule, lora_experts, router)
            setattr(block, name, moe_layer)
            self.moe_layers.append(moe_layer)
        print(f"Replaced {len(self.moe_layers)} attention blocks with MultiLoRALayer (MoE) using {num_experts} experts.")

    def prepare_optimizer(self, **kwargs):
        # optimizer
        self.optimizer = torch.optim.AdamW(
            self.get_lora_parameters(bias="lora_only"),
            weight_decay=1e-1,
            betas=(0.9, 0.999), 
            lr=kwargs.get("lr")
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, self.total_iters, eta_min=1e-6)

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
        if inputs.ndim == 3:
            inputs = inputs.unsqueeze(0)
        return self.model(inputs)