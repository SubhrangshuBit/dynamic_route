import os
import torch
import torch.nn as nn
import timm.models.vision_transformer as tvis

from utils.tools import greedy_break
from clip.custom_clip import get_clip
from .base import BaseTTAModule, confidence_filter
from loralib.lora_moe import MultiLoRALayer, Router
from loralib.utils import INDEX_POSITIONS_TEXT, INDEX_POSITIONS_VISION
from loralib.layers import LoRALayer, PlainMultiheadAttentionLoRA, TiMMViTAttentionLoRA

class Adapt(BaseTTAModule):
    
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Adapt"
        self.total_iters = kwargs.get("n_iters")
        self.routing_map = {}
        self.pc_sim_reg_loss = {}
        self.set_hyperparams(**kwargs)
        self.prepare_model(*args, **kwargs)
        self.apply_lora()
        self.load_lora(**kwargs)
        if not kwargs.get("eval"):
            self.prepare_optimizer(**kwargs)
            self._mark_only_lora_as_trainable()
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
                freeze_text=False if kwargs.get("encoder") in ["text", "both"] else True,
                freeze_vision=False if kwargs.get("encoder") in ["vision", "both"] else True,
                maple_weights=kwargs.get("maple_weights"),
                maple_seed=kwargs.get("seed", 0)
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
                    lora_mod = TiMMViTAttentionLoRA(submodule,
                                                    enable_lora=self.params,
                                                    r=self.rank,
                                                    lora_alpha=self.alpha,
                                                    dropout_rate=self.dropout
                                                )
                elif isinstance(submodule, nn.MultiheadAttention):
                    lora_mod = PlainMultiheadAttentionLoRA(submodule,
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
                    lora_mod = TiMMViTAttentionLoRA(submodule,
                                                    enable_lora=self.params,
                                                    r=self.rank,
                                                    lora_alpha=self.alpha,
                                                    dropout_rate=self.dropout
                                                )
                elif isinstance(submodule, nn.MultiheadAttention):
                    lora_mod = PlainMultiheadAttentionLoRA(submodule,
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
                        lora_mod = TiMMViTAttentionLoRA(submodule,
                                                        enable_lora=self.params,
                                                        r=self.rank,
                                                        lora_alpha=self.alpha,
                                                        dropout_rate=self.dropout
                                                    )
                        hidden_size = submodule.qkv.in_features
                    elif isinstance(submodule, nn.MultiheadAttention):                    
                        lora_mod = PlainMultiheadAttentionLoRA(submodule,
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
        self.optimizer = torch.optim.AdamW(  # type: ignore
            self.get_lora_parameters(bias="lora_only"),
            weight_decay=1e-1,
            betas=(0.9, 0.999), 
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
    
    @torch.no_grad()
    def zero(self, views):
        # here, we assume that the 'inputs' are a batch of augmented images,
        # where the first image is the original image and the rest are augmented\

        # compute text features (only once)
        if hasattr(self, "z_txt"):
            z_txt = self.z_txt
        else:
            z_txt = self.model.get_text_features()
            self.z_txt = z_txt
        
        # forward views online
        z_img = self.model.get_image_features(views)

        # compute probabilities and confidence filter 
        l = z_img @ z_txt.t() # unscaled logits
        p = (l / self.model.temp).softmax(1) # probabilities
        l_filt, _, sorted_idx = confidence_filter(l, p, top=self.gamma, return_idx=True) # retain most confident views
        
        # zero-out the temperature, marginalize and predict
        zero_temp = torch.finfo(l_filt.dtype).eps
        p_bar = (l_filt / zero_temp).softmax(1).sum(0) # marginalize
        
        # check if we have to break ties in some way
        max_counts, scalar_pred = torch.max(p_bar, dim=-1)
        ties = [scalar_pred]
        for i in range(len(p_bar)):
            if i == scalar_pred: continue
            if p_bar[i] == max_counts: ties.append(i)

        # if so, break ties greedily
        if len(ties) > 1:
            k = int(views.size(0) * self.gamma)
            sorted_l = l[sorted_idx]
            scalar_pred = greedy_break(ties, sorted_l[k:], device=l.device)
            p_bar[scalar_pred]+=1
        
        # need to unsqueeze for compatibility with the 'accuracy' function
        return p_bar.unsqueeze(0)
    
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