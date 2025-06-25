import os
import torch
import torch.nn as nn

from .base import BaseTTAModule
from clip.custom_clip import get_clip
from loralib.utils import INDEX_POSITIONS_TEXT, INDEX_POSITIONS_VISION
from loralib.layers import LoRALayer, PlainMultiheadAttentionLoRA

class Adapt(BaseTTAModule):
    
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Adapt"
        # n_iters dependent on few-shot
        if kwargs.get("k_shot") is None:
            self.total_iters = kwargs.get("n_iters")
        else:
            self.total_iters = kwargs.get("n_iters") * kwargs.get("k_shot")
        self.set_hyperparams(**kwargs)
        self.prepare_model(*args, **kwargs)
        self.list_of_lora_layers = self.apply_lora()
        if not kwargs.get("eval"):
            self.prepare_optimizer(**kwargs)
            self._mark_only_lora_as_trainable()
        else:
            self.load_lora()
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


    def get_hyperparams(self):
        return {
            "num_views": self.num_views,
            "gamma": self.gamma,
            "lora-position": self.position,
            "lora-params": self.params,
            "lora-rank": self.rank,
            "lora-alpha": self.alpha,
            "lora-dropout": self.dropout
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
                maple_seed=kwargs.get("seed")
            )
        else:
            raise NotImplementedError(f"{kwargs.get('model')} not implemented.")
        print("=> Model created: visual backbone {}".format(self.model.arch))


    def _mark_only_lora_as_trainable(self, bias: str = 'none') -> None:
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
        list_lora_layers = []
        if not self.model.freeze_text:
            self.encoder = "text"
            indices = INDEX_POSITIONS_TEXT[self.position]
            if not self.model.text_encoder.openclip:
                text_encoder = self.model.text_encoder.transformer
            else:
                print("Yet to implement")
            for i, block in enumerate(text_encoder.resblocks):
                if i in indices:
                    for name, submodule in block.named_children():
                        if isinstance(submodule, nn.MultiheadAttention):
                            new_multi_head_lora = PlainMultiheadAttentionLoRA(
                                submodule, enable_lora=self.params, r=self.rank, lora_alpha=self.alpha, dropout_rate=self.dropout)
                            setattr(block, name, new_multi_head_lora)
                            list_lora_layers.append(new_multi_head_lora)
                print(f"Residual Attention Block {i}: {block}")

        if not self.model.freeze_vision:
            self.encoder = "vision"
            indices = INDEX_POSITIONS_VISION[self.model.arch][self.position]
            if not self.model.text_encoder.openclip:
                vision_encoder = self.model.image_encoder.transformer
            else:
                print("Yet to implement")
            for i, block in enumerate(vision_encoder.resblocks):
                if i in indices:
                    for name, submodule in block.named_children():
                        if isinstance(submodule, nn.MultiheadAttention):
                            new_multi_head_lora = PlainMultiheadAttentionLoRA(
                                submodule, enable_lora=self.params, r=self.rank, lora_alpha=self.alpha, dropout_rate=self.dropout)
                            setattr(block, name, new_multi_head_lora)
                            list_lora_layers.append(new_multi_head_lora)
                print(f"Residual Attention Block {i}: {block}")
        return list_lora_layers
    
    def save_lora(self, **kwargs):
        weights = {}
        for i, layer in enumerate(self.list_lora_layers):
            layer_weights = {}
            if 'q' in self.params:
                layer_weights['q_proj'] = {
                    'w_lora_A': layer.q_proj.w_lora_A.data,
                    'w_lora_B': layer.q_proj.w_lora_B.data
                }
            if 'k' in self.params:
                layer_weights['k_proj'] = {
                    'w_lora_A': layer.k_proj.w_lora_A.data,
                    'w_lora_B': layer.k_proj.w_lora_B.data
                }
            if 'v' in self.params:
                layer_weights['v_proj'] = {
                    'w_lora_A': layer.v_proj.w_lora_A.data,
                    'w_lora_B': layer.v_proj.w_lora_B.data
                }
            if 'o' in self.params:
                layer_weights['proj'] = {
                    'w_lora_A': layer.proj.w_lora_A.data,
                    'w_lora_B': layer.proj.w_lora_B.data
                }

            weights[f'layer_{i}'] = layer_weights

        metadata = {
            'r': self.r,
            'alpha': self.alpha,
            'encoder': self.encoder,
            'params': self.params,
            'position': self.position
        }

        save_data = {
            'weights': weights,
            'metadata': metadata
        }

        # to manage names like ViT-B/16
        backbone = self.model.arch.replace('/', '').replace('-', '').lower()
        save_dir = f'{kwargs.get("results_dir")}/{backbone}/{kwargs.get("set_id")}/{kwargs.get("k_shot")}-shots/seed{kwargs.get("seed")}'
        os.makedirs(save_dir, exist_ok=True)

        save_path = f'{save_dir}/{backbone}_LoRA.pt'
        torch.save(save_data, save_path)
        print(f'LoRA weights saved to {save_path}')

    def load_lora(self, **kwargs):
        #TODO: Based on dataset and model fetch the LoRA checkpoint path
        # to manage names like ViT-B/16
        backbone = self.model.arch.replace('/', '').replace('-', '').lower()
        load_path = f'{kwargs.get("results_dir")}/{backbone}/{kwargs.get("set_id")}/{kwargs.get("k_shot")}-shots/seed{kwargs.get("seed")}/{backbone}_LoRA.pt'

        if not os.path.exists(load_path):
            raise FileNotFoundError(f'File {load_path} does not exist.')

        loaded_data = torch.load(load_path)

        metadata = loaded_data['metadata']
        if metadata['r'] != self.rank:
            raise ValueError(
                f"r mismatch: expected {self.rank}, found {metadata['r']}")
        if metadata['alpha'] != self.alpha:
            raise ValueError(
                f"alpha mismatch: expected {self.alpha}, found {metadata['alpha']}")
        if metadata['encoder'] != self.encoder:
            raise ValueError(
                f"Encoder mismatch: expected {self.encoder}, found {metadata['encoder']}")
        if metadata['params'] != self.params:
            raise ValueError(
                f"Params mismatch: expected {self.params}, found {metadata['params']}")
        if metadata['position'] != self.position:
            raise ValueError(
                f"Position mismatch: expected {self.position}, found {metadata['position']}")

        weights = loaded_data['weights']
        for i, layer in enumerate(self.list_lora_layers):
            layer_weights = weights[f'layer_{i}']
            if 'q' in self.params and 'q_proj' in layer_weights:
                layer.q_proj.w_lora_A.data.copy_(
                    layer_weights['q_proj']['w_lora_A'])
                layer.q_proj.w_lora_B.data.copy_(
                    layer_weights['q_proj']['w_lora_B'])
            if 'k' in self.params and 'k_proj' in layer_weights:
                layer.k_proj.w_lora_A.data.copy_(
                    layer_weights['k_proj']['w_lora_A'])
                layer.k_proj.w_lora_B.data.copy_(
                    layer_weights['k_proj']['w_lora_B'])
            if 'v' in self.params and 'v_proj' in layer_weights:
                layer.v_proj.w_lora_A.data.copy_(
                    layer_weights['v_proj']['w_lora_A'])
                layer.v_proj.w_lora_B.data.copy_(
                    layer_weights['v_proj']['w_lora_B'])
            if 'o' in self.params and 'proj' in layer_weights:
                layer.proj.w_lora_A.data.copy_(layer_weights['proj']['w_lora_A'])
                layer.proj.w_lora_B.data.copy_(layer_weights['proj']['w_lora_B'])

        print(f'LoRA weights loaded from {load_path}')

    def prepare_optimizer(self, **kwargs):
        # optimizer
        self.optimizer = torch.optim.AdamW(
            self.get_lora_parameters(),
            weight_decay=1e-2,
            betas=(0.9, 0.999), 
            lr=kwargs.get("lr")
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, self.total_iters, eta_min=1e-6)
    

    def forward(self, *args, **kwargs):
        return self.inference(*args, **kwargs)
    
    def step(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def inference(self, inputs):
        if inputs.ndim == 3:
            inputs = inputs.unsqueeze(0)
        return self.model(inputs)