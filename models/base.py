import os
from typing import Optional, List
import torch
import random
import torch.nn as nn
from hydra.utils import instantiate
from transformers import AutoTokenizer
from peft import LoraConfig, TaskType

from utils.ops import freeze_batchnorm
from models.llm_factory import build_llm_from_cfg
from utils.ops import _py

class VLAdapter(nn.Module):
    def __init__(self, vision_feat_dim, llm_hidden_size, num_tokens=32, nhead=8):
        """
        Initializes the VLAdapter with configuration parameters.

        Args:
            cfg: OmegaConf configuration object with 'vision_model' and 'llm' sections.
        """
        super(VLAdapter, self).__init__()
        
        self.vision_feat_dim = vision_feat_dim
        self.llm_hidden_size = llm_hidden_size
        self.num_tokens = num_tokens
        self.proj = nn.Linear(vision_feat_dim, llm_hidden_size)
        self.query = nn.Parameter(torch.randn(1, num_tokens, llm_hidden_size)) # learned queries
        self.attn = nn.MultiheadAttention(llm_hidden_size, nhead, batch_first=True)
        self.ln_in = nn.LayerNorm(llm_hidden_size)
        self.ln_out = nn.LayerNorm(llm_hidden_size)
        self.gamma = nn.Parameter(torch.ones(1))                # learned scale
        
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(self, vision_features, pos_emb=None):
        """
        Forward pass for the VLAdapter.

        Args:
            vision_features: Features extracted from the vision model.

        Returns:
            Processed features ready for LLM input.
        """
        # Process vision features and return them
        x = vision_features
        B = x.size(0)
        # Accept [B, D, ...] (e.g., [B, C, H, W] or [B, D, H, W, T]) or [B, N, D]
        if x.dim() >= 3 and x.shape[1] != self.proj.in_features:
            # assume [B, D_in, ...] → [B, N, D_in]
            x = x.view(B, x.shape[1], -1).permute(0, 2, 1)
        # [B, N, D_in] → [B, N, D]
        x = self.proj(x)
        if pos_emb is not None:
            # pos_emb should be [B, N, D]; add or concat before LN if you have it
            x = x + pos_emb
        x = self.ln_in(x)

        # learned queries attend to x → [B, T, D]
        q = self.query.expand(B, -1, -1)
        z, _ = self.attn(q, x, x)  # queries = q, keys/values = x
        z = self.ln_out(z) * self.gamma  # scale to LLM stats
        return z  # [B, T, D]
    

class PromptStrategy:
    RANDOM = "random"
    FIXED = "fixed"

class BasePipeline(nn.Module):
    def __init__(self, cfg, build_for_pretrained=False, llm_config_override=None, do_train=False, defer_llm_init=False):
        """
        Initializes the Pipeline with vision and language models based on OmegaConf config.

        Args:
            cfg: OmegaConf configuration object with 'vision_model' and 'llm' sections.
        """
        super(BasePipeline, self).__init__()
        
        ic(cfg)
        ic(type(cfg.visionmodel))
        # Resolve any config arguments needed
        if cfg.visionmodel is not None and (cfg.visionmodel.cfg.modal is None or cfg.visionmodel.cfg.modal != cfg.img_modal):
            cfg.visionmodel.cfg.modal = cfg.img_modal
        ic(cfg)

        self.cfg = cfg
        self.build_for_pretrained = build_for_pretrained
        self.llm_config_override = llm_config_override
        self.do_train = do_train
        self.defer_llm_init = defer_llm_init

        self._init_light()
        self.llm = None
        if not self.defer_llm_init:
            self._init_llm()

        # if self.do_train:
        #     if getattr(self.cfg.llm, "gradient_checkpointing", True) and hasattr(self.llm, "gradient_checkpointing_enable"):
        #         self.llm.gradient_checkpointing_enable()
        #     if hasattr(self.llm, "enable_input_require_grads"):
        #         self.llm.enable_input_require_grads()
        # else:
        #     if getattr(self.cfg.llm, "gradient_checkpointing", True) and hasattr(self.llm, "gradient_checkpointing_disable"):
        #         self.llm.gradient_checkpointing_disable()
        #     if hasattr(self.llm, "enable_input_require_grads"):
        #         self.llm.requires_grad_(False)

        ic(type(self.llm))
        self._init_prompts()
        

    def _init_light(self):
        """
        Dynamically imports and initializes a model from config.

        Args:
            model_cfg: OmegaConf section with 'module' and 'class' and 'params' (dict).

        Returns:
            Instantiated model.
        """
        
        # Instantating the vision model
        self.vision_model = instantiate(self.cfg.visionmodel)

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.llm.name,
                                                       trust_remote_code=True,
                                                       **self.cfg.llm.params.tokenizer)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.special_tokens_dict = {"additional_special_tokens": ["<img>","</img>","[VISUAL]"]}
        self.tokenizer.add_special_tokens(self.special_tokens_dict)
        
    def _init_llm(self):
        lora_cfg = None
        if getattr(self.cfg.llm, "use_lora", False):
            lora_cfg = LoraConfig(
                r=self.cfg.llm.lora_rank,
                lora_alpha=self.cfg.llm.lora_alpha,
                lora_dropout=self.cfg.llm.lora_dropout,
                bias=self.cfg.llm.lora_bias,
                task_type=TaskType.CAUSAL_LM,
                target_modules=_py(self.cfg.llm.lora_target_modules),
            )

        self.llm = build_llm_from_cfg(
            base_model_id=self.cfg.llm.name,
            attn_impl=self.cfg.llm.get("attn_implementation", None),
            load_in_4bit=self.cfg.llm.get("load_in_4bit", False),
            load_in_8bit=self.cfg.llm.get("load_in_8bit", False),
            torch_dtype=torch.bfloat16 if self.cfg.llm.get("dtype", "bfloat16") == "bfloat16" else torch.float16,
            device_map=None,
            use_lora=getattr(self.cfg.llm, "use_lora", False),
            lora_cfg=lora_cfg,
            do_train=self.do_train,
            tokenizer=self.tokenizer,
            int8_skip=self.cfg.llm.get("llm_int8_skip_modules", None),
        )
        
        if hasattr(self, 'vision_model'):
            ic(self.vision_model.in_features)
            llm_hidden_size = self._get_llm_hidden_size(self.cfg.llm.name)

            if hasattr(self, "vision_model") and self.vision_model.in_features[0] != llm_hidden_size:
                self.vl_adapter = VLAdapter(
                    vision_feat_dim=self.vision_model.in_features[0],
                    llm_hidden_size=llm_hidden_size,
                    num_tokens=self.cfg.num_tokens,
                )

    def attach_llm(self, llm):
        self.llm = llm
        self.llm.config.use_cache = False
        if self.do_train and hasattr(self.llm, "train"):
            self.llm.train(True)

    def _init_prompts(self):
        self.prompt_pool = list(self.cfg.prompt_pool)
        self.fixed_prompt = self.cfg.default_fixed_prompt or (self.prompt_pool[0] if self.prompt_pool else "")
        self.prompt_strategy = self.cfg.prompt_strategy
        ic(self.prompt_pool, self.fixed_prompt, self.prompt_strategy)

    def set_prompt_strategy (self, strategy: str, fixed_prompt: Optional[str] = None):
        if strategy not in (PromptStrategy.FIXED, PromptStrategy.RANDOM):
            raise ValueError(f"Unknown strategy: {strategy}")
        
        self.prompt_strategy = strategy
        if fixed_prompt is not None:
            self.fixed_prompt = fixed_prompt

    def pick_prompt(self) -> str:
        ic(self.prompt_strategy)
        if self.prompt_strategy == PromptStrategy.FIXED:
            return self.fixed_prompt
        if not self.prompt_pool:
            return self.fixed_prompt
        
        return self._sample_prompt()

    def set_eval_mode(self, fixed_prompt: Optional[str] = None):
        super().eval()
        self.llm.eval()
        self.set_prompt_strategy(PromptStrategy.FIXED, fixed_prompt)
        if getattr(self.cfg.llm, "gradient_checkpointing", True) and hasattr(self.llm, "gradient_checkpointing_disable"):
            self.llm.gradient_checkpointing_disable()
    
    def set_train_mode(self):
        ic('here')
        super().train()
        self.llm.train()
        self.set_prompt_strategy(PromptStrategy.RANDOM)
        if getattr(self.cfg.llm, "gradient_checkpointing", True) and hasattr(self.llm, "gradient_checkpointing_enable"):
            self.llm.gradient_checkpointing_enable()
        if hasattr(self.llm, "enable_input_require_grads"):
            self.llm.enable_input_require_grads()
        # Since our effective batch size (B x accumulation steps) is tiny,
        # it is safer to freeze batch norm in the vision model to avoid updating running stats from single samples/images,
        # which destabilizes training.
        if hasattr(self, "vision_model"):
            freeze_batchnorm(self.vision_model)
        if hasattr(self, "vl_adapter"):
            freeze_batchnorm(self.vl_adapter)

        ic(any(p.requires_grad for p in self.llm.parameters()))

    def _sample_prompt(self):
        """
        Samples a prompt from the prompt pool.

        Returns:
            str: A randomly selected prompt.
        """
        return random.choice(self.prompt_pool)

    def _get_llm_hidden_size(self, model_name):
        """
        Returns the hidden size of the LLM.

        Returns:
            int: Hidden size of the LLM.
        """
        from transformers import AutoConfig
        try:
            return AutoConfig.from_pretrained(model_name, trust_remote_code=True).hidden_size
        except:
            raise ValueError(f"Could not determine hidden size for model {model_name}.")


    def encode_vision(self, pixel_values, mask=None):
        fusion_feats = self.vision_model(pixel_values, mask=mask, features_only=True)
        ic(fusion_feats.shape)
        visual_embeds = self.vl_adapter(fusion_feats)  # [B, N, D]
        return visual_embeds
    
    def build_prompt_with_img_tag(self, text_prompt, batch_size, num_visual_tokens, mask=None, context=None, target=None):
        batch_prompts = []
        batch_targets = []
        for b in range(batch_size):
            if self.cfg.use_modality_prompt:
                assert mask is not None, ValueError("Modality mask is missing!")
                modality = [m for i,m in enumerate(self.vision_model.modal) if mask[b,i]]
                available_mods = ', '.join(modality)
                ic(mask[b], available_mods)
                modality_prompt_str = self.cfg.modality_prompt_template.format(modalities=available_mods)
                case_prompt = (
                    f"{text_prompt}\n"
                    f"{modality_prompt_str}.\n" 
                )
            else:
                case_prompt = f"{text_prompt}\n"

            dummy_tokens = " [VISUAL] " * num_visual_tokens
            case_prompt += f"<img>{dummy_tokens.strip()}</img>\n\n"

            if context:
                ic(context)
                case_prompt += "Clinical context:\n" + ", ".join([f"{k}: {v}" for k,v in context[b].items()]) + ".\n\n"

            case_prompt += "Findings:\n"

            target_text = " " + target[b] if isinstance(target, list) else " " + target if target is not None else ""
            full_text = case_prompt + target_text
            batch_prompts.append(full_text)
            batch_targets.append(target_text)

        return batch_prompts, batch_targets
    
    def _get_labels(self, input_ids, targets):
        target_encoding = self.tokenizer(
            targets,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.llm.device)
        target_input_ids = target_encoding.input_ids
        ic(target_input_ids.shape)
        
        target_lens = (target_input_ids != self.tokenizer.pad_token_id).sum(dim=1)  # [B]

        prompt_len = input_ids.shape[1] - target_lens
        
        labels = torch.full_like(input_ids, -100)
        labels[:, prompt_len:] = input_ids[:, prompt_len:]
        
        return labels


    def _count_visual_placeholders(self, input_ids):
        toks = [self.tokenizer.convert_ids_to_tokens(seq, skip_special_tokens=False) for seq in input_ids.tolist()]

        return [sum(1 for t in row if t == "[VISUAL]") for row in toks]