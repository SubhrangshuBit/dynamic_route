import torch
import torch.nn as nn
from contextlib import nullcontext

from clip import load, tokenize
from utils import mask_image_features
from maple_clip.maple import CustomCLIP as MaPLeCLIP
from open_clip import create_model_and_transforms, get_tokenizer
from loralib import (
    PlainMultiheadAttentionLoRA, 
    INDEX_POSITIONS_TEXT, 
    INDEX_POSITIONS_VISION
)

class TextEncoder(nn.Module):
    def __init__(self, clip_model, openclip=False):
        super().__init__()
        self.openclip = openclip
        if self.openclip: # Specifically for HFTextEncoder for BioMedCLIP/PubMedBERT [ref: https://github.com/HealthX-Lab/BiomedCoOp/blob/main/trainers/CoOp/coop_biomedclip.py]
            self.model = clip_model
            self.dtype = self.model.text.transformer.dtype
        else:
            self.transformer = clip_model.transformer
            self.positional_embedding = clip_model.positional_embedding
            self.ln_final = clip_model.ln_final
            self.text_projection = clip_model.text_projection

            if self.openclip:
                self.dtype = clip_model.visual.conv1.weight.dtype
                self.register_buffer("attn_mask", clip_model.attn_mask, persistent=False)
            else:
                self.dtype = clip_model.dtype


    def forward(self, prompts, tokenized_prompts):
        """
        This code is identical to the `forward` function of OpenAI's CLIP, but it does not 
        tokenize text on the fly to then lookup the word embedding table. 
        """
        if self.openclip: # Specifically for HFTextEncoder for BioMedCLIP/PubMedBERT
            x = self.model.encode_text(prompts, True, tokenized_prompts)
        else:
            x = prompts + self.positional_embedding.type(self.dtype)
            x = x.permute(1, 0, 2)
            if hasattr(self, "attn_mask"):
                x = self.transformer(x, attn_mask=self.attn_mask)
            else:
                x = self.transformer(x)
            x = x.permute(1, 0, 2)
            x = self.ln_final(x).type(self.dtype)
            x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

class ClipWrapper(nn.Module):
    def __init__(self, 
                 device,
                 arch="ViT-B/16",
                 pretrained="openai",
                 lora=True,
                 ctx_init=None, 
                 freeze_vision=False,
                 freeze_text=False,
                 cache_text_features=False,
                 use_text_templates=False,
                 ):

        super(ClipWrapper, self).__init__()
        self.arch = arch
        self.lora = lora
        if self.lora:
            self.position='all'
        self.pretrained = pretrained
        if pretrained == "openai":
            if arch == 'pubmedclip':
                model_name='ViT-B/32'
                clip, _, _ = load(model_name, 
                                  device=device)
                self.tokenize_callable = tokenize
                checkpoint = torch.load("../huggingface/clip/PubMedCLIP_ViT32.pth", weights_only=True)
                clip.load_state_dict(checkpoint['state_dict'])
            else:                    
                clip, _, _ = load(self.arch, device=device)
                self.tokenize_callable = tokenize
        else:
            clip, _, _ = create_model_and_transforms(self.arch, device=device)
            self.tokenize_callable = get_tokenizer(self.arch)
        
        self.name = f"CLIP-{arch}"
        # print("Model arch: \n", clip)
        self.image_encoder = clip.visual
        #TODO: Do we need to build an HFTextEncoder for BiomedCLIP???
        self.text_encoder = TextEncoder(clip, openclip=pretrained!="openai") 
        self.logit_scale = clip.logit_scale.data
        
        self.cache_text_features = cache_text_features
        self.use_text_templates = use_text_templates

        if self.use_text_templates:
            from data.imagenet_prompts import tip_imagenet_templates
            self.prompt_templates = tip_imagenet_templates
            self.token_embedding = clip.token_embedding
        else:
            self.hard_prompt = ctx_init.replace("_", " ")
            self.token_embedding = clip.text.transformer.embeddings.word_embeddings if 'biomedclip' in self.name.lower() else clip.token_embedding
        
        self.freeze_text = freeze_text
        self.freeze_vision = freeze_vision
        
    @property
    def dtype(self):
        if 'biomedclip' in self.name.lower():
            return self.image_encoder.trunk.patch_embed.proj.weight.dtype
        else:
            return self.image_encoder.conv1.weight.dtype
    
    @property
    def device(self):
        if 'biomedclip' in self.name.lower():
            return self.image_encoder.trunk.patch_embed.proj.weight.device
        else:
            return self.image_encoder.conv1.weight.device
    
    @property
    def temp(self):
        return 1/self.logit_scale.exp()
        

    def reset_classnames(self, classnames):
        self.classnames = classnames

        if self.use_text_templates:
            hard_prompts = []
            for cls in classnames:
                for template in self.prompt_templates:
                    hard_prompts.append(template.format(cls))
            self.tokenized_descriptions = self.tokenize_callable(hard_prompts).to(self.device)
        else:
            print("Here")
            class_descriptions = [f"{self.hard_prompt} {name}." for name in classnames]
            print(class_descriptions)
            self.tokenized_descriptions = self.tokenize_callable(class_descriptions).to(self.device)
        
        if self.cache_text_features and hasattr(self, "text_features"):
            delattr(self, "text_features")

    def get_text_features(self):

        tokenized_prompts = self.tokenized_descriptions
        prompts = self.token_embedding(tokenized_prompts).type(self.dtype)
        
        t_features = self.text_encoder(prompts, tokenized_prompts)
        norm_feats = t_features / t_features.norm(dim=-1, keepdim=True)

        if self.use_text_templates:
            norm_feats = norm_feats.chunk(len(self.classnames), dim=0)
            classifiers = []
            for i, nf in enumerate(norm_feats):
                classifier = nf.mean(dim=0)
                classifier /= classifier.norm()
                classifiers.append(classifier)
            norm_feats = torch.stack(classifiers, dim=0)

        return norm_feats
    

    def get_image_features(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        # FIXME: When not experimenting remove this
        # image_features = mask_image_features(image_features,
        #                                         mask_ratio=0.50,
        #                                         mask_type="bottom",
        #                                         mask_value=0.0
        #                                         )
        return image_features
    
    def apply_lora(self, args):
        list_lora_layers = []
        if not self.freeze_text:
            indices = INDEX_POSITIONS_TEXT[self.position]
            if not self.text_encoder.openclip:
                text_encoder = self.text_encoder.transformer
            else:
                print("Yet to implement")
            for i, block in enumerate(text_encoder.resblocks):
                print(f"Residual Attention Block {i}: {block}")
                if i in indices:
                    for name, submodule in block.named_children():
                        if isinstance(submodule, nn.MultiheadAttention):
                            new_multi_head_lora = PlainMultiheadAttentionLoRA(
                                submodule, 
                                enable_lora=args.params,
                                r=args.r, 
                                lora_alpha=args.alpha, 
                                dropout_rate=args.dropout_rate
                            )
                            setattr(block, name, new_multi_head_lora)
                            list_lora_layers.append(new_multi_head_lora)

        if not self.freeze_vision:
            indices = INDEX_POSITIONS_VISION[self.arch][self.position]
            if not self.text_encoder.openclip:
                vision_encoder = self.image_encoder.transformer
            else:
                print("Yet to implement")
            for i, block in enumerate(vision_encoder.resblocks):
                print(f"Residual Attention Block {i}: {block}")
                if i in indices:
                    for name, submodule in block.named_children():
                        if isinstance(submodule, nn.MultiheadAttention):
                            new_multi_head_lora = PlainMultiheadAttentionLoRA(
                                submodule, 
                                enable_lora=args.params, 
                                r=args.r, 
                                lora_alpha=args.alpha, 
                                dropout_rate=args.dropout_rate
                            )
                            setattr(block, name, new_multi_head_lora)
                            list_lora_layers.append(new_multi_head_lora)
        return list_lora_layers


    def inference(self, image):
        # encode images (you don't need gradients if you only learn the textual prompts)
        cm = torch.no_grad if self.freeze_vision else nullcontext
        with cm():
            image_features = self.get_image_features(image)

        # encode texts
        cm = torch.no_grad if self.freeze_text else nullcontext
        with cm():
            if self.cache_text_features:
                if not hasattr(self, "text_features") or self.text_features is None:
                    self.text_features = self.get_text_features()
                text_features = self.text_features
            else:
                text_features = self.get_text_features()

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()
        return logits

    def forward(self, image):
        return self.inference(image)


def get_clip(clip_arch, pretrained, device, ctx_init, 
             freeze_text=False, freeze_vision=False, 
             cache_text_features=False, use_text_templates=False, 
             maple_weights=None, n_maple_ctx=2, maple_prompt_depth=3, maple_seed=1):

    if not maple_weights:
        return ClipWrapper(
            device, 
            arch=clip_arch,
            pretrained=pretrained,
            ctx_init=ctx_init, 
            freeze_text=freeze_text,
            freeze_vision=freeze_vision,
            cache_text_features=cache_text_features,
            use_text_templates=use_text_templates,
        )
    else:
        model = MaPLeCLIP(
            clip_arch=clip_arch,
            n_ctx=n_maple_ctx,
            ctx_init=ctx_init,
            prompt_depth=maple_prompt_depth,
            freeze_text=freeze_text,
            freeze_vision=freeze_vision,
            cache_text_features=cache_text_features
        )
        path_to_pretraining = f"weights/maple_seed{maple_seed}.pth"
        model.load_pretrained(ckpt_path=path_to_pretraining)
        return model

