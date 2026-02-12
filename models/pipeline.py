import os
import torch
import random
import torch.nn as nn
import models
from models.base import BasePipeline
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoTokenizer
from models.llm.qwen2_5_vl_custom import Qwen2_5_VL_Custom
# from models.generation_utils import generate_caption
#, load_peft_weights, set_peft_model_state_dict, PeftModel

class PlainPromptPipeline(BasePipeline):
    
    def _ensure_prompt_inputs(
        self,
        B, V,
        modality_mask=None,
        context=None,
        prompt=None,
        target=None,
        input_ids=None,
        attention_mask=None,
        max_length=512,
    ):

        """
        Return (input_ids, attention_mask, targets or None).
        if IDs/masks are missing or have wrong #visual tokens, rebuild from text prompt.
        """

        need_build = (input_ids is None) or (attention_mask is None)
        if not need_build:
            counts = self._count_visual_placeholders(input_ids)
            if any(c != V or c == 0 for c in counts):
                need_build = True

        if need_build:
            base_prompt = self.pick_prompt()
            prompts, targets = self.build_prompt_with_img_tag(
                base_prompt, B, V, mask=modality_mask, context=context, target=target
            )

            tok = self.tokenizer(prompts, return_tensors="pt", padding=True,
                                truncation=True, max_length=max_length)
            input_ids = tok.input_ids.to(self.llm.device)
            attention_mask = tok.attention_mask.to(self.llm.device)
            return input_ids, attention_mask, targets
        else:
            return (input_ids.to(self.llm.device),
                    attention_mask.to(self.llm.device),
                    target)

    def _make_inputs_embeds(self, input_ids, visual_embeds):
        """
        Return inputs_embeds with [VISUAL] positions replaced by visual_embeds.
        """
        inputs_embeds = self.llm.get_input_embeddings()(input_ids)
        B = inputs_embeds.size(0)
        tokens = [
            self.tokenizer.convert_ids_to_tokens(row.tolist(), skip_special_tokens=False)
            for row in input_ids
        ]

        for b in range(B):
            vis_pos = [i for i, t in enumerate(tokens[b]) if t == "[VISUAL]"]
            if len(vis_pos) != visual_embeds.size(1):
                raise ValueError(
                    f"VISUAL tokens: {len(vis_pos)} != visual_embeds. {visual_embeds.size(1)}"
                )
            inputs_embeds[b, vis_pos, :] = visual_embeds[b]
        return inputs_embeds
    
    def prepare_forward(
        self,
        *,
        pixel_values: torch.Tensor,
        modality_mask: torch.Tensor = None,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.LongTensor = None,
        labels: torch.LongTensor = None,
        context=None,
        prompt: str = None,
        target=None,
        max_length: int = 512,
        **kwargs,
        ):
        """
        Processes input image (and optional prompt) to generate text output.

        Returns:
            (inputs_embeds, attention_mask, labels)
        """
        
        ##### vision
        visual_embeds = self.encode_vision(pixel_values, mask=modality_mask)
        B, V = visual_embeds.shape[:2]

        ##### language
        input_ids, attention_mask, maybe_targets = self._ensure_prompt_inputs(
            B, V,
            modality_mask=modality_mask,
            context=context,
            prompt=prompt,
            target=target,
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
        )

        ##### labels
        if labels is None and maybe_targets is not None:
            labels = self._get_labels(input_ids, maybe_targets).to(self.llm.device)
        elif labels is not None:
            labels = labels.to(self.llm.device)
        
        inputs_embeds = self._make_inputs_embeds(input_ids, visual_embeds)
        
        
        if labels is not None and labels.size(1) != input_ids.size(1):
            B_, T, L = input_ids.size(0), input_ids.size(1), labels.size(1)
            full = input_ids.new_full((B_, T), -100)
            full[:, -L:] = labels
            labels = full

        # empty as opposed to Qwen's native pipeline where image_grid and other vision args are passed
        extra_kwargs = {}

        return inputs_embeds, attention_mask, labels, extra_kwargs

        
    def prepare_generation(self, batch, *, max_length: int = 512, **kwargs):
        """
        Build generation-ready inputs from a collator batch.
        Return: (input_embeds, attention_mask, prompt_lens)
        """

        inputs_embeds, attn_mask, _, extra = self.prepare_forward(
            pixel_values=batch["pixel_values"],
            modality_mask=batch["modality_mask"],
            attention_mask=batch.get("modality_mask"),
            input_ids=batch.get("input_ids"),
            labels=None,
            context=batch.get("context"),
            prompt=batch.get("prompt"),
            target=None,
            max_length=max_length,
            **kwargs,
        )

        return inputs_embeds, attn_mask, extra


class ChatTemplatePipeline(BasePipeline):
    def __call__(self, mri_tensor, mask=None, prompt=None, target=None, context=None):
        """
        Builds and uses a chat prompt.
        Can customize later for multiturn conversation.

        """
        # VISION FIRST
        visual_embeds = self.encode_vision(mri_tensor)

        # CHAT TEMPLATE
        text_prompt = self.pick_prompt()

        conversation = {
            {
                "role": "user",
                "content": [{"type": "text",
                            "text": text_prompt
                            }]
            }
        }

        pass
