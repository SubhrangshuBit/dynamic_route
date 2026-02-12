import torch
import torch.nn as nn
import torch.nn.functional as F
# from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from transformers.modeling_outputs import CausalLMOutputWithPast


class Qwen2_5_VL_Custom(Qwen2_5_VLForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)

    # def forward(self, 
    #         input_ids: torch.Tensor =None,
    #         inputs_embeds: torch.Tensor =None,
    #         attention_mask: torch.Tensor =None,
    #         labels: torch.Tensor =None,
    #         position_ids=None,
    #         past_key_values=None,
    #         use_cache=None,
    #         return_dict=None,
    #         **kwargs):
        
    #     # Filter out known invalid keys for language_model
    #     valid_keys = {
    #         "past_key_values", "use_cache", "position_ids", "cache_position", "return_dict"
    #     }
    #     filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_keys}
        
    #     if inputs_embeds is None: ### inference
    #         return super().forward(
    #             input_ids=input_ids,
    #             attention_mask=attention_mask,
    #             labels=labels,
    #             position_ids=position_ids,
    #             past_key_values=past_key_values,
    #             use_cache=use_cache,
    #             return_dict=return_dict,
    #             **filtered_kwargs
    #         )

    #     # ic(dir(self.model.language_model))
    #     hidden_states = self.model.language_model(
    #         inputs_embeds=inputs_embeds,
    #         attention_mask=attention_mask,
    #         **filtered_kwargs
    #     )[0]

    #     logits = self.lm_head(hidden_states)

    #     loss = None
    #     if labels is not None:
    #         shift_logits = logits[..., :-1, :].contiguous()
    #         shift_labels = labels[..., 1:].contiguous()

    #         loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
    #         loss = loss_fct(
    #             shift_logits.view(-1, shift_logits.size(-1)),
    #             shift_labels.view(-1)
    #             )

    #     return {
    #         "logits": logits,
    #         "loss": loss
    #     }

    