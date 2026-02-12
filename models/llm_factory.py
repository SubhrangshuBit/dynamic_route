# models/llm_factory.py
from typing import Optional
import torch
from transformers import AutoConfig
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)
from peft import PeftModel, get_peft_model, LoraConfig, prepare_model_for_kbit_training
try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None


def make_bnb_cfg(load_in_4bit: bool, load_in_8bit: bool, int8_skip=None):
    if not (load_in_4bit or load_in_8bit):
        return None
    assert BitsAndBytesConfig is not None, "BitsAndBytesConfig requires transformers with bnb support"
    return BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=int8_skip,
    )


def safe_resize_token_embeddings(model, tokenizer):
    emb = model.get_input_embeddings()
    if emb is None or tokenizer is None:
        return
    need = len(tokenizer)
    have = int(emb.num_embeddings)
    if need == have:
        return
    # allow padded multiples (common in Qwen)
    for m in (64, 128, 256, 512):
        if have == ((need + m - 1) // m) * m:
            return
    model.resize_token_embeddings(need)
    model.config.vocab_size = need


def build_llm_from_cfg(
    *,
    base_model_id: str,
    attn_impl: Optional[str],
    load_in_4bit: bool,
    load_in_8bit: bool,
    torch_dtype,
    device_map=None,
    use_lora: bool = False,
    lora_cfg: Optional[LoraConfig] = None,
    do_train: bool = False,
    tokenizer=None,
    int8_skip=None,
):
    bnb = make_bnb_cfg(load_in_4bit, load_in_8bit, int8_skip=int8_skip)
    config = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    
    
    if "qwen3" in base_model_id.lower() and "a3b" in base_model_id.lower():
        CLSNAME = Qwen3VLMoeForConditionalGeneration
    elif "qwen3" in base_model_id.lower():
        CLSNAME = Qwen3VLForConditionalGeneration
    elif "qwen2.5" in base_model_id.lower():
        CLSNAME = Qwen2_5_VLForConditionalGeneration
    else:
        raise ValueError(f"Model Card {base_model_id} is not supported!")
    
    llm = CLSNAME.from_pretrained(
        base_model_id,
        config=config,
        trust_remote_code=True,
        quantization_config=bnb,
        device_map=device_map,
        attn_implementation=attn_impl,
        torch_dtype=torch_dtype,
    )

    if bnb is not None and do_train:
        ic('preparing for kbit training...')
        llm = prepare_model_for_kbit_training(llm, use_gradient_checkpointing=True)

    if use_lora and lora_cfg is not None:
        ic('getting peft model...')
        llm = get_peft_model(llm, lora_cfg)

    if tokenizer is not None:
        safe_resize_token_embeddings(llm, tokenizer)

    llm.to(dtype=torch_dtype)
    
    llm.get_input_embeddings().weight.data = (
        llm.get_input_embeddings().weight.data.to(torch_dtype)    
    )

    if hasattr(llm, "lm_head") and hasattr(llm.lm_head, "weight"):
        llm.lm_head.weight.data = llm.lm_head.weight.data.to(torch.bfloat16)

    return llm

def unwrap_peft(model):
    """
    Recursively unwrap PEFT models to get the base HF model.
    """
    while isinstance(model, PeftModel):
        model = model.base_model
        if hasattr(model, "model"):
            model = model.model
    return model


def is_moe_qwen3(model) -> bool:
    """
    True iff the underlying model is Qwen3-VL-MoE.
    """
    base = unwrap_peft(model)
    return isinstance(base, Qwen3VLMoeForConditionalGeneration)

# def is_moe_qwen3(model) -> bool:
#     """
#     Robust MoE detection for Qwen3-VL MoE models without relying on config fields
#     or submodule names (which can vary across versions).
#     """
#     # unwrap DDP/FSDP wrappers
#     m = model.module if hasattr(model, "module") else model

#     # get llm object if you wrap it in a pipeline
#     llm = getattr(getattr(m, "pipeline", None), "llm", None)
#     if llm is None:
#         llm = m  # fall back: model itself might be the HF model

#     cls = llm.__class__
#     name = cls.__name__.lower()
#     mod  = cls.__module__.lower()

#     ic(cls, name, mod)

#     # Most reliable: class name contains "moe"
#     if "moe" in name:
#         return True

#     # Backup: module path indicates moe implementation
#     if "qwen3_vl_moe" in mod:
#         return True

#     return False
