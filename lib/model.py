# coding=utf-8
"""Vision-language model loading with optional LoRA and vision component unfreezing."""

import warnings

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


# =============================================================================
# Suppress noisy library warnings
# =============================================================================

def _setup_warnings():
    warnings.filterwarnings("ignore", message=".*torchcodec.*")
    warnings.filterwarnings("ignore", message=".*torchvision.*")
    warnings.filterwarnings("ignore", message=".*TorchCodec.*")
    warnings.filterwarnings("ignore", message=".*torch_dtype.*")
    warnings.filterwarnings("ignore", message=".*TRANSFORMERS_CACHE.*")
    warnings.filterwarnings("ignore", message=".*use_cache.*")
    warnings.filterwarnings("ignore", message=".*video decoding.*")
    warnings.filterwarnings("ignore", message=".*deprecated.*video.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="transformers.video_processing_utils")
    warnings.filterwarnings("ignore", category=UserWarning, module="transformers.video_utils")
    warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.utils.checkpoint")
    warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
    warnings.filterwarnings("ignore", category=DeprecationWarning)


_setup_warnings()


# =============================================================================
# Parameter freezing helpers
# =============================================================================

def freeze_all(model):
    """Freeze all model parameters."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_vision(model):
    """Unfreeze the visual encoder (model.visual), if present."""
    if hasattr(model, "visual"):
        for p in model.visual.parameters():
            p.requires_grad = True


def unfreeze_vision_merger(model):
    """Unfreeze the vision-to-language projection module, if present."""
    for name in ["multi_modal_projector", "vision_merger", "vision_proj", "visual_proj"]:
        module = getattr(model, name, None)
        if module is not None:
            for p in module.parameters():
                p.requires_grad = True
            print(f"[model] Unfroze vision merger: {name}")
            break


# =============================================================================
# Model loading
# =============================================================================

def load_model(config: dict):
    """
    Load a vision-language model and processor from config.

    Supports optional LoRA (PEFT), and selective unfreezing of vision components.

    Args:
        config: Dict with keys:
            model_id, train_max_len, hf_read_token (opt), device_map (opt),
            use_lora (opt), lora_r, lora_alpha, lora_dropout, lora_target_modules,
            train_vision_encoder (opt), train_vision_merger (opt).

    Returns:
        (model, processor)
    """
    model_id = config["model_id"]
    train_max_len = config["train_max_len"]
    hf_read_token = config.get("hf_read_token")
    device_map = config.get("device_map", None)

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        token=hf_read_token,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        ignore_mismatched_sizes=True,
        attn_implementation="flash_attention_2",
    )
    processor = AutoProcessor.from_pretrained(model_id, token=hf_read_token)

    if config.get("use_lora", False):
        import deepspeed
        from peft import LoraConfig, get_peft_model
        peft_config = LoraConfig(
            r=config.get("lora_r", 64),
            lora_alpha=config.get("lora_alpha", 128),
            lora_dropout=config.get("lora_dropout", 0.05),
            target_modules=config.get("lora_target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"]),
            bias="none",
            task_type="CAUSAL_LM",
        )
        with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
            model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    if config.get("train_vision_encoder", False):
        unfreeze_vision(model)
    if config.get("train_vision_merger", False):
        unfreeze_vision_merger(model)

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"Trainable parameters: {len(trainable)}\n{'=' * 50}")

    processor.model_max_length = train_max_len
    processor.padding_side = "right"
    for cfg in [model.config, getattr(model, "generation_config", None)]:
        if cfg is not None:
            cfg.pad_token_id = processor.tokenizer.pad_token_id
            cfg.eos_token_id = processor.tokenizer.eos_token_id
            cfg.bos_token_id = processor.tokenizer.bos_token_id

    return model, processor
