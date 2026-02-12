# models/checkpoint_io.py
import json, os, torch

from icecream import ic
from dataclasses import dataclass, asdict
from typing import Optional
from pathlib import Path
from transformers import AutoProcessor, AutoConfig, BitsAndBytesConfig
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)

from peft import PeftModel
try:
    from omegaconf import DictConfig, ListConfig, OmegaConf
except Exception:
    DictConfig = tuple()
    ListConfig = tuple()
    OmegaConf = None

try:
    import safetensors.torch as safe_torch
    from safetensors.torch import load_file
except Exception:
    safe_torch = None
    
@dataclass
class VLMManifest:
    format: str                         # "adapters" | "merged"
    base_model_id: str
    llm_dtype: str = "bfloat16"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    attn_implementation: Optional[str] = None
    notes: Optional[str] = None
    def to_json(self) -> str: return json.dumps(asdict(self), indent=2)
    @staticmethod
    def from_path(path: str) -> "VLMManifest":
        with open(os.path.join(path, "manifest.json"), "r") as f:
            return VLMManifest(**json.load(f))

def _ensure_dir(d: str): os.makedirs(d, exist_ok=True)
def _get_base_llm(m): return getattr(m, "base_model", m)
def _make_bnb(load4, load8):
    if not (load4 or load8): return None
    return BitsAndBytesConfig(load_in_4bit=load4, load_in_8bit=load8,
                              bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.bfloat16,
                              bnb_4bit_use_double_quant=True)

def save_processor(proc, out_dir: str):
    if proc is None: return
    _ensure_dir(out_dir); proc.save_pretrained(out_dir)

def _sanitize_peft_config(peft_model: PeftModel):
    for name, pc in peft_model.peft_config.items():
        # Convert ListConfig/DictConfig → list/dict
        if hasattr(pc, "target_modules") and isinstance(pc.target_modules, ListConfig):
            pc.target_modules = list(pc.target_modules)
        if hasattr(pc, "modules_to_save") and isinstance(pc.modules_to_save, ListConfig):
            pc.modules_to_save = list(pc.modules_to_save)
        # Some users store dicts under peft config fields:
        if hasattr(pc, "lora_alpha") and isinstance(pc.lora_alpha, (DictConfig, ListConfig)):
            pc.lora_alpha = OmegaConf.to_container(pc.lora_alpha, resolve=True)




def save_checkpoint_adapters(vlm, out_dir: str, base_model_id: str, *,
                             processor=None, llm_dtype="bfloat16",
                             load_in_4bit=True, load_in_8bit=False,
                             attn_implementation=None, notes=None):
    _ensure_dir(out_dir)
    save_processor(processor or getattr(vlm.pipeline, "processor", None),
                   os.path.join(out_dir, "processor"))
    llm = vlm.pipeline.llm
    if not isinstance(llm, PeftModel):
        raise RuntimeError("Model is not PEFT-wrapped; no adapters to save.")
    adapter_dir = os.path.join(out_dir, "adapter")
    _ensure_dir(adapter_dir); llm.save_pretrained(adapter_dir, save_embedding_layers=False)
    mani = VLMManifest("adapters", base_model_id, llm_dtype,
                       load_in_4bit, load_in_8bit, attn_implementation, notes)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f: f.write(mani.to_json())

@torch.no_grad()
def save_checkpoint_merged(vlm, out_dir: str, *, processor=None,
                           cast_to: torch.dtype = torch.bfloat16, notes=None):
    _ensure_dir(out_dir)
    save_processor(processor or getattr(vlm.pipeline, "processor", None),
                   os.path.join(out_dir, "processor"))
    llm = vlm.pipeline.llm
    merged = llm.merge_and_unload() if isinstance(llm, PeftModel) else llm
    for p in merged.parameters():
        if p.dtype != cast_to: p.data = p.data.to(cast_to)
    base_dir = os.path.join(out_dir, "base"); _ensure_dir(base_dir)
    merged.save_pretrained(base_dir, safe_serialization=True)
    mani = VLMManifest("merged", "__local__", str(cast_to).replace("torch.",""))
    with open(os.path.join(out_dir, "manifest.json"), "w") as f: f.write(mani.to_json())

def load_and_cast_state_dict(ckpt_dir, cast_to=torch.float16):
    """
    Load a state_dict from a checkpoint directory, casting all tensors to the specified dtype.
    Works with both safetensors and standard PyTorch .bin files.
    """
    sd = {}
    files = [f for f in os.listdir(ckpt_dir) if f.endswith(".safetensors")]
    for fn in files:
        sd.update(load_file(os.path.join(ckpt_dir, fn)))

    for k, v in list(sd.items()):
        if k.endswith(".weight") and v.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            sd[k] = v.to(cast_to)

    return sd

def _load_raw_state_dict(ckpt_dir: str) -> dict:
    """
    Load the raw tensor dict written by HF (safetensors sharded or single .bin).
    Only used for verification; model weights are loaded by HF already.
    """
    p = Path(ckpt_dir)
    # safetensors (sharded or single)
    idx_file = p / "model.safetensors.index.json"
    if idx_file.exists() and safe_torch is not None:
        index = json.loads(idx_file.read_text())
        sd = {}
        # Iterate shard files listed in the index
        for shard in sorted(set(index["weight_map"].values())):
            shard_path = p / shard
            sd.update(safe_torch.load_file(str(shard_path), device="cpu"))
        return sd

    # single-file safetensors
    if (p / "model.safetensors").exists() and safe_torch is not None:
        return safe_torch.load_file(str(p / "model.safetensors"), device="cpu")
    

    # legacy single-file .bin
    bin_path = p / "pytorch_model.bin"
    if bin_path.exists():
        return torch.load(str(bin_path), map_location="cpu")

    # nothing found
    return {}

def load_checkpoint_into_pipeline(pipeline, ckpt_dir: str, device_map=None):
    mani = VLMManifest.from_path(ckpt_dir)
    proc_dir = os.path.join(ckpt_dir, "processor")
    if not os.path.isdir(proc_dir):
        proc_dir = ckpt_dir
    pipeline.processor = AutoProcessor.from_pretrained(proc_dir, trust_remote_code=True)
    pipeline.tokenizer = pipeline.processor.tokenizer
    if pipeline.tokenizer.pad_token is None:
        pipeline.tokenizer.pad_token = pipeline.tokenizer.eos_token


    mani.base_model_id = mani.base_model_id.replace("__local__", "Qwen3/Qwen3-VL-8B-Instruct")
    if "qwen3" in mani.base_model_id.lower() and "a3b" in mani.base_model_id.lower():
        CLSNAME = Qwen3VLMoeForConditionalGeneration
    elif "qwen3" in mani.base_model_id.lower():
        CLSNAME = Qwen3VLForConditionalGeneration
    elif "qwen2.5" in mani.base_model_id.lower():
        CLSNAME = Qwen2_5_VLForConditionalGeneration
    else:
        raise ValueError(f"Model Card {mani.base_model_id} is not supported!")
    ic(mani.format)
    if mani.format == "merged":
        base_dir = os.path.join(ckpt_dir, "base")
        if not os.path.isdir(base_dir):
            base_dir = ckpt_dir  # backward compatibility
        pipeline.llm = CLSNAME.from_pretrained(
            base_dir, trust_remote_code=True,
            dtype=getattr(torch, mani.llm_dtype, torch.bfloat16),
            device_map=device_map,
        )
        return _get_base_llm(pipeline.llm)

    assert mani.format == "adapters", f"Unknown format {mani.format}"
    bnb = _make_bnb(mani.load_in_4bit, mani.load_in_8bit)
    base = CLSNAME.from_pretrained(
        mani.base_model_id, trust_remote_code=True,
        dtype=getattr(torch, mani.llm_dtype, torch.bfloat16),
        device_map=device_map, quantization_config=bnb,
        attn_implementation=mani.attn_implementation,
    )
    adapter_dir = os.path.join(ckpt_dir, "adapter")
    if not os.path.isdir(adapter_dir):
        raise RuntimeError(f"Adapters not found at {adapter_dir}")
    llm = PeftModel.from_pretrained(base, adapter_dir)
    pipeline.attach_llm(llm)
    return _get_base_llm(pipeline.llm)


def load_hf_trainer_checkpoint_into_pipeline(
    pipeline,
    ckpt_dir: str,
    *,
    base_model_id: str,
    device_map=None,
    llm_dtype: str = "bfloat16",
    attn_implementation: Optional[str] = None,
):
    """
    Load an HF Trainer checkpoint directory (checkpoint-xxxx) into pipeline.llm.
    This assumes the checkpoint folder contains a full model saved by save_pretrained/save_model.
    """
    # processor/tokenizer
    try:
        pipeline.processor = AutoProcessor.from_pretrained(ckpt_dir, trust_remote_code=True)
        pipeline.tokenizer = pipeline.processor.tokenizer
    except Exception:
        # ok: some trainer runs might not save processor; pipeline can keep its existing one
        pass

    if getattr(pipeline, "tokenizer", None) is not None and pipeline.tokenizer.pad_token is None:
        pipeline.tokenizer.pad_token = pipeline.tokenizer.eos_token

    # pick class from base_model_id
    if "qwen3" in base_model_id.lower() and "a3b" in base_model_id.lower():
        CLSNAME = Qwen3VLMoeForConditionalGeneration
    elif "qwen3" in base_model_id.lower():
        CLSNAME = Qwen3VLForConditionalGeneration
    elif "qwen2.5" in base_model_id.lower():
        CLSNAME = Qwen2_5_VLForConditionalGeneration
    else:
        raise ValueError(f"Model Card {base_model_id} is not supported!")
    
    # Load raw checkpoint tensors and check whether it's wrapper-prefixed
    sd = _load_raw_state_dict(ckpt_dir)
    has_wrapped = any(k.startswith("pipeline.llm.") for k in sd.keys())

    if has_wrapped:
        # Strip 'pipeline.llm.' so it matches Qwen keys
        prefix = "pipeline.llm."
        llm_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        vocab_ckpt = llm_sd["model.language_model.embed_tokens.weight"].shape[0]

        # 1) Build model from base_model_id (config + init weights)
        cfg = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
        llm = CLSNAME(cfg)

        if hasattr(llm, "resize_token_embeddings"):
            llm.resize_token_embeddings(vocab_ckpt)

        # 2) Load the stripped weights
        missing, unexpected = llm.load_state_dict(llm_sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f"load_state_dict mismatch. missing={missing[:20]} unexpected={unexpected[:20]}"
            )
        # 3) Move / dispatch as requested
        if device_map is not None:
            # Let HF dispatch using from_pretrained? Not possible w/ state_dict in this version.
            # Minimal option: move to cuda or keep CPU depending on your usage.
            pass

        llm = llm.to(dtype=getattr(torch, llm_dtype, torch.bfloat16))
    else:
        # Pure Qwen checkpoint folder
        llm = CLSNAME.from_pretrained(
            ckpt_dir,
            trust_remote_code=True,
            dtype=getattr(torch, llm_dtype, torch.bfloat16),
            device_map=device_map,
            attn_implementation=attn_implementation,
        )


    pipeline.attach_llm(llm)
    return _get_base_llm(pipeline.llm)
