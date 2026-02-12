import os, json, torch
from safetensors.torch import safe_open, save_file
from transformers import AutoConfig

def repair_shard(in_path, out_path, cast_to=torch.float16):
    new_tensors = {}
    with safe_open(in_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k in keys:
            t = f.get_tensor(k)
            # Only parameters named *.weight should ever be quantized;
            # anything non-float there will break bnb 4bit.
            if k.endswith(".weight") and t.dtype not in (torch.float16, torch.float32, torch.bfloat16):
                t = t.to(cast_to)
            new_tensors[k] = t
    save_file(new_tensors, out_path)

def repair_folder(src_dir, dst_dir, cast_to=torch.float16):
    os.makedirs(dst_dir, exist_ok=True)
    for fn in os.listdir(src_dir):
        if fn.endswith(".safetensors"):
            repair_shard(os.path.join(src_dir, fn),
                         os.path.join(dst_dir, fn), cast_to)
        else:
            # copy config/tokenizer/etc.
            src = os.path.join(src_dir, fn)
            dst = os.path.join(dst_dir, fn)
            if os.path.isfile(src):
                with open(src, "rb") as r, open(dst, "wb") as w:
                    w.write(r.read())

def repair_config(src_dir, BASE_LLM_ID):
    # Just copy everything except model files
    cfg_path = os.path.join(src_dir, "config.json")
    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    # Ensure custom model type and add Auto classes mapping so AutoConfig/AutoModel can load your code
    cfg.setdefault("model_type", "vlm")
    cfg.setdefault("auto_map", {})
    # Update these import paths to match your project structure:
    cfg["auto_map"]["AutoConfig"] = "models.modeling_cls.VLMConfig"
    cfg["auto_map"]["AutoModelForCausalLM"] = "models.modeling_cls.VLMForCausalLM"

    # Provide sub-configs expected by your VLMConfig
    # 1) text/LLM config from the base LLM you used
    text_cfg = AutoConfig.from_pretrained(BASE_LLM_ID, trust_remote_code=True).to_dict()
    cfg["text_config"] = cfg.get("text_config", text_cfg)

    # 2) vision config – minimal placeholder is fine if your code doesn't read fields at load
    #    If you have a real vision Config class, serialize it instead.
    cfg["vision_config"] = cfg.get("vision_config", {
        "model_type": "custom_vision",
        "note": "placeholder; actual vision module is constructed by the pipeline at runtime"
    })

    # (Optional) record vocab size if you rely on it
    cfg.setdefault("vocab_size", cfg.get("vocab_size", None))

    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print("Rewrote", cfg_path)

if __name__ == "__main__":
    import sys
    # src, dst = sys.argv[1], sys.argv[2]
    src = "/projectnb/ivc-ml/dlteif/neurovlm/checkpoints/BMC_oneMRIpermodality/Qwen2_5_VL_32B_Instruct_16slices_bf16_4bit_merger_mlp_lora/checkpoint-8000"
    dst = "/projectnb/ivc-ml/dlteif/neurovlm/checkpoints/BMC_oneMRIpermodality/Qwen2_5_VL_32B_Instruct_16slices_bf16_4bit_merger_mlp_lora/checkpoint-8000-repaired"
    # repair_folder(src, dst, cast_to=torch.float16)

    repair_config(src, BASE_LLM_ID="Qwen/Qwen2.5-VL-32B-Instruct")