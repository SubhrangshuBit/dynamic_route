# coding=utf-8
"""
Step 6 — Gradient attribution engine.

For each eval sample × QA pair:
  a. Forward pass through base Qwen3.5-4B (sdpa attention, float32, no LoRA)
  b. Identify the disease-relevant answer logit (token for Yes/No/A/B/etc.)
  c. Backward pass: compute dlogit/dfeature at each vision encoder block
  d. For each block L and each spatial patch P: score(L,P) = ‖grad_{L,P}‖₂
  e. Save the raw (n_layers, T, H_p, W_p) gradient norm map per sample.
     ROI aggregation over brain regions is done separately in step 7.

Output per sample:
    results/attribution/gradmaps/{NACCID}_gradmaps.npz
      keys:
        grad_maps        : (n_layers, T, H_p, W_p) float32 gradient norms
        parc_frame_start : int  — first frame index corresponding to the
                                   parcellation input volume in the T dimension
        parc_n_frames    : int  — number of frames from that volume
        n_layers         : int
        H_p, W_p         : int  — patch grid dimensions

Key technical decisions:
  - attn_implementation="sdpa"  (flash_attention_2 does not support autograd)
  - torch_dtype=float32          (gradient numerics more stable than bfloat16)
  - register_forward_hook + retain_grad() on each visual.blocks[i] output
  - One sample at a time to stay within 48GB GPU memory budget
  - HuggingFace processor API: videos passed as file paths with video_metadata,
    do_sample_frames=False — mirrors lib/trainer.py collate_fn
"""

import gc
import json
import os
import sys
import tempfile
import warnings

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _ROOT)

from lib.dataset import aggregate_images
from lib.prompts import SYSTEM_PROMPT_QA, prompts_list
from utils.video import images_to_video, load_video_with_metadata, select_slices

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_for_gradient(
    model_id: str = "Qwen/Qwen3.5-4B",
    device: str = "cuda",
) -> tuple:
    """
    Load the base Qwen3.5-4B model configured for gradient computation.

    Changes from lib/model.py:
      - attn_implementation="sdpa"  (not flash_attention_2)
      - torch_dtype=torch.float32   (stable gradients)
      - No LoRA, no DeepSpeed
      - Gradient checkpointing disabled on vision blocks
    """
    print(f"[step6] Loading {model_id} with sdpa attention for gradient analysis...")
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        attn_implementation="sdpa",
        torch_dtype=torch.float32,
        ignore_mismatched_sizes=True,
        device_map=None,
    ).to(device)

    processor = AutoProcessor.from_pretrained(model_id)

    model.eval()

    # Disable gradient checkpointing on the vision encoder
    if hasattr(model, "visual"):
        model.visual.gradient_checkpointing = False
        if hasattr(model.visual, "gradient_checkpointing_disable"):
            model.visual.gradient_checkpointing_disable()

    print(f"[step6] Model loaded on {device}. "
          f"Vision blocks: {len(list(model.model.visual.blocks))}")
    return model, processor


# ---------------------------------------------------------------------------
# Forward hooks
# ---------------------------------------------------------------------------

def register_block_hooks(model) -> tuple[dict, list]:
    """
    Register forward hooks on every vision encoder block.

    Each hook captures the block's output tensor and calls retain_grad() so
    that gradients w.r.t. non-leaf activations are available after backward().

    Returns:
        (layer_outputs, hook_handles):
            layer_outputs: dict populated during forward pass, int -> Tensor
            hook_handles:  list of handles for cleanup
    """
    layer_outputs: dict[int, torch.Tensor] = {}
    hook_handles = []

    def make_hook(idx: int):
        def hook(module, inp, out):
            if isinstance(out, tuple):
                hidden = out[0]
            else:
                hidden = out
            hidden.retain_grad()
            layer_outputs[idx] = hidden
        return hook

    for i, block in enumerate(model.model.visual.blocks):
        handle = block.register_forward_hook(make_hook(i))
        hook_handles.append(handle)

    return layer_outputs, hook_handles


def remove_hooks(hook_handles: list) -> None:
    for h in hook_handles:
        h.remove()


# ---------------------------------------------------------------------------
# Video building
# ---------------------------------------------------------------------------

def _build_videos_for_sample(
    record: dict,
    processor,
    img_size: int = 128,
    num_slice: int = 32,
    temporal_merge_size: int = 2,
    video_folder: str = "/tmp/gradient_videos",
) -> tuple[list, list[str], list[dict]]:
    """
    Build video files from NIfTI paths for one sample.

    Videos are embedded in content as video_url items (the format Qwen's
    apply_chat_template supports). The processor is called with
    do_sample_frames=False to use all frames written to disk.

    Returns:
        (content_items, video_paths, volume_info, video_metadata):
            content_items:  list of {"type":...} dicts for the multimodal prompt
            video_paths:    list of .mp4 paths in the same order as content videos
            volume_info:    list of {"path": str, "modality": str} matching
                            video_paths order — used by step 7 to identify
                            which frames belong to which NIfTI volume
            video_metadata: list of metadata dicts from load_video_with_metadata
    """
    modality_map: dict[str, str] = record.get("modality_map", {})

    # Only load the volume selected for parcellation (set by step 1)
    parc_path = record.get("parcellation_input", {}).get("path", "")
    if parc_path and os.path.exists(parc_path):
        image_paths: list[str] = [parc_path]
    else:
        image_paths = []

    mod_to_pil_lists: dict[str, list[list]] = {}
    mod_to_paths: dict[str, list[str]] = {}
    for path in image_paths:
        if not os.path.exists(path):
            continue
        modality = modality_map.get(path, "UNKNOWN")
        pils = aggregate_images([path])
        if pils:
            mod_to_pil_lists.setdefault(modality, []).append(pils)
            mod_to_paths.setdefault(modality, []).append(path)

    if not mod_to_pil_lists:
        return [], [], [], []  # content_items, video_paths, volume_info, video_metadata

    sample_proxy = {"full_modality_images": mod_to_pil_lists}
    modality_keys, volumes_per_modality = select_slices(
        sample=sample_proxy, num_slice=num_slice
    )

    content_items = []
    video_paths: list[str] = []
    volume_info: list[dict] = []
    video_metadata: list[dict] = []

    mods_str = ", ".join(modality_keys)
    content_items.append({
        "type": "text",
        "text": (
            f"{_get_clinical_context(record)}\n"
            f"MRI Study:\nImaging sequences: {mods_str}.\n"
        ),
    })

    os.makedirs(video_folder, exist_ok=True)

    for modality_name, volumes in zip(modality_keys, volumes_per_modality):
        content_items.append({"type": "text", "text": f"\nSequence: {modality_name}\n"})
        paths_for_mod = mod_to_paths.get(modality_name, [])
        for vol_idx, volume_slices in enumerate(volumes):
            if not volume_slices:
                continue
            content_items.append({
                "type": "text",
                "text": f"\nVolume {vol_idx + 1} ({modality_name}):\n",
            })
            video_file = images_to_video(
                images=volume_slices,
                image_size=img_size,
                temporal_merge_size=temporal_merge_size,
                modality_key=modality_name,
                video_folder=os.path.join(video_folder, record.get("NACCID", "tmp")),
                fps=1,
            )
            if video_file:
                vol_path = paths_for_mod[vol_idx] if vol_idx < len(paths_for_mod) else ""
                volume_info.append({"path": vol_path, "modality": modality_name})
                video_paths.append(video_file)
                video_metadata.append(load_video_with_metadata(video_file))
                content_items.append({"type": "video"})

    return content_items, video_paths, volume_info, video_metadata


def _get_clinical_context(record: dict) -> str:
    for turn in record.get("conversations", []):
        if turn.get("from") == "human":
            return turn.get("value", "").strip()
    return ""


# ---------------------------------------------------------------------------
# Gradient attribution for one sample × one QA
# ---------------------------------------------------------------------------

def compute_attribution_for_qa(
    model,
    processor,
    record: dict,
    qa: dict,
    content_items_base: list,
    video_paths: list[str],
    volume_info: list[dict],
    video_metadata: list[dict],
    layer_outputs: dict,
    device: str = "cuda",
) -> dict | None:
    """
    Run forward+backward for one QA pair and return raw gradient norm maps.

    Mirrors lib/trainer.py collate_fn: content uses {"type": "video"} placeholders
    and videos/video_metadata are passed explicitly to the processor with
    do_sample_frames=False to use all frames written to disk without re-sampling.

    Returns:
        Dict with:
            grad_maps        : (n_layers, T, H_p, W_p) float32 numpy array
            parc_frame_start : int — frame index where parcellation volume starts
            parc_n_frames    : int — number of frames from parcellation volume
            n_layers         : int
            H_p, W_p         : int
        or None on failure.
    """
    naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
    question = qa.get("Question", "")
    answer = qa.get("Answer", qa.get("Answer Text", ""))
    q_type = qa.get("Question Type", "")

    system_prompt = SYSTEM_PROMPT_QA
    if q_type in prompts_list:
        system_prompt = SYSTEM_PROMPT_QA + "\n\n" + prompts_list[q_type]

    if not video_paths:
        print(f"[step6] WARNING: No videos for {naccid}, skipping.")
        return None

    # Append question to the base content built in _build_videos_for_sample
    content_items = content_items_base + [
        {"type": "text", "text": f"\nQuestion: {question}\n"}
    ]

    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content_items},
    ]

    try:
        text_input = processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Mirrors lib/trainer.py collate_fn: videos passed as a list of path lists
        # alongside video_metadata; do_sample_frames=False preserves all frames.
        inputs = processor(
            text=text_input,
            videos=[video_paths],
            video_metadata=[video_metadata],
            truncation=False,
            do_sample_frames=False,
            return_tensors="pt",
        )
    except Exception as e:
        print(f"[step6] WARNING: Processor error for {naccid}: {e}")
        return None

    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items()}

    answer_str = str(answer).strip()
    token_ids = processor.tokenizer.encode(answer_str, add_special_tokens=False)
    if not token_ids:
        print(f"[step6] WARNING: Cannot tokenize answer '{answer_str}' for {naccid}")
        return None
    answer_token_id = token_ids[0]

    model.zero_grad()
    for k in list(layer_outputs.keys()):
        del layer_outputs[k]

    try:
        with torch.enable_grad():
            outputs = model(**inputs)
    except Exception as e:
        print(f"[step6] ERROR: Forward pass failed for {naccid}: {e}")
        return None

    logits = outputs.logits
    target_logit = logits[0, -1, answer_token_id]
    pred_token_id = int(logits[0, -1].argmax().item())
    pred_answer = processor.tokenizer.decode([pred_token_id], skip_special_tokens=True)
    print(f"[step6]   answer='{answer_str}', predicted='{pred_answer}'")

    try:
        target_logit.backward()
    except Exception as e:
        print(f"[step6] ERROR: Backward pass failed for {naccid}: {e}")
        return None

    n_blocks = len(model.model.visual.blocks)

    # Identify which frames in the flattened token sequence belong to the
    # parcellation input volume using video_grid_thw from the processor output.
    # video_grid_thw[i] = (T_i, H_p_i, W_p_i) for video i in token space.
    parc_input_path = record.get("parcellation_input", {}).get("path", "")
    parc_frame_start = 0
    parc_n_frames = 0

    if "video_grid_thw" in inputs and len(volume_info) > 0:
        thw = inputs["video_grid_thw"].cpu()  # (n_videos, 3)
        cum = 0
        for vi, vol in enumerate(volume_info):
            t_i = int(thw[vi, 0].item()) if vi < len(thw) else 0
            if vol["path"] == parc_input_path:
                parc_frame_start = cum
                parc_n_frames = t_i
                break
            cum += t_i

    # Build raw gradient maps: (n_layers, T, H_p, W_p)
    H_p = W_p = 8
    tokens_per_frame = H_p * W_p

    # Infer T from the last layer that has gradients
    total_tokens = None
    for L in range(n_blocks - 1, -1, -1):
        if L in layer_outputs and layer_outputs[L].grad is not None:
            total_tokens = layer_outputs[L].grad.shape[0]
            break

    if total_tokens is None:
        print(f"[step6] WARNING: No gradients captured for {naccid}")
        return None

    T_inferred = total_tokens // tokens_per_frame
    if T_inferred * tokens_per_frame != total_tokens:
        # Fallback to 4×4 patch grid
        H_p = W_p = 4
        tokens_per_frame = H_p * W_p
        T_inferred = total_tokens // tokens_per_frame

    grad_maps = np.zeros((n_blocks, T_inferred, H_p, W_p), dtype=np.float32)

    for L in range(n_blocks):
        if L not in layer_outputs:
            continue
        hidden = layer_outputs[L]
        if hidden.grad is None:
            continue
        grad = hidden.grad
        grad_norms = grad.norm(dim=-1).float().detach().cpu().numpy()
        n_tok = min(T_inferred * tokens_per_frame, len(grad_norms))
        T_use = n_tok // tokens_per_frame
        grad_maps[L, :T_use] = grad_norms[:T_use * tokens_per_frame].reshape(T_use, H_p, W_p)

    del outputs, logits, target_logit
    for k in list(layer_outputs.keys()):
        del layer_outputs[k]

    return {
        "naccid": naccid,
        "disease": record.get("disease", ""),
        "question": question,
        "answer": answer_str,
        "predicted_answer": pred_answer,
        "grad_maps": grad_maps,
        "parc_frame_start": parc_frame_start,
        "parc_n_frames": parc_n_frames,
        "n_layers": n_blocks,
        "H_p": H_p,
        "W_p": W_p,
    }


# ---------------------------------------------------------------------------
# Per-sample loop
# ---------------------------------------------------------------------------

def compute_attribution_for_sample(
    model,
    processor,
    record: dict,
    gradmaps_dir: str = "results/attribution/gradmaps",
    device: str = "cuda",
    img_size: int = 128,
    num_slice: int = 32,
    temporal_merge_size: int = 2,
) -> dict | None:
    """
    Run attribution for all QAs in one sample, average grad_maps across QAs,
    and save to {gradmaps_dir}/{NACCID}_gradmaps.npz.
    """
    naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
    qas = record.get("QAs", [])
    if not qas:
        print(f"[step6] WARNING: No QAs for {naccid}, skipping.")
        return None

    layer_outputs, hook_handles = register_block_hooks(model)

    all_qa_results = []
    with tempfile.TemporaryDirectory(prefix=f"grad_{naccid}_") as video_folder:
        # Build videos once; all QAs share the same video files
        content_items_base, video_paths, volume_info, video_metadata = \
            _build_videos_for_sample(
                record=record,
                processor=processor,
                img_size=img_size,
                num_slice=num_slice,
                temporal_merge_size=temporal_merge_size,
                video_folder=video_folder,
            )

        if not volume_info:
            print(f"[step6] WARNING: No videos built for {naccid}, skipping.")
            remove_hooks(hook_handles)
            return None

        for qa in qas:
            result = compute_attribution_for_qa(
                model=model,
                processor=processor,
                record=record,
                qa=qa,
                content_items_base=content_items_base,
                video_paths=video_paths,
                volume_info=volume_info,
                video_metadata=video_metadata,
                layer_outputs=layer_outputs,
                device=device,
            )
            if result is not None:
                all_qa_results.append(result)
            model.zero_grad()
            for k in list(layer_outputs.keys()):
                del layer_outputs[k]

    remove_hooks(hook_handles)

    if not all_qa_results:
        return None

    # Average grad_maps across QAs
    ref = all_qa_results[0]
    n_layers = ref["n_layers"]
    H_p, W_p = ref["H_p"], ref["W_p"]
    T = ref["grad_maps"].shape[1]

    avg_grad_maps = np.zeros((n_layers, T, H_p, W_p), dtype=np.float32)
    for res in all_qa_results:
        gm = res["grad_maps"]
        T_res = min(T, gm.shape[1])
        avg_grad_maps[:, :T_res] += gm[:, :T_res] / len(all_qa_results)

    os.makedirs(gradmaps_dir, exist_ok=True)
    out_path = os.path.join(gradmaps_dir, f"{naccid}_gradmaps.npz")
    np.savez_compressed(
        out_path,
        grad_maps=avg_grad_maps,
        parc_frame_start=np.int32(ref["parc_frame_start"]),
        parc_n_frames=np.int32(ref["parc_n_frames"]),
        n_layers=np.int32(n_layers),
        H_p=np.int32(H_p),
        W_p=np.int32(W_p),
    )
    print(f"[step6] Saved grad maps: {out_path}  shape={avg_grad_maps.shape}")

    return {
        "naccid": naccid,
        "disease": ref["disease"],
        "gradmaps_path": out_path,
        "parc_frame_start": ref["parc_frame_start"],
        "parc_n_frames": ref["parc_n_frames"],
        "n_layers": n_layers,
    }


# ---------------------------------------------------------------------------
# Full pipeline loop
# ---------------------------------------------------------------------------

def run_gradient_attribution(
    eval_data: list[dict],
    gradmaps_dir: str = "results/attribution/gradmaps",
    model_id: str = "Qwen/Qwen3.5-4B",
    device: str = "cuda",
    img_size: int = 128,
    num_slice: int = 32,
    temporal_merge_size: int = 2,
    skip_existing: bool = True,
) -> list[dict]:
    """
    Run gradient attribution for all eval samples, saving per-sample gradmaps.npz.
    ROI aggregation is done separately in step 7.
    """
    os.makedirs(gradmaps_dir, exist_ok=True)

    model, processor = load_model_for_gradient(model_id=model_id, device=device)

    all_results = []

    for record in eval_data:
        naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
        out_path = os.path.join(gradmaps_dir, f"{naccid}_gradmaps.npz")

        if skip_existing and os.path.exists(out_path):
            print(f"[step6] Skipping (exists): {out_path}")
            all_results.append({"naccid": naccid, "gradmaps_path": out_path})
            continue

        print(f"\n[step6] Processing {naccid} ({record.get('disease', '?')})...")

        result = compute_attribution_for_sample(
            model=model,
            processor=processor,
            record=record,
            gradmaps_dir=gradmaps_dir,
            device=device,
            img_size=img_size,
            num_slice=num_slice,
            temporal_merge_size=temporal_merge_size,
        )

        if result is not None:
            all_results.append(result)
        else:
            print(f"[step6] FAILED for {naccid}")

        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return all_results


if __name__ == "__main__":
    eval_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/naccqa/NACC_ATTR_DATA.json"
    gradmaps_dir = sys.argv[2] if len(sys.argv) > 2 else "results/attribution/gradmaps"
    with open(eval_path) as f:
        eval_data = json.load(f)
    run_gradient_attribution(eval_data, gradmaps_dir=gradmaps_dir)
