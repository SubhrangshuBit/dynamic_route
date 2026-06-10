# coding=utf-8
import json
import os
import tempfile
from collections import defaultdict

import torch
from lib.model import load_model
from lib.dataset import RadiologyDataset
from lib.trainer import MRIVideoDataset
from utils.io import get_assistant_marker_variants, mask_labels_for_assistant, seed_everything

HOOK_TARGETS = {
    "visual_blocks": lambda m: m.model.visual.blocks,
    "lang_layers": lambda m: m.model.language_model.layers,
}


_SCALAR_SIGNALS = {"visual_gradients", "lang_gradients"}


def _fim(g: torch.Tensor) -> torch.Tensor:
    """Diagonal Fisher Information: E[g²] per hidden dim → (H_dim,)."""
    return (g**2).flatten(0, -2).mean(dim=0)


def _grad_vec(g: torch.Tensor) -> torch.Tensor:
    """
    Per-layer flattened gradient direction: mean of g over batch/token positions
    → (H_dim,).

    This collapses the (B, T, H) gradient into a single fixed-length vector per
    layer (comparable across samples with different sequence lengths), which is
    accumulated per class so the disease-vs-Normal cosine similarity can be
    computed afterwards.
    """
    return g.flatten(0, -2).mean(dim=0)


def _cosine_vs_normal(grad_vec: dict) -> dict:
    """
    Per-layer cosine similarity between each disease's mean gradient vector and
    the Normal-class mean gradient vector for the same layer.

    Args:
        grad_vec: {disease: {layer_idx: Tensor(H_dim,)}} class-mean gradients.

    Returns:
        {disease: {layer_idx: float}}.  Normal vs itself is 1.0; layers with no
        Normal reference are skipped.  cos → +1 means the disease gradient aligns
        with Normal (entangled / non-discriminative), cos → −1 means it opposes
        Normal (conflicting), and cos ≈ 0 means orthogonal.
    """
    normal = grad_vec.get("Normal", {})
    out: dict = {}
    for disease, layers in grad_vec.items():
        out[disease] = {}
        for li, vec in layers.items():
            ref = normal.get(li)
            if ref is None:
                continue
            out[disease][li] = float(torch.nn.functional.cosine_similarity(vec.flatten(), ref.flatten(), dim=0))
    return out


def _best_grad(grad_output, grad_input) -> torch.Tensor | None:
    g_out = grad_output[0].detach().float() if (grad_output and grad_output[0] is not None) else None
    g_in = grad_input[0].detach().float() if (grad_input and grad_input[0] is not None) else None
    if g_out is not None and (g_in is None or g_out.dim() >= g_in.dim()):
        return g_out
    return g_in


def _get_lang_layer_types(model) -> tuple[list[int], list[int]]:
    """Return (full_attn_indices, linear_attn_indices) by inspecting each layer."""
    full, linear = [], []
    for i, layer in enumerate(HOOK_TARGETS["lang_layers"](model)):
        if hasattr(layer, "self_attn"):
            full.append(i)
        elif hasattr(layer, "linear_attn"):
            linear.append(i)
    return full, linear


def _register_hooks(model) -> tuple[list, dict, list[int], list[int]]:
    full_attn_indices, linear_attn_indices = _get_lang_layer_types(model)
    print(f"[attr] Full-attention lang layers   ({len(full_attn_indices)}): {full_attn_indices}")
    print(f"[attr] Linear-attention lang layers ({len(linear_attn_indices)}): {linear_attn_indices}")

    storage: dict[str, dict] = {
        "visual_gradients": {},
        "visual_fim": {},
        "visual_grad_vec": {},
        "lang_gradients": {},
        "lang_fim": {},
        "lang_grad_vec": {},
    }
    hooks: list = []

    for i, block in enumerate(HOOK_TARGETS["visual_blocks"](model)):

        def _vis_bwd(idx: int):
            def hook(module, grad_input, grad_output):
                g = _best_grad(grad_output, grad_input)
                if g is not None:
                    storage["visual_gradients"][idx] = g.norm(dim=-1).mean().item()
                    if g.dim() >= 2:
                        storage["visual_fim"][idx] = _fim(g).cpu()
                        storage["visual_grad_vec"][idx] = _grad_vec(g).cpu()

            return hook

        hooks.append(block.register_full_backward_hook(_vis_bwd(i)))

    for i, layer in enumerate(HOOK_TARGETS["lang_layers"](model)):

        def _lang_bwd(idx: int):
            def hook(module, grad_input, grad_output):
                g = _best_grad(grad_output, grad_input)
                if g is not None:
                    storage["lang_gradients"][idx] = g.norm(dim=-1).mean().item()
                    if g.dim() >= 2:
                        storage["lang_fim"][idx] = _fim(g).cpu()
                        storage["lang_grad_vec"][idx] = _grad_vec(g).cpu()

            return hook

        hooks.append(layer.register_full_backward_hook(_lang_bwd(i)))

    return hooks, storage, full_attn_indices, linear_attn_indices


def _remove_hooks(hooks: list) -> None:
    for h in hooks:
        h.remove()


def _run_sample(model, batch: dict, storage: dict) -> bool:
    for key in storage:
        storage[key].clear()

    device = next(model.parameters()).device
    _extra_keys = {"raw_texts", "answer_label", "path_label", "question_type", "question_type_id", "_temp_dir"}
    model_inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items() if k not in _extra_keys
    }

    try:
        model.zero_grad()
        outputs = model(**model_inputs)
        if outputs.loss is None:
            return False
        outputs.loss.backward()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("[attr] OOM — skipping sample")
        return False
    except Exception as e:
        print(f"[attr] ERROR during forward/backward: {e}")
        return False
    finally:
        torch.cuda.empty_cache()

    return True


def _build_batch(example: dict, config: dict, processor, tmpdir: str) -> dict | None:
    if example is None:
        return None

    texts = [example["text"]]
    video_paths = []
    for j, data in enumerate(example["videos_bytes"]):
        path = os.path.join(tmpdir, f"vol{j}.mp4")
        with open(path, "wb") as f:
            f.write(data)
        video_paths.append(path)

    if not video_paths:
        return None

    try:
        batch = processor(
            text=texts,
            videos=[video_paths],
            video_metadata=[example["video_metadata"]],
            truncation=True,
            max_length=config.get("train_max_len", 2048),
            return_tensors="pt",
            do_sample_frames=False,
        )
    except Exception as e:
        print(f"[attr] Processor error: {e}")
        return None

    pad_token_id = processor.tokenizer.pad_token_id
    marker_variants = get_assistant_marker_variants(processor.tokenizer)
    mask_labels_for_assistant(batch, texts, pad_token_id, marker_variants)
    batch["answer_label"] = [example["answer_label"]]
    batch["path_label"] = [example.get("path_label", "")]
    return batch


def compute_attributions(
    json_path: str,
    config: dict,
    out_dir: str = "dataset/attributions",
) -> dict:
    """
    Compute per-disease, per-layer gradient norm and diagonal FIM statistics.

    Returns:
        {
          "visual_gradients":     {disease: {block_idx: float}},   # mean grad norm
          "visual_fim":            {disease: {block_idx: Tensor(H_dim,)}},
          "visual_grad_cosine":   {disease: {block_idx: float}},   # cos(disease, Normal)
          "lang_gradients":       {disease: {layer_idx: float}},
          "lang_fim":              {disease: {layer_idx: Tensor(H_dim,)}},
          "lang_grad_cosine":     {disease: {layer_idx: float}},
          "full_attn_indices":     list[int],
          "linear_attn_indices":   list[int],
        }

    The *_grad_cosine entries give, per layer, the cosine similarity between the
    disease-class mean gradient and the Normal-class mean gradient (see
    _cosine_vs_normal); they are consumed alongside the gradient norms by the
    "top-grads" layer selector to favour less-conflicting layers/params.
    """
    eager_config = {**config, "attn_implementation": "eager", "use_lora": False}
    model, processor = load_model(eager_config)
    # load_model honours config["device_map"] (null for DDP training), so the
    # model comes back on CPU here. Attribution runs single-process, so place it
    # on GPU explicitly — the Qwen vision tower needs CUDA tensors.
    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)

    hooks, storage, full_attn_indices, linear_attn_indices = _register_hooks(model)

    raw_dataset = RadiologyDataset(json_path)
    video_dataset = MRIVideoDataset(raw_dataset, config, processor)

    with open(json_path) as f:
        raw_records: list[dict] = json.load(f)
    id_to_disease: dict[str, str] = {
        r.get("ID", r.get("NACCID", "")): r.get("disease", "unknown") for r in raw_records
    }

    acc: dict[str, dict] = {k: defaultdict(lambda: defaultdict(list)) for k in storage}

    for idx in range(len(video_dataset)):
        example = video_dataset[idx]
        if example is None:
            continue

        sample_id = example.get("id", "")
        disease = id_to_disease.get(sample_id, "unknown")

        with tempfile.TemporaryDirectory() as tmpdir:
            batch = _build_batch(example, config, processor, tmpdir)
            if batch is None:
                continue
            ok = _run_sample(model, batch, storage)

        if not ok:
            continue

        for key in storage:
            for li, v in storage[key].items():
                acc[key][disease][li].append(v)

        print(
            f"[attr] {idx+1}/{len(video_dataset)}"
            f"  id={sample_id}  disease={disease}"
            f"  vis_grad={len(storage['visual_gradients'])}"
            f"  lang_grad={len(storage['lang_gradients'])}"
        )

    _remove_hooks(hooks)

    def _avg_scalars(signal_acc):
        return {
            disease: {li: float(sum(vals) / len(vals)) for li, vals in ld.items()}
            for disease, ld in signal_acc.items()
        }

    def _avg_tensors(signal_acc):
        return {
            disease: {li: torch.stack(vecs).mean(dim=0) for li, vecs in ld.items()}
            for disease, ld in signal_acc.items()
        }

    results: dict = {
        key: (_avg_scalars if key in _SCALAR_SIGNALS else _avg_tensors)(signal_acc) for key, signal_acc in acc.items()
    }

    # Per-layer disease-vs-Normal gradient cosine similarity, computed from the
    # class-mean gradient vectors.  Stored alongside the gradient norms and used
    # by the "top-grads" selector; the bulky intermediate per-class mean vectors
    # are then dropped to keep attr_results.pt small.
    results["visual_grad_cosine"] = _cosine_vs_normal(results["visual_grad_vec"])
    results["lang_grad_cosine"] = _cosine_vs_normal(results["lang_grad_vec"])
    del results["visual_grad_vec"], results["lang_grad_vec"]

    results["full_attn_indices"] = full_attn_indices
    results["linear_attn_indices"] = linear_attn_indices

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "attr_results.pt")
    torch.save(results, out_path)
    print(f"[attr] Saved → {out_path}")

    return results


if __name__ == "__main__":
    import yaml, sys

    config_path = sys.argv[1] if len(sys.argv) > 1 else "train_config.yml"
    json_path = sys.argv[2] if len(sys.argv) > 2 else "dataset/naccqa/NACC_ATTR_DATA.json"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "dataset/attributions"

    with open(config_path) as f:
        config = yaml.safe_load(f)

    seed_everything(config.get("seed", 42))
    compute_attributions(json_path=json_path, config=config, out_dir=out_dir)
