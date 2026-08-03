# coding=utf-8
"""CKA analysis of LoRA fine-tuned layers across checkpoints.

Hooks lora_B.default modules (not merged weights) so CKA measures only the
task-specific delta  x·A^T·B^T,  isolating what each disease checkpoint learned.

Usage — pairwise N×N heatmap (recommended):
    Each checkpoint's parent directory name is used as the disease label and
    matched to dataset/naccqa/<disease>/NACC_DATA_val.json.  Each pair (i, j)
    is evaluated on the combined test splits of disease_i and disease_j.

    python attribution/compute_cka.py \\
        --checkpoints \\
            save_folder/checkpoints/ALL_LORA/FrontalAtrophy/checkpoint-300 \\
            save_folder/checkpoints/ALL_LORA/Hemorrhage/checkpoint-300 \\
            save_folder/checkpoints/ALL_LORA/TemporalAtrophy/checkpoint-260 \\
        --dataset-root dataset/naccqa \\
        --n-samples -1 --epochs 1 --device cuda:0 --device2 cuda:1 --output results/cka/

Usage — single pair:
    python attribution/compute_cka.py \\
        --first  save_folder/checkpoints/ALL_LORA/FrontalAtrophy/checkpoint-300 \\
        --second save_folder/checkpoints/ALL_LORA/Hemorrhage/checkpoint-300 \\
        --dataset-json dataset/naccqa/NACC_ATTR_DATA.json \\
        --disease FrontalAtrophy --n-samples 16 --device cuda:0 --device2 cuda:1
"""

import argparse
import json
import math
import os
import random
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoProcessor

warnings.filterwarnings("ignore", message=".*torchcodec.*")
warnings.filterwarnings("ignore", message=".*torchvision.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

from lib.dataset import RadiologyDataset
from lib.prompts import SYSTEM_PROMPT_QA, prompts_list
from lib.trainer import build_video_content
from utils.io import seed_everything

_MODEL_FORWARD_KEYS = frozenset(
    [
        "input_ids",
        "attention_mask",
        "pixel_values_videos",
        "video_grid_thw",
        "pixel_values",
        "image_grid_thw",
        "position_ids",
        "token_type_ids",
        "mm_token_type_ids",
    ]
)
_PEFT_PFX = "base_model.model."


# =============================================================================
# Model loading
# =============================================================================


def load_merged_model(adapter_path, base_model_id, hf_token, device):
    """Load a LoRA PeftModel (unmerged) or the plain base model.

    Returns (model, processor, lora_b_paths).  LoRA weights are NOT merged so
    that lora_B hooks capture only the task-specific delta, not W_0.
    """
    dtype = torch.bfloat16
    if adapter_path is None:
        model = AutoModelForImageTextToText.from_pretrained(
            base_model_id, token=hf_token, torch_dtype=dtype, attn_implementation="flash_attention_2"
        ).to(device)
        processor = AutoProcessor.from_pretrained(base_model_id, token=hf_token)
        model.eval()
        return model, processor, []

    adapter_path = os.path.abspath(adapter_path)
    with open(os.path.join(adapter_path, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    base_id = cfg.get("base_model_name_or_path", base_model_id)
    print(f"[CKA] Loading LoRA from {adapter_path}  (base: {base_id})")

    from peft import PeftModel

    base = AutoModelForImageTextToText.from_pretrained(
        base_id, token=hf_token, torch_dtype=dtype, attn_implementation="flash_attention_2"
    )
    model = PeftModel.from_pretrained(base, adapter_path).to(device)
    lora_layers = _get_lora_layers(model)
    processor = AutoProcessor.from_pretrained(base_id, token=hf_token)
    model.eval()
    return model, processor, lora_layers


def _get_lora_layers(peft_model):
    """Return clean module paths for all lora_B.default layers (LoRA delta, output space)."""
    layers = [
        name[len(_PEFT_PFX) :] if name.startswith(_PEFT_PFX) else name
        for name, mod in peft_model.named_modules()
        if name.endswith(".lora_B.default") and isinstance(mod, torch.nn.Linear)
    ]
    print(f"[CKA] Found {len(layers)} lora_B modules")
    return layers


# =============================================================================
# DataLoader
# =============================================================================


def _collect_samples(
    json_path,
    processor,
    n_samples,
    disease,
    num_slice,
    img_size,
    temporal_merge_size,
    max_len,
    video_folder,
    disease_only=False,
    normals_only=False,
):
    """Collect up to n_samples preprocessed records from a single JSON path.

    disease_only=True  — keep only disease cases (requires disease to be set).
    normals_only=True  — keep only Normal records (disease arg is ignored).
    Otherwise with disease set, caps at n_samples disease + n_samples normal records.
    n_samples=-1 collects all matching records.
    """
    dataset = RadiologyDataset(json_path)
    unlimited = n_samples <= 0
    os.makedirs(video_folder, exist_ok=True)

    def _is_normal(r):
        return r.get("NORMAL") == "Normal"

    def _has_disease(r, label):
        """True if record has the given disease label in its NORMAL field (list or string)."""
        norm = r.get("NORMAL")
        if isinstance(norm, list):
            return label in norm
        return norm == label

    if normals_only:
        candidate_idx = [i for i, r in enumerate(dataset.data) if _is_normal(r)]
        print(f"[CKA]   {len(candidate_idx)} Normal records in {json_path}")
    elif disease:
        disease_idx = [i for i, r in enumerate(dataset.data) if _has_disease(r, disease)]
        normal_idx = [] if disease_only else [i for i, r in enumerate(dataset.data) if _is_normal(r)]
        label = "disease-only" if disease_only else f"{len(normal_idx)} Normal"
        print(f"[CKA]   {len(disease_idx)} {disease} records, {label}")
        candidate_idx = disease_idx + normal_idx
    else:
        candidate_idx = list(range(len(dataset)))

    # In balanced mode (disease set, not disease_only/normals_only), cap each class.
    n_each = n_samples if (disease and not disease_only and not normals_only and not unlimited) else None

    samples, n_dis, n_nor = [], 0, 0
    for i in candidate_idx:
        is_normal = dataset.data[i].get("NORMAL") == "Normal"
        if n_each is not None:
            if is_normal and n_nor >= n_each:
                continue
            if not is_normal and n_dis >= n_each:
                continue
        elif not unlimited and len(samples) >= n_samples:
            break
        try:
            sample = _preprocess(
                dataset[i], processor, num_slice, img_size, temporal_merge_size, max_len, video_folder
            )
        except Exception as exc:
            print(f"[CKA]   record {i}: skipped — {exc}")
            continue
        if sample is None:
            print(f"[CKA]   record {i}: no valid frames — skipped")
            continue
        samples.append(sample)
        if is_normal:
            n_nor += 1
        else:
            n_dis += 1
        tag = "Normal" if is_normal else (disease or "case")
        print(f"[CKA]   record {i} [{tag}]: ok  (disease={n_dis}, normal={n_nor})")
        if n_each is not None and n_dis >= n_each and n_nor >= n_each:
            break

    print(f"[CKA]   {json_path}: {n_dis} disease + {n_nor} normal = {len(samples)} samples")
    return samples


def build_dataloader(
    json_path,
    processor,
    n_samples=-1,
    disease=None,
    num_slice=32,
    img_size=128,
    temporal_merge_size=2,
    max_len=8192,
    video_folder="/tmp",
):
    """Build a batch_size=1 DataLoader from one or more NACC-style JSON files.

    When json_path is a list, n_samples records are collected independently from
    each path (n_samples per task), then combined.  n_samples=-1 uses all records.
    With disease set (single-path mode), caps at n_samples disease + n_samples normal.
    """
    kwargs = dict(
        processor=processor,
        n_samples=n_samples,
        disease=disease,
        num_slice=num_slice,
        img_size=img_size,
        temporal_merge_size=temporal_merge_size,
        max_len=max_len,
        video_folder=video_folder,
    )
    if isinstance(json_path, list):
        label = " + ".join(json_path)
        print(f"[CKA] Loading dataset: {label}  (n_samples={n_samples} per task)")
        all_samples = []
        for path in json_path:
            all_samples.extend(_collect_samples(path, **kwargs))
    else:
        print(f"[CKA] Loading dataset: {json_path}  (disease={disease or 'all'}, n={n_samples})")
        all_samples = _collect_samples(json_path, **kwargs)

    if len(all_samples) < 2:
        raise RuntimeError(f"Only {len(all_samples)} valid samples from {json_path}")
    print(f"[CKA] Dataloader: {len(all_samples)} total samples")
    return DataLoader(all_samples, batch_size=1, shuffle=True, collate_fn=_collate)


def _preprocess(example, processor, num_slice, img_size, temporal_merge_size, max_len, video_folder):
    """Convert one RadiologyDataset sample to model-ready CPU tensors (inference inputs only)."""
    with tempfile.TemporaryDirectory(dir=video_folder) as tmpdir:
        content_chunks, video_paths, video_metadata = build_video_content(
            example,
            sample_key="full_modality_images",
            context=example["clinical_context"],
            num_slice=num_slice,
            img_size=img_size,
            video_folder=tmpdir,
            temporal_merge_size=temporal_merge_size,
        )
        if not video_paths:
            return None
        question_type = example["qa"].get("Question Type", "")
        system_prompt = SYSTEM_PROMPT_QA + "\n\n" + prompts_list.get(question_type, prompts_list["Multiple Choice QA"])
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_chunks},
        ]
        text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        batch = processor(
            text=[text],
            videos=[video_paths],
            video_metadata=[video_metadata],
            truncation=False,
            max_length=max_len,
            return_tensors="pt",
            do_sample_frames=False,
        )
    return {k: v for k, v in batch.items() if k in _MODEL_FORWARD_KEYS}


def _collate(batch):
    """Collate single-sample dicts; pads variable-length sequence tensors."""
    out = {}
    for k in batch[0].keys():
        tensors = [b[k] for b in batch]
        if tensors[0].dim() > 1 and k in ("input_ids", "attention_mask"):
            max_len = max(t.shape[-1] for t in tensors)
            padded = [
                torch.nn.functional.pad(t, (0, max_len - t.shape[-1]), value=0 if k == "attention_mask" else 1)
                for t in tensors
            ]
            out[k] = torch.cat(padded, dim=0)
        else:
            try:
                out[k] = torch.cat(tensors, dim=0)
            except:
                out[k] = tensors[0]
    return out


# =============================================================================
# CKA computation
# =============================================================================


def _sort_layers(layers):
    """Sort: vision encoder blocks first, then LM layers, both by index."""

    def key(name):
        if "visual.blocks" in name:
            try:
                idx = int(name.split("visual.blocks.")[1].split(".")[0])
            except (IndexError, ValueError):
                idx = 0
            return (0, idx, name)
        for pfx in ("language_model.layers.", "model.layers."):
            if pfx in name:
                try:
                    idx = int(name.split(pfx)[1].split(".")[0])
                except (IndexError, ValueError):
                    idx = 0
                return (1, idx, name)
        return (2, 0, name)

    return sorted(layers, key=key)


def _short_label(name):
    return (
        name.replace("model.language_model.layers.", "lm.")
        .replace("model.visual.blocks.", "vis.")
        .replace("model.layers.", "lm.")
        .replace(".self_attn.", ".")
        .replace(".linear_attn.", ".")
        .replace(".attn.", ".")
        .replace(".lora_B.default", "")
        .replace(".lora_A.default", "")
    )


def _cka_matrix_vectorized(feats1, feats2, layers, device):
    """Compute the diagonal of the N×N CKA matrix (layer i vs layer i only).

    Only N calls to cka_batch instead of N², since _aggregate_cka and
    plot_diagonal only use the diagonal.  Off-diagonal entries remain NaN.
    cka_batch receives (1, seq, dim) tensors on device; float64 cast is done inside.
    """
    from ckatorch import cka_batch

    def _prep(t):
        t = (t.squeeze(0) if t.dim() == 3 else t).to(device)
        return t.unsqueeze(0)  # (1, seq, dim)

    nl = len(layers)
    cka_mat = torch.full((nl, nl), float("nan"))

    for i, layer in enumerate(layers):
        ax = feats1.get(layer)
        ay = feats2.get(layer)
        if ax is None or ay is None:
            missing = "model1" if ax is None else "model2"
            print(f"[CKA] NaN layer {layer!r}: no activation from {missing}")
            continue
        x, y = _prep(ax), _prep(ay)
        if x.shape[1] != y.shape[1]:
            print(f"[CKA] NaN layer {layer!r}: seq-len mismatch ({x.shape[1]} vs {y.shape[1]})")
            continue
        try:
            cka_mat[i, i] = cka_batch(x, y).item()
        except Exception as exc:
            print(f"[CKA] NaN layer {layer!r}: cka_batch raised {type(exc).__name__}: {exc}")
    return cka_mat


def _aggregate_cka(cka_matrix, layers):
    """Return (vis_mean, lm_mean) — mean diagonal CKA per block type."""
    diag = cka_matrix.diagonal().float().tolist()
    short = [_short_label(l) for l in layers]
    vis = [diag[i] for i, s in enumerate(short) if "vis." in s and not math.isnan(diag[i])]
    lm = [diag[i] for i, s in enumerate(short) if "lm." in s and not math.isnan(diag[i])]
    return (
        sum(vis) / len(vis) if vis else float("nan"),
        sum(lm) / len(lm) if lm else float("nan"),
    )


def compute_cka(model1, model2, layers, dataloader, device, epochs, device2=None):
    """Compute the N×N CKA matrix between lora_B representations.

    Forward passes for model1 (dev1) and model2 (dev2) run concurrently via
    threads (CUDA releases the GIL).  Gram matrices are computed once per
    layer and HSIC values are vectorised across all pairs.
    """
    from tqdm import tqdm

    dev1 = torch.device(device)
    dev2 = torch.device(device2) if device2 else dev1
    n = len(layers)
    feats1: dict[str, torch.Tensor] = {}
    feats2: dict[str, torch.Tensor] = {}
    handles = []
    layer_set = set(layers)

    def _clean(name):
        return name[len(_PEFT_PFX) :] if name.startswith(_PEFT_PFX) else name

    for name, mod in model1.named_modules():
        if _clean(name) in layer_set:

            def _h1(_m, _i, out, _n=_clean(name)):
                feats1[_n] = (out if isinstance(out, torch.Tensor) else out[0]).detach()

            handles.append(mod.register_forward_hook(_h1))
    for name, mod in model2.named_modules():
        if _clean(name) in layer_set:

            def _h2(_m, _i, out, _n=_clean(name)):
                feats2[_n] = (out if isinstance(out, torch.Tensor) else out[0]).detach()

            handles.append(mod.register_forward_hook(_h2))

    model1.eval()
    model2.eval()
    cka_sum = torch.zeros(n, n)
    try:
        with torch.no_grad(), ThreadPoolExecutor(max_workers=2) as pool:
            for epoch in tqdm(range(epochs), desc="CKA epochs"):
                cka_epoch = torch.zeros(n, n)
                for batch in tqdm(dataloader, desc=f"epoch {epoch}", leave=False):
                    feats1.clear()
                    feats2.clear()
                    b1 = {k: v.to(dev1) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                    b2 = {k: v.to(dev2) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                    f1 = pool.submit(model1, **b1)
                    f2 = pool.submit(model2, **b2)
                    f1.result()
                    f2.result()
                    cka_epoch += _cka_matrix_vectorized(feats1, feats2, layers, dev1)
                cka_sum += cka_epoch / len(dataloader)
    finally:
        for h in handles:
            h.remove()
    return cka_sum / epochs


# =============================================================================
# Plotting
# =============================================================================


def plot_heatmap(cka_matrix, layers, first_name, second_name, title, output_dir, file_stem):
    short = [_short_label(l) for l in layers]
    n = len(short)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.35), max(6, n * 0.3)))
    im = ax.imshow(cka_matrix.cpu().float().numpy(), vmin=0, vmax=1, cmap="magma", aspect="auto")
    plt.colorbar(im, ax=ax, label="CKA similarity")
    ax.set_xticks(range(n))
    ax.set_xticklabels(short, rotation=90, fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels(short, fontsize=7)
    ax.set_xlabel(second_name)
    ax.set_ylabel(first_name)
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{file_stem}.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[CKA] Heatmap saved: {path}")


def plot_diagonal(cka_matrix, layers, first_name, second_name, output_dir, file_stem):
    if cka_matrix.shape[0] != cka_matrix.shape[1]:
        return
    diag = cka_matrix.diagonal().cpu().float().numpy()
    short = [_short_label(l) for l in layers]
    colors = ["steelblue" if "vis." in s else "coral" for s in short]
    fig, ax = plt.subplots(figsize=(max(10, len(short) * 0.45), 4))
    ax.bar(range(len(diag)), diag, color=colors)
    ax.set_xticks(range(len(short)))
    ax.set_xticklabels(short, rotation=90, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("CKA similarity (diagonal)")
    ax.set_title(f"Per-layer CKA: {first_name} vs {second_name}", fontsize=10)
    ax.axhline(1.0, color="gray", linewidth=0.7, linestyle="--")
    ax.legend(
        handles=[
            mpatches.Patch(color="steelblue", label="Vision encoder"),
            mpatches.Patch(color="coral", label="Language model"),
        ],
        fontsize=8,
    )
    plt.tight_layout()
    path = os.path.join(output_dir, f"{file_stem}_diagonal.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[CKA] Diagonal plot saved: {path}")


def plot_pairwise_heatmap(vis_mat, lm_mat, labels, output_dir, stem):
    """N×N checkpoint-pair heatmap — one subplot per block type with valid off-diagonal data."""
    n = len(labels)
    panels = [
        (mat, title)
        for mat, title in [(vis_mat, "Vision blocks"), (lm_mat, "Language blocks")]
        if any(not math.isnan(mat[i, j].item()) for i in range(n) for j in range(n) if i != j)
    ]
    if not panels:
        print("[CKA] No valid pairwise CKA values to plot")
        return

    ncols = len(panels)
    fig, axes = plt.subplots(1, ncols, figsize=(max(5, n * 1.8) * ncols, max(4, n * 1.6)))
    if ncols == 1:
        axes = [axes]

    for ax, (mat, title) in zip(axes, panels):
        data = mat.float().numpy()
        im = ax.imshow(data, vmin=0, vmax=1, cmap="magma", aspect="auto")
        plt.colorbar(im, ax=ax, label="Mean diagonal CKA")
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_title(title, fontsize=10)
        for i in range(n):
            for j in range(n):
                val = data[i, j]
                if not math.isnan(val):
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if val < 0.6 else "black",
                    )

    plt.suptitle(f"Pairwise CKA — {stem}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{stem}_pairwise.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[CKA] Pairwise heatmap saved: {path}")


# =============================================================================
# CLI
# =============================================================================


def _parse_args():
    p = argparse.ArgumentParser(description="Compute CKA between LoRA checkpoint lora_B representations.")
    p.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="Two or more LoRA checkpoint paths — computes all pairs and plots an N×N heatmap.",
    )
    p.add_argument("--first", default=None, help="First LoRA checkpoint (single-pair mode).")
    p.add_argument("--second", default=None, help="Second LoRA checkpoint; omit to compare against base.")
    p.add_argument("--base-model", default=None, help="Base model ID; inferred from adapter_config.json if omitted.")
    p.add_argument("--dataset-json", default=None, help="Single JSON path for single-pair mode.")
    p.add_argument(
        "--attr-json",
        default="dataset/naccqa/NACC_ATTR_DATA.json",
        help="Single attribution JSON used in pairwise mode to draw disease-specific and Normal samples "
        "(default: dataset/naccqa/NACC_ATTR_DATA.json).",
    )
    p.add_argument(
        "--disease",
        default=None,
        help="Disease label (e.g. 'FrontalAtrophy'): select n//2 disease + n//2 Normal records.",
    )
    p.add_argument("--n-samples", type=int, default=8, help="-1 = entire dataset.")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--device2", default=None, help="Device for second model (default: same as --device).")
    p.add_argument("--output", default="results/cka")
    p.add_argument("--hf-token", default=None)
    p.add_argument("--num-slice", type=int, default=32)
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--temporal-merge-size", type=int, default=2)
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--video-folder", default="vllm_cache/cka_tmp")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = _parse_args()
    seed_everything(args.seed)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    device2 = args.device2 or args.device
    os.makedirs(args.output, exist_ok=True)

    if not args.checkpoints and not args.first:
        raise ValueError("Provide --checkpoints (pairwise) or --first (single-pair).")

    # Resolve base model ID and LoRA layer names from the anchor checkpoint.
    anchor = os.path.abspath((args.checkpoints or [args.first])[0])
    with open(os.path.join(anchor, "adapter_config.json"), encoding="utf-8") as f:
        base_model_id = args.base_model or json.load(f).get("base_model_name_or_path")
    if not base_model_id:
        raise ValueError("Could not infer base model ID; pass --base-model explicitly.")

    anchor_model, processor, lora_layers = load_merged_model(anchor, base_model_id, hf_token, args.device)
    if not lora_layers:
        raise ValueError("No lora_B modules found in checkpoint.")
    layers = _sort_layers(lora_layers)
    del anchor_model
    torch.cuda.empty_cache()

    def _disease_test_json(disease_label):
        """Resolve the test JSON path for a disease label."""
        path = os.path.join(args.dataset_root, disease_label, args.test_filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Test split not found for '{disease_label}': {path}\n" f"Check --dataset-root and --test-filename."
            )
        return path

    # ── Pairwise mode (--checkpoints) ────────────────────────────────────────
    if args.checkpoints:
        ckpt_paths = [os.path.abspath(p) for p in args.checkpoints]
        n = len(ckpt_paths)
        labels = [os.path.basename(os.path.dirname(p)) for p in ckpt_paths]
        stem = os.path.basename(os.path.commonpath(ckpt_paths))

        vis_mat = torch.full((n, n), float("nan"))
        lm_mat = torch.full((n, n), float("nan"))
        for k in range(n):
            vis_mat[k, k] = lm_mat[k, k] = 1.0

        # Build a balanced dataloader from the single attr JSON:
        # n_samples disease records per task + n_samples Normal records in total.
        attr_json = os.path.abspath(args.attr_json)
        if not os.path.exists(attr_json):
            raise FileNotFoundError(f"Attribution JSON not found: {attr_json}\nCheck --attr-json.")
        print(f"\n[CKA] Building balanced dataloader from {attr_json}  (tasks={labels})")
        _sample_kwargs = dict(
            processor=processor,
            n_samples=args.n_samples,
            num_slice=args.num_slice,
            img_size=args.img_size,
            temporal_merge_size=args.temporal_merge_size,
            max_len=args.max_len,
            video_folder=args.video_folder,
        )
        all_samples = []
        for label in labels:
            print(f"[CKA]  Collecting {args.n_samples} disease records for '{label}'")
            all_samples.extend(_collect_samples(attr_json, disease=label, disease_only=True, **_sample_kwargs))

        # Collect n_samples Normal records from the same single file.
        normal_target = args.n_samples if args.n_samples > 0 else -1
        normal_samples = _collect_samples(
            attr_json, disease=None, normals_only=True, **{**_sample_kwargs, "n_samples": normal_target}
        )
        print(f"[CKA]  Collected {len(normal_samples)} Normal records")
        all_samples.extend(normal_samples)

        if len(all_samples) < 2:
            raise RuntimeError(f"Only {len(all_samples)} valid samples — check dataset paths and n_samples.")
        print(f"[CKA] Dataloader: {len(all_samples)} total samples")
        random.shuffle(all_samples)
        dataloader = torch.utils.data.DataLoader(all_samples, batch_size=1, shuffle=False, collate_fn=_collate)

        for i in range(n):
            for j in range(i + 1, n):
                print(f"\n[CKA] Pair {labels[i]}  vs  {labels[j]}  ({len(layers)} lora_B layers)")
                mi, _, _ = load_merged_model(ckpt_paths[i], base_model_id, hf_token, args.device)
                mj, _, _ = load_merged_model(ckpt_paths[j], base_model_id, hf_token, device2)
                cka_mat = compute_cka(mi, mj, layers, dataloader, args.device, args.epochs, device2)
                vis_mean, lm_mean = _aggregate_cka(cka_mat, layers)
                print(f"[CKA]   vis={vis_mean:.4f}  lm={lm_mean:.4f}")
                vis_mat[i, j] = vis_mat[j, i] = vis_mean
                lm_mat[i, j] = lm_mat[j, i] = lm_mean
                del mi, mj
                torch.cuda.empty_cache()

        torch.save(
            {"vis_mat": vis_mat, "lm_mat": lm_mat, "labels": labels, "layers": layers},
            os.path.join(args.output, f"{stem}_pairwise.pt"),
        )
        plot_pairwise_heatmap(vis_mat, lm_mat, labels, args.output, stem)

    # ── Single-pair mode (--first / --second) ────────────────────────────────
    else:
        if not args.dataset_json:
            raise ValueError(
                "Single-pair mode requires --dataset-json.  "
                "Pass a JSON path or use --checkpoints for pairwise mode."
            )
        dataloader = build_dataloader(
            json_path=args.dataset_json,
            processor=processor,
            n_samples=args.n_samples,
            disease=args.disease,
            num_slice=args.num_slice,
            img_size=args.img_size,
            temporal_merge_size=args.temporal_merge_size,
            max_len=args.max_len,
            video_folder=args.video_folder,
        )
        first_path = os.path.abspath(args.first)
        model1, _, _ = load_merged_model(first_path, base_model_id, hf_token, args.device)
        first_name = os.path.relpath(first_path, "save_folder/checkpoints").replace(os.sep, "_")
        first_tag = os.path.basename(first_path)

        if args.second is None:
            model2, _, _ = load_merged_model(None, base_model_id, hf_token, device2)
            second_name, second_tag = os.path.basename(base_model_id), "base"
        else:
            second_path = os.path.abspath(args.second)
            model2, _, _ = load_merged_model(second_path, base_model_id, hf_token, device2)
            second_name = os.path.relpath(second_path, "save_folder/checkpoints").replace(os.sep, "_")
            second_tag = os.path.basename(second_path)

        print(f"\n[CKA] {first_name}  vs  {second_name}  ({len(layers)} lora_B layers)")
        cka_matrix = compute_cka(model1, model2, layers, dataloader, args.device, args.epochs, device2)

        file_stem = f"cka_{first_tag}_vs_{second_tag}"
        torch.save(
            {"cka_matrix": cka_matrix, "layers": layers, "first_name": first_name, "second_name": second_name},
            os.path.join(args.output, f"{file_stem}.pt"),
        )
        title = f"CKA: {first_tag}  vs  {second_tag}\n({len(layers)} lora_B layers)"
        plot_heatmap(cka_matrix, layers, first_name, second_name, title, args.output, file_stem)
        plot_diagonal(cka_matrix, layers, first_name, second_name, args.output, file_stem)

    print("\n[CKA] Done.")


if __name__ == "__main__":
    main()
