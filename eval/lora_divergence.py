#!/usr/bin/env python
"""
Compute LoRA weight-divergence metrics from saved checkpoints.

For each checkpoint under save_folder/checkpoints/experiment_A/<dataset>/,
loads the adapter weights and computes three divergence metrics:

  1. probe_cos_div   — 1 - cosine_sim(W_base @ x_bar, W_lora @ x_bar)
                       (same probe used during training; measures output-space shift)

  2. frob_dist       — ||W_lora - W_base||_F  =  scaling * ||lora_B @ lora_A||_F
                       (Frobenius distance between full weight matrices)

  3. weight_cos_div  — 1 - cosine_sim(W_base.flatten(), W_lora.flatten())
                       (cosine divergence treating matrices as flat vectors)

where W_lora = W_base + scaling * lora_B @ lora_A.

Usage:
    python eval/lora_divergence.py                        # all datasets, all checkpoints
    python eval/lora_divergence.py --dataset WhiteMatterHyperintensity
    python eval/lora_divergence.py --checkpoint save_folder/checkpoints/experiment_A/Hemorrhage/checkpoint-300
    python eval/lora_divergence.py --x-bar dataset/x_bar.pt   # reuse saved x_bar
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F
import safetensors.torch as st

EXPERIMENT_DIR = "save_folder/checkpoints/experiment_A"
MODEL_ID       = "Qwen/Qwen3.5-4B"
HF_TOKEN       = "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"
IN_FEATURES    = 1024   # visual hidden_size (from vision_config)


# ---------------------------------------------------------------------------
# x_bar helpers (mirrors lib/lora_reg.py)
# ---------------------------------------------------------------------------

def get_or_create_x_bar(in_features: int, path: str | None) -> torch.Tensor:
    if path and os.path.exists(path):
        x = torch.load(path, map_location="cpu", weights_only=True)
        if x.shape == (1, 1, in_features):
            print(f"  [x_bar] loaded from {path}  shape={x.shape}")
            return x
        print(f"  [x_bar] shape mismatch at {path}, regenerating")
    g = torch.Generator()
    g.manual_seed(42)
    x = torch.randn(1, 1, in_features, generator=g)
    x = x / x.norm()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(x, path)
        print(f"  [x_bar] created and saved to {path}  shape={x.shape}")
    else:
        print(f"  [x_bar] created in memory (seed=42)  shape={x.shape}")
    return x


# ---------------------------------------------------------------------------
# Divergence computation (pure-weight, no model wrapper needed)
# ---------------------------------------------------------------------------

def compute_metrics(
    W_base:  torch.Tensor,                # (out, in)
    lora_A:  torch.Tensor,                # (r, in)
    lora_B:  torch.Tensor,                # (out, r)
    scaling: float,
    x_bar:   torch.Tensor,                # (1, 1, in) or (1, in)
    bias:    torch.Tensor | None = None,  # (out,) — base layer bias if present
) -> dict[str, float]:
    """Compute three divergence metrics between base and LoRA-adapted weight matrices.

    Returns a dict with keys:
      probe_cos_div  — 1 - cosine_sim(y_base, y_lora)  using fixed probe x_bar
      frob_dist      — ||W_lora - W_base||_F  (== scaling * ||lora_B @ lora_A||_F)
      weight_cos_div — 1 - cosine_sim(W_base.flatten(), W_lora.flatten())
    """
    # LoRA delta matrix: (out, in)
    delta_W = (lora_B @ lora_A) * scaling

    # --- metric 1: probe cosine divergence ---
    probe  = x_bar.view(1, -1).to(W_base.dtype)       # (1, in)
    y_base = F.linear(probe, W_base, bias)             # (1, out)
    y_lora = y_base + F.linear(probe, delta_W)
    probe_cos_div = (1.0 - F.cosine_similarity(y_base, y_lora, dim=1)).clamp(min=0.0).item()

    # --- metric 2: Frobenius distance ||W_lora - W_base||_F ---
    frob_dist = delta_W.norm(p="fro").item() / W_base.norm(p="fro").item()

    # --- metric 3: weight cosine divergence (matrices as flat vectors) ---
    W_lora = W_base + delta_W
    w_base_flat = W_base.view(1, -1)
    w_lora_flat = W_lora.view(1, -1)
    weight_cos_div = (1.0 - F.cosine_similarity(w_base_flat, w_lora_flat, dim=1)).clamp(min=0.0).item()

    return {
        "probe_cos_div":  probe_cos_div,
        "frob_dist":      frob_dist,
        "weight_cos_div": weight_cos_div,
    }


# ---------------------------------------------------------------------------
# Base-layer weight extraction
# ---------------------------------------------------------------------------

def _find_model_snapshot(model_id: str) -> str:
    """Locate the HuggingFace snapshot directory for model_id."""
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    hub_dir = os.path.join(hf_home, "hub")
    # Convert "Qwen/Qwen3.5-4B" → "models--Qwen--Qwen3.5-4B"
    repo_dir = os.path.join(hub_dir, "models--" + model_id.replace("/", "--"))
    snapshots_dir = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snapshots_dir):
        sys.exit(f"Model snapshot not found at {snapshots_dir}. "
                 "Set HF_HOME or ensure the model is cached.")
    # Pick the most recently modified snapshot
    snaps = sorted(os.listdir(snapshots_dir),
                   key=lambda s: os.path.getmtime(os.path.join(snapshots_dir, s)))
    return os.path.join(snapshots_dir, snaps[-1])


def load_base_qkv_weights(target_modules: list[str]) -> dict[str, torch.Tensor]:
    """
    Load only the QKV base-layer weights directly from the cached safetensors shard.
    Avoids loading the full model into CPU RAM.
    Returns {module_path: weight_tensor} e.g. {"visual.blocks.22.attn.qkv": W}.
    """
    import json

    print(f"\nLoading base weights for: {target_modules}")
    snap = _find_model_snapshot(MODEL_ID)
    index_path = os.path.join(snap, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        sys.exit(f"model.safetensors.index.json not found in {snap}")

    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    # Map each target module → shard filename (keys in shard: "model.<mod_path>.weight")
    shard_to_keys: dict[str, list[str]] = {}
    for mod_path in target_modules:
        shard_key = f"model.{mod_path}.weight"
        if shard_key not in weight_map:
            sys.exit(f"Key '{shard_key}' not found in model index. "
                     f"Available keys (sample): {list(weight_map)[:5]}")
        shard = weight_map[shard_key]
        shard_to_keys.setdefault(shard, []).append(mod_path)

    weights = {}
    for shard_file, mods in shard_to_keys.items():
        shard_path = os.path.join(snap, shard_file)
        print(f"  reading shard {shard_file}")
        shard_tensors = st.load_file(shard_path)
        for mod_path in mods:
            W = shard_tensors[f"model.{mod_path}.weight"].to(torch.float32)
            bias_key = f"model.{mod_path}.bias"
            b = shard_tensors[bias_key].to(torch.float32) if bias_key in shard_tensors else None
            weights[mod_path] = {"weight": W, "bias": b}
            print(f"  base weight  {mod_path}: {W.shape}  bias={'yes' if b is not None else 'no'}")

    return weights


# ---------------------------------------------------------------------------
# Pairwise delta_W comparison
# ---------------------------------------------------------------------------

def compare_delta_ws(
    delta_a: torch.Tensor,   # (out, in)
    delta_b: torch.Tensor,   # (out, in)
) -> dict[str, float]:
    """Pairwise divergence between two LoRA update matrices.

    Returns:
      frob_dist      — ||delta_a - delta_b||_F / (||delta_a||_F + ||delta_b||_F) / 2
                       (relative Frobenius distance, normalised by mean magnitude)
      cos_sim        — cosine similarity treating matrices as flat vectors
      cos_div        — 1 - cos_sim, clamped to [0, 1]
    """
    da = delta_a.view(1, -1)
    db = delta_b.view(1, -1)

    cos_sim = F.cosine_similarity(da, db, dim=1).item()
    cos_div = max(0.0, 1.0 - cos_sim)

    norm_a   = delta_a.norm(p="fro").item()
    norm_b   = delta_b.norm(p="fro").item()
    mean_mag = (norm_a + norm_b) / 2.0
    frob_dist = (delta_a - delta_b).norm(p="fro").item() / mean_mag if mean_mag > 0 else 0.0

    return {"frob_dist": frob_dist, "cos_sim": cos_sim, "cos_div": cos_div}


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------

def find_checkpoints(dataset_filter: str | None) -> list[tuple[str, str, str]]:
    """Return list of (dataset, step, checkpoint_dir) tuples, sorted."""
    results = []
    if not os.path.isdir(EXPERIMENT_DIR):
        sys.exit(f"Experiment dir not found: {EXPERIMENT_DIR}")
    for dataset in sorted(os.listdir(EXPERIMENT_DIR)):
        if dataset_filter and dataset != dataset_filter:
            continue
        ds_dir = os.path.join(EXPERIMENT_DIR, dataset)
        if not os.path.isdir(ds_dir):
            continue
        for ckpt in sorted(os.listdir(ds_dir)):
            ckpt_dir = os.path.join(ds_dir, ckpt)
            adapter_file = os.path.join(ckpt_dir, "adapter_model.safetensors")
            if os.path.isfile(adapter_file):
                results.append((dataset, ckpt, ckpt_dir))
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LoRA cosine-divergence audit")
    parser.add_argument("--dataset",    default=None, help="Filter to one dataset")
    parser.add_argument("--checkpoint", default=None, help="Single checkpoint dir (overrides --dataset)")
    parser.add_argument("--x-bar",      default="dataset/x_bar.pt", dest="x_bar_path",
                        help="Path to x_bar probe vector (default: dataset/x_bar.pt)")
    parser.add_argument("--output",     default="div.md", dest="output_path",
                        help="Markdown output file (default: div.md)")
    args = parser.parse_args()

    # Resolve checkpoints
    if args.checkpoint:
        if not os.path.isdir(args.checkpoint):
            sys.exit(f"Checkpoint dir not found: {args.checkpoint}")
        adapter_file = os.path.join(args.checkpoint, "adapter_model.safetensors")
        if not os.path.isfile(adapter_file):
            sys.exit(f"No adapter_model.safetensors in {args.checkpoint}")
        parts = os.path.normpath(args.checkpoint).split(os.sep)
        dataset = parts[-2] if len(parts) >= 2 else "unknown"
        step    = parts[-1]
        checkpoints = [(dataset, step, args.checkpoint)]
    else:
        checkpoints = find_checkpoints(args.dataset)
        if not checkpoints:
            sys.exit("No checkpoints found.")

    # x_bar
    x_bar = get_or_create_x_bar(IN_FEATURES, args.x_bar_path)   # (1, 1, 1024)

    # Discover target modules from first checkpoint's adapter_config
    import json
    first_ckpt_dir = checkpoints[0][2]
    with open(os.path.join(first_ckpt_dir, "adapter_config.json")) as f:
        adapter_cfg = json.load(f)
    target_modules = adapter_cfg["target_modules"]   # e.g. ["visual.blocks.22.attn.qkv", ...]
    lora_r     = adapter_cfg["r"]
    lora_alpha = adapter_cfg["lora_alpha"]
    scaling    = lora_alpha / lora_r
    print(f"\nTarget modules : {target_modules}")
    print(f"r={lora_r}  alpha={lora_alpha}  scaling={scaling:.3f}")

    # Load base weights (once for all checkpoints)
    base_weights = load_base_qkv_weights(target_modules)

    # -----------------------------------------------------------------------
    # Section 1: per-checkpoint metrics vs base
    # -----------------------------------------------------------------------
    print(f"\n{'Dataset':30s}  {'Checkpoint':18s}  {'Module':30s}"
          f"  {'probe_cos_div':>14s}  {'frob_dist(rel)':>14s}  {'weight_cos_div':>14s}")
    print("=" * (30 + 18 + 30 + 14 + 14 + 14 + 12))

    # Collect rows for markdown export.
    s1_rows: list[dict] = []
    # Key: (dataset, step, mod_path) → delta_W tensor for pairwise section.
    delta_store: dict[tuple[str, str, str], torch.Tensor] = {}

    for dataset, step, ckpt_dir in checkpoints:
        adapter_weights = st.load_file(os.path.join(ckpt_dir, "adapter_model.safetensors"))

        for mod_path in target_modules:
            prefix = "base_model.model.model."
            key_A  = f"{prefix}{mod_path}.lora_A.weight"
            key_B  = f"{prefix}{mod_path}.lora_B.weight"
            if key_A not in adapter_weights or key_B not in adapter_weights:
                print(f"  WARNING: keys not found for {mod_path} in {ckpt_dir}")
                continue

            lora_A  = adapter_weights[key_A].to(torch.float32)   # (r, in)
            lora_B  = adapter_weights[key_B].to(torch.float32)   # (out, r)
            W_base  = base_weights[mod_path]["weight"]
            bias    = base_weights[mod_path]["bias"]

            m = compute_metrics(W_base, lora_A, lora_B, scaling, x_bar, bias)
            short_mod = mod_path.replace("visual.blocks.", "vb")
            print(f"  {dataset:28s}  {step:18s}  {short_mod:30s}"
                  f"  {m['probe_cos_div']:14.4e}  {m['frob_dist']:14.4f}  {m['weight_cos_div']:14.4e}")

            delta_store[(dataset, step, mod_path)] = (lora_B @ lora_A) * scaling
            s1_rows.append({"dataset": dataset, "step": step, "module": short_mod, **m})

    # -----------------------------------------------------------------------
    # Section 2: pairwise delta_W comparison
    # -----------------------------------------------------------------------
    keys = sorted(delta_store.keys())

    # s2_results[mod_path] = list of (label_i, label_j, metrics_dict)
    s2_results: dict[str, list[tuple[str, str, dict]]] = {}

    if len(keys) >= 2:
        print(f"\nPairwise delta_W comparison")
        print("  frob_dist = relative Frobenius (normalised by mean magnitude); "
              "cos_sim / cos_div treating delta_W as flat vector")

        for mod_path in target_modules:
            mod_keys = [k for k in keys if k[2] == mod_path]
            if len(mod_keys) < 2:
                continue

            short_mod = mod_path.replace("visual.blocks.", "vb")
            s2_results[short_mod] = []
            print(f"\n  [{short_mod}]")

            col_labels = [f"{ds}/{stp}" for ds, stp, _ in mod_keys]
            header = f"  {'':34s}  " + "  ".join(f"{c:34s}" for c in col_labels)
            print(header)

            for i, ki in enumerate(mod_keys):
                ds_i, stp_i, _ = ki
                row_lbl = f"{ds_i}/{stp_i}"
                cells = []
                for j, kj in enumerate(mod_keys):
                    if j <= i:
                        cells.append(f"{'—':34s}")
                    else:
                        cm = compare_delta_ws(delta_store[ki], delta_store[kj])
                        s2_results[short_mod].append((row_lbl, col_labels[j], cm))
                        cells.append(f"f={cm['frob_dist']:.3f} cs={cm['cos_sim']:.4f} cd={cm['cos_div']:.4e}")
                print(f"  {row_lbl:34s}  " + "  ".join(f"{c:34s}" for c in cells))

    # -----------------------------------------------------------------------
    # Markdown export
    # -----------------------------------------------------------------------
    import datetime
    lines: list[str] = []
    lines.append(f"# LoRA Divergence Report")
    lines.append(f"\n**Model:** `{MODEL_ID}`  "
                 f"**r:** {lora_r}  **α:** {lora_alpha}  **scaling:** {scaling:.3f}  "
                 f"**Generated:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"\n**Target modules:** " +
                 ", ".join(f"`{m}`" for m in target_modules))

    # Section 1 table
    lines.append("\n## Section 1 — Per-checkpoint divergence from base weights\n")
    lines.append("| Dataset | Checkpoint | Module | probe\\_cos\\_div | frob\\_dist (rel) | weight\\_cos\\_div |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: |")
    for r in s1_rows:
        lines.append(
            f"| {r['dataset']} | {r['step']} | {r['module']} "
            f"| {r['probe_cos_div']:.4e} | {r['frob_dist']:.4f} | {r['weight_cos_div']:.4e} |"
        )

    # Section 2 tables (one per module)
    if s2_results:
        lines.append("\n## Section 2 — Pairwise delta\\_W comparison\n")
        lines.append("> **frob\\_dist**: relative Frobenius distance normalised by mean magnitude.  ")
        lines.append("> **cos\\_sim** / **cos\\_div**: cosine similarity / divergence treating Δ*W* as a flat vector.\n")
        for short_mod, pairs in s2_results.items():
            lines.append(f"### {short_mod}\n")
            lines.append("| A | B | frob\\_dist | cos\\_sim | cos\\_div |")
            lines.append("| --- | --- | ---: | ---: | ---: |")
            for lbl_a, lbl_b, cm in pairs:
                lines.append(
                    f"| {lbl_a} | {lbl_b} "
                    f"| {cm['frob_dist']:.4f} | {cm['cos_sim']:.6f} | {cm['cos_div']:.4e} |"
                )
            lines.append("")

    md_text = "\n".join(lines) + "\n"
    with open(args.output_path, "w") as f:
        f.write(md_text)
    print(f"\nMarkdown report written to {args.output_path}")
    print("Done.")


if __name__ == "__main__":
    main()
