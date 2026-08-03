# coding=utf-8
"""Frobenius orthogonality of LoRA task vectors across independently-trained adapters.

ΔW_t = s_t·B_t·A_t (s = α/r).  Uses ⟨ΔW_i,ΔW_j⟩ = s_i s_j·tr((B_iᵀB_j)(A_j A_iᵀ)),
so only r×r matrices are formed and the base model is never loaded.

Usage:
    python attribution/check_orthogonality.py \\
        --checkpoints \\
            save_folder/checkpoints/GRAM_K5/Hemorrhage/checkpoint-700 \\
            save_folder/checkpoints/GRAM_K5/FrontalAtrophy/checkpoint-300 \\
            save_folder/checkpoints/GRAM_K5/TemporalAtrophy/checkpoint-260 \\
        --output results/orthogonality/GRAM_K5
"""

import argparse, json, math, os, re
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors import safe_open


def _module_path(key):
    return re.sub(r"^base_model\.model\.", "", re.sub(r"\.lora_[AB]\.weight$", "", key))


def _scaling_for(path, cfg, r):
    alpha = cfg.get("lora_alpha", 16)
    for pat, a in (cfg.get("alpha_pattern") or {}).items():
        if re.search(pat, path):
            alpha = a
            break
    return alpha / math.sqrt(r) if cfg.get("use_rslora", False) else alpha / r


def load_task_vectors(ckpt_dir):
    cfg = json.load(open(os.path.join(ckpt_dir, "adapter_config.json")))
    A_by, B_by = {}, {}
    with safe_open(os.path.join(ckpt_dir, "adapter_model.safetensors"), framework="pt") as h:
        for k in h.keys():
            if ".lora_A.weight" in k:
                A_by[_module_path(k)] = h.get_tensor(k).float()
            elif ".lora_B.weight" in k:
                B_by[_module_path(k)] = h.get_tensor(k).float()
    return {p: (A_by[p], B_by[p], _scaling_for(p, cfg, A_by[p].shape[0])) for p in A_by.keys() & B_by.keys()}


def layer_cosines(ti, tj):
    cos = {}
    for p in ti.keys() & tj.keys():
        Ai, Bi, si = ti[p]
        Aj, Bj, sj = tj[p]
        ip = si * sj * ((Bi.T @ Bj) * (Aj @ Ai.T).T).sum()
        ni = si * si * ((Bi.T @ Bi) * (Ai @ Ai.T)).sum()
        nj = sj * sj * ((Bj.T @ Bj) * (Aj @ Aj.T)).sum()
        cos[p] = (ip / (ni.sqrt() * nj.sqrt()).clamp_min(1e-12)).item()
    return cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment_name", required=True)
    ap.add_argument("--seed_num", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--ckpt_numbers", nargs="+", default=None)
    ap.add_argument("--output", default="results/orthogonality")
    args = ap.parse_args()
    ROOT_CKPT_DIR = f"save_folder/checkpoints"
    labels = args.labels or [os.path.basename(os.path.dirname(c.rstrip("/"))) for c in args.checkpoints]
    tvs = [
        load_task_vectors(f"{ROOT_CKPT_DIR}/{args.experiment_name}/{lab}/seed{args.seed_num}/checkpoint-{ckpt_num}")
        for lab, ckpt_num in zip(args.labels, args.ckpt_numbers)
    ]
    n = len(tvs)
    output_dir = f"{args.output}/{args.experiment_name}"
    os.makedirs(output_dir, exist_ok=True)

    M = np.eye(n)
    print("\n=== Pairwise task-vector orthogonality (mean |cos| over layers) ===")
    for i in range(n):
        for j in range(i + 1, n):
            v = np.abs(list(layer_cosines(tvs[i], tvs[j]).values()))
            M[i, j] = M[j, i] = v.mean()
            print(
                f"  {labels[i]:>20s} vs {labels[j]:<20s}: mean|cos|={v.mean():.4f}  max|cos|={v.max():.4f}  (layers={len(v)})"
            )

    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * n, 1.2 + n))
    im = ax.imshow(M, vmin=0, vmax=max(0.05, M.max()), cmap="magma")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{M[i,j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if M[i, j] < M.max() * 0.6 else "black",
            )
    fig.colorbar(im, ax=ax, label="mean |cos|")
    ax.set_title("LoRA task-vector orthogonality")
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"task_vector_orthogonality_seed{args.seed_num}.png"),
        dpi=150,
    )
    off = M[~np.eye(n, dtype=bool)]
    print(f"\nOverall off-diagonal mean|cos| = {off.mean():.4f}  (0 = perfectly orthogonal)")
    print(f"Saved -> {os.path.join(output_dir, f'task_vector_orthogonality_seed{args.seed_num}.png')}")


if __name__ == "__main__":
    main()
