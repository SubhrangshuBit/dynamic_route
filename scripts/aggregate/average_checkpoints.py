#!/usr/bin/env python3
# coding=utf-8
"""Average the last-k (or top-k) LoRA checkpoints of a run into a single robust adapter.

This averages the weight deltas and re-factorises
the mean back to the per-module rank r via SVD.  Because the adapter scaling (α/r) is
identical across a run and the config is reused, applying it to the reconstructed factors
reproduces mean(ΔWᵢ) exactly up to the rank-r truncation.

Batch over experiments (auto-discovers <exp>/<dataset>/seed*/ runs that hold real
numeric checkpoints; merged/eval dirs are skipped):
    python scripts/aggregate/average_checkpoints.py \
        --experiments ALL_LAYERS_SOFT_BAND_COL ALL_LORA Linear_LoRA \
        --k 3 --strategy topk --mode delta_svd

Restrict / single run:
    python scripts/aggregate/average_checkpoints.py \
        --experiments ALL_LAYERS_SOFT_BAND_COL --datasets FrontalAtrophy --seeds 0 1 7
    python scripts/aggregate/average_checkpoints.py \
        --run_dir save_folder/checkpoints/ALL_LAYERS_SOFT_BAND_COL/FrontalAtrophy/seed0
"""

import argparse
import glob
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

CKPT_ROOT = "save_folder/checkpoints"


def _step(ckpt: str) -> int:
    return int(os.path.basename(ckpt.rstrip("/")).split("-")[-1])


def _numeric_checkpoints(run_dir: str) -> list[str]:
    """Numeric `checkpoint-<int>` dirs only (excludes the `checkpoint-souped` output)."""
    ckpts = [
        d
        for d in glob.glob(os.path.join(run_dir, "checkpoint-*"))
        if os.path.isdir(d) and os.path.basename(d).split("-")[-1].isdigit()
    ]
    return sorted(ckpts, key=_step)


def _metric_by_step(ckpts: list[str], metric: str) -> dict[int, float]:
    """step -> metric, read from the newest checkpoint's trainer_state.json (fullest history)."""
    for ckpt in reversed(ckpts):
        sp = os.path.join(ckpt, "trainer_state.json")
        if os.path.exists(sp):
            state = json.load(open(sp))
            return {int(e["step"]): float(e[metric]) for e in state.get("log_history", []) if metric in e}
    return {}


def select_checkpoints(run_dir: str, k: int, strategy: str, metric: str) -> list[str]:
    ckpts = _numeric_checkpoints(run_dir)
    if len(ckpts) < 2:
        raise ValueError(f"need >=2 checkpoints, found {len(ckpts)}")
    if strategy == "last":
        chosen = ckpts[-k:]
    elif strategy == "topk":
        by_step = _metric_by_step(ckpts, metric)
        scored = sorted(((by_step.get(_step(c), float("-inf")), c) for c in ckpts), reverse=True)
        chosen = sorted((c for _, c in scored[:k]), key=_step)
    else:
        raise ValueError(f"unknown strategy '{strategy}'")
    if len(chosen) < k:
        print(f"[soup]   note: requested k={k} but only {len(chosen)} available")
    print(f"[soup]   using {[os.path.basename(c) for c in chosen]}")
    return chosen


def _load_adapter(ckpt: str) -> dict:
    """Load a (possibly sharded) adapter_model.safetensors into one state dict."""
    shards = sorted(glob.glob(os.path.join(ckpt, "adapter_model*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"no adapter_model.safetensors in {ckpt}")
    sd: dict = {}
    for s in shards:
        sd.update(load_file(s))
    return sd


def _assert_compatible(ckpts: list[str]) -> None:
    fields = ("target_modules", "r", "lora_alpha", "rank_pattern", "alpha_pattern", "use_rslora")
    cfgs = [json.load(open(os.path.join(c, "adapter_config.json"))) for c in ckpts]
    ref = {f: cfgs[0].get(f) for f in fields}
    for c, cfg in zip(ckpts[1:], cfgs[1:]):
        if {f: cfg.get(f) for f in fields} != ref:
            raise ValueError(f"adapter-config mismatch: {os.path.basename(ckpts[0])} vs {os.path.basename(c)}")


def average_adapters(ckpts: list[str], mode: str, device: str) -> tuple[dict, float]:
    states = [_load_adapter(c) for c in ckpts]  # kept on CPU
    keys = list(states[0].keys())
    for s in states[1:]:
        if set(s.keys()) != set(keys):
            raise ValueError("checkpoints have mismatched adapter keys")

    out: dict = {}
    residuals: list[float] = []
    for ak in [k for k in keys if ".lora_A.weight" in k]:
        bk = ak.replace(".lora_A.weight", ".lora_B.weight")
        if bk not in states[0]:
            raise KeyError(f"missing partner {bk} for {ak}")
        dtype = states[0][bk].dtype
        # float32 on the compute device for a stable SVD; results moved back to CPU.
        A_list = [s[ak].float().to(device) for s in states]  # r x d_in
        B_list = [s[bk].float().to(device) for s in states]  # d_out x r
        r = A_list[0].shape[0]  # per-module rank — never hardcode

        if mode == "factor":  # fast approximation (A/B averaged directly)
            out[ak] = (sum(A_list) / len(A_list)).to("cpu", dtype).contiguous()
            out[bk] = (sum(B_list) / len(B_list)).to("cpu", dtype).contiguous()
            continue

        # delta_svd: average ΔW = B@A, then re-factor to rank r
        M = sum(B @ A for A, B in zip(A_list, B_list)) / len(A_list)  # d_out x d_in
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        sq = S[:r].sqrt()
        B_new = U[:, :r] * sq  # scales column j by sqrt(S_j)  -> d_out x r
        A_new = sq.unsqueeze(1) * Vh[:r, :]  # scales row i by sqrt(S_i)  -> r x d_in
        residuals.append(((B_new @ A_new - M).norm() / M.norm().clamp_min(1e-12)).item())
        out[bk] = B_new.to("cpu", dtype).contiguous()
        out[ak] = A_new.to("cpu", dtype).contiguous()

    # Carry over any non-LoRA tensors unchanged (rare: modules_to_save, embeddings).
    for k in keys:
        out.setdefault(k, states[0][k])

    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out, (sum(residuals) / len(residuals) if residuals else 0.0)


def soup_run(run_dir: str, args, device: str) -> tuple[str, float]:
    """Average one seed dir. Returns (status, mean_residual)."""
    tag = os.path.relpath(run_dir, args.ckpt_root) if run_dir.startswith(args.ckpt_root) else run_dir
    out_dir = os.path.join(run_dir, args.out_name)
    if os.path.exists(os.path.join(out_dir, "adapter_model.safetensors")) and not args.overwrite:
        print(f"[soup] SKIP {tag} (exists; --overwrite to redo)")
        return "skip", float("nan")
    print(f"[soup] {tag}")
    try:
        ckpts = select_checkpoints(run_dir, args.k, args.strategy, args.metric)
        _assert_compatible(ckpts)
        out_state, res = average_adapters(ckpts, args.mode, device)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"[soup]   SKIP ({e})")
        return "skip", float("nan")
    except Exception as e:  # noqa: BLE001 - keep the batch going, report the failure
        print(f"[soup]   FAIL ({type(e).__name__}: {e})")
        return "fail", float("nan")

    os.makedirs(out_dir, exist_ok=True)
    save_file(out_state, os.path.join(out_dir, "adapter_model.safetensors"))
    shutil.copy(os.path.join(ckpts[0], "adapter_config.json"), os.path.join(out_dir, "adapter_config.json"))
    print(f"[soup]   OK residual={res:.4f} -> {out_dir}")
    return "ok", res


def discover_runs(ckpt_root: str, experiments: list[str], datasets, seeds) -> list[str]:
    """Yield <exp>/<dataset>/{seed*,fold*} run dirs that contain real numeric checkpoints."""
    seed_filter = {str(s) for s in seeds} if seeds else None
    runs: list[str] = []
    for exp in experiments:
        exp_dir = os.path.join(ckpt_root, exp)
        if not os.path.isdir(exp_dir):
            print(f"[soup] WARNING: missing experiment dir {exp_dir}")
            continue
        ds_names = datasets or sorted(d for d in os.listdir(exp_dir) if os.path.isdir(os.path.join(exp_dir, d)))
        for ds in ds_names:
            run_globs = glob.glob(os.path.join(exp_dir, ds, "seed*")) + glob.glob(os.path.join(exp_dir, ds, "fold*"))
            for run_dir in sorted(run_globs):
                base = os.path.basename(run_dir)
                if base == "fold_ensemble":  # cross-fold soup output, not a training run
                    continue
                slot = base.replace("seed", "").replace("fold", "")  # numeric suffix of seed{N}/fold{N}
                if seed_filter and slot not in seed_filter:
                    continue
                if _numeric_checkpoints(run_dir):  # skips merged/ and other non-training dirs
                    runs.append(run_dir)
    return runs


# =============================================================================
# Cross-fold ensemble soup (bagging over the K-fold adapters)
# =============================================================================


def _fold_souped_dirs(ds_dir: str, souped_name: str) -> list[str]:
    """The per-fold souped adapter dirs (``fold*/<souped_name>``) under an <exp>/<dataset> dir."""
    dirs = []
    for fold_dir in glob.glob(os.path.join(ds_dir, "fold*")):
        if os.path.basename(fold_dir) == "fold_ensemble":
            continue
        cand = os.path.join(fold_dir, souped_name)
        if os.path.isdir(cand) and glob.glob(os.path.join(cand, "adapter_model*.safetensors")):
            dirs.append(cand)

    def _fold_idx(p: str) -> int:
        digits = os.path.basename(os.path.dirname(p))[len("fold") :]
        return int(digits) if digits.isdigit() else 0

    return sorted(dirs, key=_fold_idx)


def discover_fold_parents(ckpt_root: str, experiments: list[str], datasets) -> list[str]:
    """Yield <exp>/<dataset> dirs that hold per-fold subdirs to ensemble."""
    parents: list[str] = []
    for exp in experiments:
        exp_dir = os.path.join(ckpt_root, exp)
        if not os.path.isdir(exp_dir):
            print(f"[fold-soup] WARNING: missing experiment dir {exp_dir}")
            continue
        ds_names = datasets or sorted(d for d in os.listdir(exp_dir) if os.path.isdir(os.path.join(exp_dir, d)))
        for ds in ds_names:
            ds_dir = os.path.join(exp_dir, ds)
            if any(os.path.basename(f) != "fold_ensemble" for f in glob.glob(os.path.join(ds_dir, "fold*"))):
                parents.append(ds_dir)
    return parents


def soup_across_folds(ds_dir: str, args, device: str) -> tuple[str, float]:
    """Average the K per-fold souped adapters of one <exp>/<dataset> into a single bagged adapter.

    Inputs are the ``fold*/<out_name>`` adapters produced by the per-fold soup pass, selected by
    path — a fold ensemble has no trainer_state.json, so there is no metric to rank on.  Output goes
    to ``<ds_dir>/<ensemble_name>/<out_name>``.  Uses the same delta_svd averaging as the per-run
    soup, so the mean of ΔW=B·A is re-factored cleanly with no B_iA_j cross-terms.
    """
    tag = os.path.relpath(ds_dir, args.ckpt_root) if ds_dir.startswith(args.ckpt_root) else ds_dir
    out_dir = os.path.join(ds_dir, args.ensemble_name, args.out_name)
    if os.path.exists(os.path.join(out_dir, "adapter_model.safetensors")) and not args.overwrite:
        print(f"[fold-soup] SKIP {tag} (exists; --overwrite to redo)")
        return "skip", float("nan")

    fold_dirs = _fold_souped_dirs(ds_dir, args.out_name)
    if len(fold_dirs) < 2:
        print(f"[fold-soup] SKIP {tag} (found {len(fold_dirs)} fold adapter(s), need >=2; run the per-fold soup first)")
        return "skip", float("nan")
    print(f"[fold-soup] {tag}  <- {[os.path.basename(os.path.dirname(d)) for d in fold_dirs]}")
    try:
        _assert_compatible(fold_dirs)
        out_state, res = average_adapters(fold_dirs, args.mode, device)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"[fold-soup]   SKIP ({e})")
        return "skip", float("nan")
    except Exception as e:  # noqa: BLE001 - keep the batch going, report the failure
        print(f"[fold-soup]   FAIL ({type(e).__name__}: {e})")
        return "fail", float("nan")

    os.makedirs(out_dir, exist_ok=True)
    save_file(out_state, os.path.join(out_dir, "adapter_model.safetensors"))
    shutil.copy(os.path.join(fold_dirs[0], "adapter_config.json"), os.path.join(out_dir, "adapter_config.json"))
    print(f"[fold-soup]   OK residual={res:.4f} -> {out_dir}")
    return "ok", res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", help="experiment names under --ckpt_root to batch over")
    ap.add_argument("--run_dir", help="single seed dir (overrides --experiments)")
    ap.add_argument("--datasets", nargs="*", default=None, help="restrict to these datasets (default: all)")
    ap.add_argument("--seeds", nargs="*", default=None, help="restrict to these seeds (default: all)")
    ap.add_argument("--ckpt_root", default=CKPT_ROOT)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--strategy", choices=["last", "topk"], default="topk")
    ap.add_argument("--mode", choices=["delta_svd", "factor"], default="delta_svd")
    ap.add_argument("--metric", default="eval_clinical_mcc")
    ap.add_argument("--out_name", default="checkpoint-souped")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--across_folds",
        action="store_true",
        help="Ensemble mode: average each <exp>/<dataset>'s per-fold souped adapters "
        "(fold*/<out_name>) into <ensemble_name>/<out_name>. Run the per-fold soup first.",
    )
    ap.add_argument("--ensemble_name", default="fold_ensemble", help="output subdir for --across_folds")
    args = ap.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[soup] WARNING: CUDA unavailable, falling back to CPU")
        device = "cpu"

    if args.across_folds:
        if args.run_dir:
            parents = [args.run_dir]  # treat --run_dir as a single <exp>/<dataset> dir
        elif args.experiments:
            parents = discover_fold_parents(args.ckpt_root, args.experiments, args.datasets)
        else:
            ap.error("provide either --run_dir (an <exp>/<dataset> dir) or --experiments")
        print(f"[fold-soup] {len(parents)} dataset dir(s) | device={device} | mode={args.mode}")
        counts = {"ok": 0, "skip": 0, "fail": 0}
        for pd in parents:
            status, _ = soup_across_folds(pd, args, device)
            counts[status] += 1
        print(f"\n[fold-soup] done: {counts['ok']} ok, {counts['skip']} skipped, {counts['fail']} failed")
        return

    if args.run_dir:
        run_dirs = [args.run_dir]
    elif args.experiments:
        run_dirs = discover_runs(args.ckpt_root, args.experiments, args.datasets, args.seeds)
    else:
        ap.error("provide either --run_dir or --experiments")

    print(f"[soup] {len(run_dirs)} run(s) | device={device} | k={args.k} strategy={args.strategy} mode={args.mode}")
    counts = {"ok": 0, "skip": 0, "fail": 0}
    for rd in run_dirs:
        status, _ = soup_run(rd, args, device)
        counts[status] += 1
    print(f"\n[soup] done: {counts['ok']} ok, {counts['skip']} skipped, {counts['fail']} failed")


if __name__ == "__main__":
    main()
