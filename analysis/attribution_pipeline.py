#!/usr/bin/env python
# coding=utf-8
"""
Brain region attribution pipeline for Qwen3.5-4B radiology VLM.

Orchestrates the brain region attribution pipeline:
  1  — Sample 2 examples per disease from val splits → NACC_ATTR_DATA.json
  2  — Run mri_synthseg for cortical parcellation
  6  — Compute gradient attribution through vision encoder blocks
       (saves raw (n_layers, T, H_p, W_p) grad maps per sample)
  7  — Map parcellation onto saved grad maps to aggregate region scores
  8  — Rank layers per disease → layer_attribution.json

  Steps 3/4/5 (NIfTI mask generation and video projection) are kept in the
  codebase for reference but are no longer part of the default pipeline.
  The parcellation-to-gradient mapping in step 7 is more robust.

Usage:
    # CPU steps only (no GPU required):
    python analysis/attribution_pipeline.py --steps 1,2

    # GPU steps (requires CUDA + model weights):
    python analysis/attribution_pipeline.py --steps 6,7,8

    # Full pipeline:
    python analysis/attribution_pipeline.py --steps 1,2,6,7,8

    # Single step:
    python analysis/attribution_pipeline.py --steps 7

Options:
    --config PATH     Path to attribution_config.yml (default: same dir as script)
    --steps N,M,...   Comma-separated step numbers to run (default: all)
"""

import argparse
import json
import os
import sys

import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "attribution_config.yml")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    # Resolve relative paths against project root
    base = cfg.get("base_dir", ".")
    if not os.path.isabs(base):
        base = os.path.join(_ROOT, base)
    for key in [
        "eval_data_path", "dataset_base", "parcellation_dir",
        "roi_mask_dir", "roi_video_dir", "gradmaps_dir", "scores_raw_dir", "output_json",
    ]:
        if key in cfg and not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(_ROOT, cfg[key])
    return cfg


# ---------------------------------------------------------------------------
# Step runners
# ---------------------------------------------------------------------------

def run_step1(cfg: dict) -> list[dict]:
    print("\n" + "=" * 60)
    print("STEP 1 — Sample collection")
    print("=" * 60)
    from analysis.steps.step1_sample import build_eval_dataset, load_eval_dataset
    if os.path.exists(cfg["eval_data_path"]):
        print(f"[step1] NACC_ATTR_DATA.json already exists: {cfg['eval_data_path']}")
        return load_eval_dataset(cfg["eval_data_path"])
    return build_eval_dataset(
        base_dir=cfg["dataset_base"],
        n_normal=cfg.get("n_normal_per_disease", 5),
        n_abnormal=cfg.get("n_abnormal_per_disease", 5),
        seed=cfg.get("random_seed", 42),
        out_path=cfg["eval_data_path"],
    )


def run_step2(cfg: dict, eval_data: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("STEP 2 — SynthSeg parcellation")
    print("=" * 60)
    from analysis.steps.step2_synthseg import run_all_parcellations
    run_all_parcellations(
        eval_data=eval_data,
        out_dir=cfg["parcellation_dir"],
        freesurfer_home=cfg.get("freesurfer_home") or None,
        cpu=cfg.get("synthseg_cpu", True),
        threads=cfg.get("synthseg_threads", 4),
    )


def run_step3(cfg: dict, eval_data: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("STEP 3 — ROI mask generation")
    print("=" * 60)
    from analysis.steps.step3_roi_masks import generate_all_roi_masks
    generate_all_roi_masks(
        eval_data=eval_data,
        parcellation_dir=cfg["parcellation_dir"],
        out_dir=cfg["roi_mask_dir"],
    )


def run_step4(cfg: dict, eval_data: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("STEP 4 — Video ROI masks")
    print("=" * 60)
    from analysis.steps.step4_video_masks import build_all_video_roi_masks
    build_all_video_roi_masks(
        eval_data=eval_data,
        roi_mask_dir=cfg["roi_mask_dir"],
        parcellation_dir=cfg["parcellation_dir"],
        out_dir=cfg["roi_video_dir"],
        img_size=cfg.get("img_size", 128),
        num_slice=cfg.get("num_slice", 32),
        temporal_merge_size=cfg.get("temporal_merge_size", 2),
    )


def run_step5(cfg: dict, eval_data: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("STEP 5 — Patch-space ROI masks")
    print("=" * 60)
    from analysis.steps.step5_patch_masks import build_all_patch_masks
    build_all_patch_masks(
        eval_data=eval_data,
        roi_video_dir=cfg["roi_video_dir"],
        threshold=cfg.get("patch_threshold", 0.25),
    )


def run_step6(cfg: dict, eval_data: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("STEP 6 — Gradient attribution (saves raw grad maps)")
    print("=" * 60)
    from analysis.steps.step6_gradient import run_gradient_attribution
    run_gradient_attribution(
        eval_data=eval_data,
        gradmaps_dir=cfg["gradmaps_dir"],
        model_id=cfg.get("model_id", "Qwen/Qwen3.5-4B"),
        device=cfg.get("device", "cuda"),
        img_size=cfg.get("img_size", 128),
        num_slice=cfg.get("num_slice", 32),
        temporal_merge_size=cfg.get("temporal_merge_size", 2),
    )


def run_step7(cfg: dict, eval_data: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("STEP 7 — ROI attribution (map parcellation onto grad maps)")
    print("=" * 60)
    from analysis.steps.step7_roi_attribution import run_roi_attribution
    run_roi_attribution(
        eval_data=eval_data,
        gradmaps_dir=cfg["gradmaps_dir"],
        parcellation_dir=cfg["parcellation_dir"],
        out_dir=cfg["scores_raw_dir"],
        img_size=cfg.get("img_size", 128),
        num_slice=cfg.get("num_slice", 32),
        temporal_merge_size=cfg.get("temporal_merge_size", 2),
    )


def run_step8(cfg: dict, eval_data: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("STEP 8 — Layer selection")
    print("=" * 60)
    from analysis.steps.step8_layer_select import run_layer_selection
    run_layer_selection(
        eval_data=eval_data,
        scores_raw_dir=cfg["scores_raw_dir"],
        out_path=cfg["output_json"],
        model_id=cfg.get("model_id", "Qwen/Qwen3.5-4B"),
        top_k=cfg.get("top_k_layers", 5),
    )


STEP_RUNNERS = {
    1: run_step1,
    2: run_step2,
    3: run_step3,
    4: run_step4,
    5: run_step5,
    6: run_step6,
    7: run_step7,
    8: run_step8,
}

ALL_STEPS = [1, 2, 6, 7, 8]   # steps 3/4/5 retained for reference but not in default run


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(steps: list[int], cfg: dict) -> None:
    """
    Run the requested pipeline steps in order.

    Steps are idempotent: each checks whether its output already exists.
    Step 1 is always run first to ensure eval_data is loaded.
    """
    # Always load eval_data (step 1 is needed for all downstream steps)
    if 1 in steps:
        eval_data = run_step1(cfg)
    else:
        if not os.path.exists(cfg["eval_data_path"]):
            print(
                f"[pipeline] ERROR: {cfg['eval_data_path']} not found. "
                "Run step 1 first."
            )
            sys.exit(1)
        with open(cfg["eval_data_path"]) as f:
            eval_data = json.load(f)
        print(f"[pipeline] Loaded {len(eval_data)} eval records from {cfg['eval_data_path']}")

    for step in steps:
        if step == 1:
            continue  # already handled above
        runner = STEP_RUNNERS.get(step)
        if runner is None:
            print(f"[pipeline] WARNING: Unknown step {step}, skipping.")
            continue
        runner(cfg, eval_data)

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Brain region attribution pipeline for Qwen3.5-4B"
    )
    parser.add_argument(
        "--config",
        default=_DEFAULT_CONFIG,
        help=f"Path to attribution_config.yml (default: {_DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--steps",
        default=",".join(str(s) for s in ALL_STEPS),
        help="Comma-separated step numbers to run (default: all). "
             f"Available: {ALL_STEPS}",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    try:
        steps = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    except ValueError:
        print(f"[pipeline] ERROR: Invalid --steps argument: {args.steps!r}")
        sys.exit(1)

    invalid = [s for s in steps if s not in STEP_RUNNERS]
    if invalid:
        print(f"[pipeline] ERROR: Unknown steps: {invalid}. Valid: {list(STEP_RUNNERS.keys())}")
        sys.exit(1)

    # Sort steps to ensure correct execution order
    steps = sorted(set(steps))

    print(f"[pipeline] Running steps: {steps}")
    print(f"[pipeline] Config: {args.config}")
    print(f"[pipeline] Model: {cfg.get('model_id')}")
    print(f"[pipeline] Device: {cfg.get('device')}")

    run_pipeline(steps, cfg)


if __name__ == "__main__":
    main()
