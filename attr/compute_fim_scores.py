# coding=utf-8
"""
Compute per-disease, per-projection FIM scores for TaLoS-LoRA layer selection.

Mirrors compute_attr.py: loads a single unified JSON, groups samples by disease,
runs iterative FIM calibration for each disease, and stores all results in one file.

Run BEFORE training. Output feeds lora_top_k_algo="talos-lora" in train_config.yml.

Usage:
    python attr/compute_fim_scores.py \\
        train_config.yml \\
        dataset/naccqa/NACC_ATTR_DATA.json \\
        dataset/fim_scores/all_diseases_fim.pt \\
        0.7 \\   # sparsity K: fraction of projections to freeze
        64  \\   # n_samples (total across all rounds, per disease)
        4        # n_rounds R (default: 4)

Args (positional):
    config_path   Path to YAML training config.
    json_path     Path to unified dataset JSON containing all diseases.
    out_path      Where to save the per-disease FIM score dict (.pt file).
    sparsity      Fraction of projections to FREEZE (K). Default: 0.7.
    n_samples     Total backward passes per disease across all rounds. Default: 64.
    n_rounds      Iterative rounds (R). Default: 4.

Output file format (torch.save):
    {
      "projection_scores":  {disease: {module_suffix: float}},
      "col_sensitivities":  {disease: {module_suffix: Tensor(d_in,)}},
      "frozen_set":         {disease: [module_suffix, ...]},
    }
Then in train_config.yml:
    lora_top_k_algo: "talos-lora"
    lora_attr_path:  "dataset/fim_scores/all_diseases_fim.pt"
    lora_sparsity:   0.7
"""

import json
import os
import sys
from collections import defaultdict

import torch
import yaml
from torch.utils.data import Subset

from lib.model import load_model, _expand_lora_targets
from lib.dataset import RadiologyDataset
from lib.trainer import MRIVideoDataset
from pruners import compute_projection_fim
from utils.io import seed_everything


def main(config_path, json_path, out_path, sparsity, n_samples, n_rounds):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    seed_everything(config.get("seed", 42))

    # Override for calibration: no LoRA, eager attention (required for backward hooks).
    calib_config = {
        **config,
        "use_lora": False,
        "attn_implementation": "eager",
    }

    print(f"[fim] Loading base model: {config['model_id']}")
    model, processor = load_model(calib_config)
    model.eval()

    # Resolve target module suffixes — same set that would receive LoRA adapters.
    raw_targets = config.get("lora_target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"])
    target_suffixes = _expand_lora_targets(model, raw_targets)
    print(f"[fim] Resolved {len(target_suffixes)} target suffixes")

    # Build full calibration dataset — same pipeline as compute_attr.py.
    print(f"[fim] Loading unified dataset: {json_path}")
    raw_dataset   = RadiologyDataset(json_path)
    video_dataset = MRIVideoDataset(raw_dataset, config, processor)
    print(f"[fim] Dataset size: {len(video_dataset)} samples")

    # Group dataset indices by disease, mirroring compute_attr.py's id_to_disease logic.
    with open(json_path) as f:
        raw_records: list[dict] = json.load(f)
    id_to_disease: dict[str, str] = {
        r.get("ID", r.get("NACCID", "")): r.get("disease", "unknown")
        for r in raw_records
    }

    disease_indices: dict[str, list[int]] = defaultdict(list)
    for i, record in enumerate(raw_dataset.data):
        sample_id = record.get("ID", record.get("NACCID", ""))
        disease   = id_to_disease.get(sample_id, "unknown")
        disease_indices[disease].append(i)

    diseases = sorted(disease_indices)
    print(f"[fim] Found {len(diseases)} diseases: {diseases}")
    for d, idxs in sorted(disease_indices.items()):
        print(f"[fim]   {d}: {len(idxs)} samples")

    # Signal-first structure mirrors compute_attr.py:
    #   results["projection_scores"][disease][suffix]
    #   results["col_sensitivities"][disease][suffix]
    #   results["frozen_set"][disease]
    results: dict[str, dict] = {
        "projection_scores": {},
        "col_sensitivities": {},
        "frozen_set":        {},
    }

    for disease in diseases:
        idxs = disease_indices[disease]
        print(f"\n[fim] ── Disease: {disease} ({len(idxs)} samples) ──")

        disease_dataset = Subset(video_dataset, idxs)

        # Re-enable gradients on all parameters before each disease run;
        # compute_projection_fim will selectively manage requires_grad internally.
        for p in model.parameters():
            p.requires_grad_(True)

        print(
            f"[fim] Starting FIM calibration: "
            f"sparsity={sparsity:.1%}, n_samples={n_samples}, n_rounds={n_rounds}"
        )
        disease_result = compute_projection_fim(
            model=model,
            target_suffixes=target_suffixes,
            dataset=disease_dataset,
            config=config,
            processor=processor,
            n_samples=n_samples,
            n_rounds=n_rounds,
            sparsity=sparsity,
        )

        results["projection_scores"][disease] = disease_result["projection_scores"]
        results["col_sensitivities"][disease] = disease_result["col_sensitivities"]
        results["frozen_set"][disease]        = disease_result["frozen_set"]

        scores = disease_result["projection_scores"]
        frozen = set(disease_result["frozen_set"])
        print(f"\n[fim] Top 10 projections by FIM score (high = sensitive = will be frozen):")
        for suffix, sc in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]:
            tag = "FROZEN" if suffix in frozen else "LoRA"
            print(f"  [{tag}]  {sc:.4f}  {suffix}")
        print(f"[fim] Bottom 10 projections by FIM score (low = least sensitive = get LoRA):")
        for suffix, sc in sorted(scores.items(), key=lambda x: x[1])[:10]:
            tag = "FROZEN" if suffix in frozen else "LoRA"
            print(f"  [{tag}]  {sc:.4f}  {suffix}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(results, out_path)
    print(f"\n[fim] Saved per-disease FIM scores ({len(diseases)} diseases) → {out_path}")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "train_config.yml"
    json_path   = sys.argv[2] if len(sys.argv) > 2 else "dataset/naccqa/NACC_ATTR_DATA.json"
    out_path    = sys.argv[3] if len(sys.argv) > 3 else "dataset/attributions/all_diseases_fim.pt"
    sparsity    = float(sys.argv[4]) if len(sys.argv) > 4 else 0.7
    n_samples   = int(sys.argv[5])   if len(sys.argv) > 5 else 64
    n_rounds    = int(sys.argv[6])   if len(sys.argv) > 6 else 4

    main(config_path, json_path, out_path, sparsity, n_samples, n_rounds)
