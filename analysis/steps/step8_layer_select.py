# coding=utf-8
"""
Step 8 — Layer selection and attribution output.

Aggregates per-sample raw attribution scores (from step6) across samples of the
same disease, focuses on clinically expected primary regions (from brain_region_map),
and produces ranked layer lists per disease.

Output:
    results/attribution/layer_attribution.json

    Schema:
    {
      "metadata": {
        "model": "Qwen/Qwen3.5-4B",
        "n_samples_per_disease": 2,
        "n_layers": 24,
        ...
      },
      "results": {
        "Hemorrhage": {
          "top_layers_by_attribution": [23, 22, 19, 15, 10],
          "top_layers_by_discriminability": [23, 20, 18, 15, 12],
          "layer_scores": {"0": 0.12, ..., "23": 0.89},
          "layer_scores_std": {"0": 0.02, ..., "23": 0.05},
          "discriminability": {"0": 1.1, ..., "23": 3.4},
          "primary_regions": [...],
          "per_region_scores": {
            "hippocampus_L": {"mean": [0.1, ...], "std": [0.01, ...]}
          }
        }
      }
    }
"""

import json
import os
import sys
from datetime import datetime

import numpy as np

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
sys.path.insert(0, _ROOT)

from analysis.brain_region_map import DISEASE_REGION_MAP, SYNTHSEG_LABELS


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def load_raw_scores(
    eval_data: list[dict],
    scores_raw_dir: str = "results/attribution/scores_raw",
) -> list[dict]:
    """
    Load per-sample attribution results from .npz files.

    Falls back to building from eval_data if npz contains object arrays.
    Returns list of result dicts with at minimum:
        {"naccid", "disease", "layer_scores": {region: [L0..LN]}, "n_layers"}
    """
    results = []
    for record in eval_data:
        naccid = record.get("NACCID", record.get("ID", "UNKNOWN"))
        npz_path = os.path.join(scores_raw_dir, f"{naccid}.npz")
        if not os.path.exists(npz_path):
            print(f"[step8] WARNING: missing scores for {naccid}")
            continue
        try:
            data = np.load(npz_path, allow_pickle=True)
            result = data["result"].item()
            results.append(result)
        except Exception as e:
            print(f"[step8] WARNING: Cannot load {npz_path}: {e}")
    return results


def aggregate_by_disease(
    raw_results: list[dict],
) -> dict[str, dict]:
    """
    Group attribution results by disease.

    Returns:
        Dict: disease -> {
            "samples": [result_dict, ...],
            "n_layers": int,
            "regions": set[str],
        }
    """
    by_disease: dict[str, dict] = {}
    for result in raw_results:
        disease = result.get("disease", "Unknown")
        if disease not in by_disease:
            by_disease[disease] = {"samples": [], "n_layers": 0, "regions": set()}
        by_disease[disease]["samples"].append(result)
        by_disease[disease]["n_layers"] = max(
            by_disease[disease]["n_layers"], result.get("n_layers", 0)
        )
        by_disease[disease]["regions"].update(result.get("layer_scores", {}).keys())
    return by_disease


def compute_mean_layer_scores(
    samples: list[dict],
    regions: list[str],
    n_layers: int,
) -> dict[str, dict]:
    """
    Compute mean and std attribution score per layer for each region.

    Returns:
        Dict: region_name -> {"mean": [L0..LN], "std": [L0..LN]}
    """
    region_stats: dict[str, dict] = {}
    for region in regions:
        scores_per_sample = []
        for s in samples:
            layer_scores_region = s.get("layer_scores", {}).get(region, None)
            if layer_scores_region is not None:
                arr = np.array(layer_scores_region[:n_layers], dtype=np.float64)
                if len(arr) < n_layers:
                    arr = np.pad(arr, (0, n_layers - len(arr)))
                scores_per_sample.append(arr)
        if not scores_per_sample:
            mean = np.zeros(n_layers)
            std = np.zeros(n_layers)
        else:
            stacked = np.stack(scores_per_sample, axis=0)  # (n_samples, n_layers)
            mean = stacked.mean(axis=0)
            std = stacked.std(axis=0)
        region_stats[region] = {"mean": mean.tolist(), "std": std.tolist()}
    return region_stats


def compute_primary_region_scores(
    region_stats: dict[str, dict],
    primary_regions: list[str],
    n_layers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the mean (and std) attribution score per layer, averaged over the
    primary regions for a given disease.

    Returns:
        (mean_scores, std_scores): each (n_layers,) float64 array
    """
    means = []
    for r in primary_regions:
        if r in region_stats:
            means.append(np.array(region_stats[r]["mean"]))
    if not means:
        return np.zeros(n_layers), np.zeros(n_layers)
    stacked = np.stack(means, axis=0)  # (n_primary_regions, n_layers)
    return stacked.mean(axis=0), stacked.std(axis=0)


# ---------------------------------------------------------------------------
# Discriminability index
# ---------------------------------------------------------------------------

def compute_discriminability(
    disease_layer_scores: dict[str, np.ndarray],
    disease: str,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Discriminability of each layer for `disease` relative to other diseases:

        D_L = score_disease_L / (mean_other_diseases_L + eps)

    A high discriminability means this layer is more active for this disease
    relative to the others.
    """
    target = disease_layer_scores.get(disease)
    if target is None:
        return np.ones(0)

    other_scores = [
        v for d, v in disease_layer_scores.items() if d != disease
    ]
    if not other_scores:
        return target / (target.mean() + eps)

    other_mean = np.stack(other_scores, axis=0).mean(axis=0)  # (n_layers,)
    return target / (other_mean + eps)


# ---------------------------------------------------------------------------
# Main rank-and-write function
# ---------------------------------------------------------------------------

def rank_layers_per_disease(
    aggregated: dict[str, dict],
    top_k: int = 5,
) -> dict:
    """
    For each disease: compute per-layer attribution scores over primary regions,
    rank layers by raw attribution and by discriminability.

    Returns:
        Dict: disease -> full attribution stats dict.
    """
    all_primary_scores: dict[str, np.ndarray] = {}

    # First pass: compute per-disease mean over primary regions
    disease_results: dict[str, dict] = {}
    for disease, info in aggregated.items():
        samples = info["samples"]
        n_layers = info["n_layers"]
        all_regions = list(info["regions"])

        primary_regions = []
        if disease in DISEASE_REGION_MAP:
            for r in DISEASE_REGION_MAP[disease]["primary_regions"]:
                if r in SYNTHSEG_LABELS:
                    primary_regions.append(r)

        # Fall back to all available regions if none match
        used_primary = [r for r in primary_regions if r in all_regions] or all_regions

        region_stats = compute_mean_layer_scores(samples, all_regions, n_layers)
        primary_mean, primary_std = compute_primary_region_scores(
            region_stats, used_primary, n_layers
        )

        all_primary_scores[disease] = primary_mean

        disease_results[disease] = {
            "n_layers": n_layers,
            "n_samples": len(samples),
            "region_stats": region_stats,
            "primary_regions_used": used_primary,
            "primary_mean": primary_mean,
            "primary_std": primary_std,
        }

    # Second pass: compute discriminability using all-disease scores
    final: dict[str, dict] = {}
    for disease, dr in disease_results.items():
        n_layers = dr["n_layers"]
        primary_mean = dr["primary_mean"]
        discriminability = compute_discriminability(all_primary_scores, disease)

        # Rank by attribution (higher = more active)
        top_attr = list(np.argsort(-primary_mean)[:top_k].astype(int))
        # Rank by discriminability
        if len(discriminability) == n_layers:
            top_disc = list(np.argsort(-discriminability)[:top_k].astype(int))
        else:
            top_disc = top_attr

        final[disease] = {
            "top_layers_by_attribution": top_attr,
            "top_layers_by_discriminability": top_disc,
            "layer_scores": {str(L): float(primary_mean[L]) for L in range(n_layers)},
            "layer_scores_std": {
                str(L): float(dr["primary_std"][L]) for L in range(n_layers)
            },
            "discriminability": {
                str(L): float(discriminability[L]) if len(discriminability) > L else 1.0
                for L in range(n_layers)
            },
            "primary_regions": dr["primary_regions_used"],
            "n_samples": dr["n_samples"],
            "per_region_scores": {
                r: {
                    "mean": dr["region_stats"][r]["mean"],
                    "std": dr["region_stats"][r]["std"],
                }
                for r in dr["primary_regions_used"]
                if r in dr["region_stats"]
            },
        }

    return final


def write_layer_attribution_json(
    results: dict,
    model_id: str = "Qwen/Qwen3.5-4B",
    n_samples_per_disease: int = 2,
    out_path: str = "results/attribution/layer_attribution.json",
) -> None:
    """Write final layer attribution JSON with metadata."""
    n_layers = max(
        (len(v["layer_scores"]) for v in results.values()), default=0
    )
    output = {
        "metadata": {
            "model": model_id,
            "n_samples_per_disease": n_samples_per_disease,
            "n_layers": n_layers,
            "patch_size": 16,
            "frame_size": 128,
            "generated_at": datetime.now().isoformat(),
        },
        "results": results,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, cls=_NumpyEncoder)
    print(f"[step8] Wrote layer attribution to {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_layer_selection(
    eval_data: list[dict],
    scores_raw_dir: str = "results/attribution/scores_raw",
    out_path: str = "results/attribution/layer_attribution.json",
    model_id: str = "Qwen/Qwen3.5-4B",
    top_k: int = 5,
) -> dict:
    """
    Load raw scores, aggregate, rank layers, and write JSON.

    Returns the results dict.
    """
    raw_results = load_raw_scores(eval_data, scores_raw_dir=scores_raw_dir)
    if not raw_results:
        print("[step8] ERROR: No raw scores found. Run step 6 first.")
        return {}

    by_disease = aggregate_by_disease(raw_results)
    ranked = rank_layers_per_disease(by_disease, top_k=top_k)
    write_layer_attribution_json(
        results=ranked,
        model_id=model_id,
        n_samples_per_disease=2,
        out_path=out_path,
    )
    return ranked


if __name__ == "__main__":
    eval_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/naccqa/NACC_ATTR_DATA.json"
    scores_dir = sys.argv[2] if len(sys.argv) > 2 else "results/attribution/scores_raw"
    out_path   = sys.argv[3] if len(sys.argv) > 3 else "results/attribution/layer_attribution.json"

    with open(eval_path) as f:
        eval_data = json.load(f)

    run_layer_selection(eval_data, scores_raw_dir=scores_dir, out_path=out_path)
