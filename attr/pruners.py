# coding=utf-8
"""
TaLoS-LoRA: per-projection FIM calibration for LoRA adapter placement.

Computes a diagonal Fisher Information Matrix (FIM) score for each target
projection (W_Q, W_K, W_V, W_Out, etc.) by accumulating squared gradients
of the task loss over a calibration set. Uses R iterative rounds with
progressive sparsification to refine the estimates.

Output feeds two downstream uses:
  1. Projection selection (bottom-K% by FIM score get LoRA adapters).
  2. FIM-aligned LoRA-A initialization (least-sensitive input directions).

Usage:
    from attr.pruners import compute_projection_fim
    result = compute_projection_fim(model, target_suffixes, dataset,
                                    config, processor, n_samples=64,
                                    n_rounds=4, sparsity=0.7)
    # result keys: "projection_scores", "col_sensitivities", "frozen_set"
"""

import tempfile

import torch

from compute_attr import _build_batch, _run_sample


def _get_projection_params(model, target_suffixes: set) -> dict:
    """
    Map module_suffix → weight Parameter for each resolved target projection.

    Called on the base model (no PEFT prefix). Only modules whose full name
    exactly matches a suffix in target_suffixes and that have a .weight
    attribute are included.

    Returns:
        {suffix: nn.Parameter}
    """
    result = {}
    for name, module in model.named_modules():
        if name in target_suffixes and hasattr(module, "weight") and module.weight is not None:
            result[name] = module.weight
    return result


def compute_projection_fim(
    model,
    target_suffixes,
    dataset,
    config: dict,
    processor,
    n_samples: int = 64,
    n_rounds: int = 4,
    sparsity: float = 0.7,
) -> dict:
    """
    TaLoS-LoRA Stages 1+2: iterative per-projection FIM calibration.

    Reuses the same data pipeline as attr/compute_attr.py:
    _build_batch → _run_sample (actual ground-truth labels, not self-supervised).

    Iterative rounds (matching TaLoS's PaI schedule):
      Round r: freeze projections masked in rounds 1..(r-1), accumulate FIM
               for remaining projections, then freeze the bottom-(sparsity/R)%
               by round FIM score.

    FIM aggregated per projection P as SUM of squared gradients:
      s_P = Σ_{x in D} Σ_{j in P} (∂L/∂θ_j)²
    Using SUM (not mean) to capture total sensitivity burden.

    Column-wise sensitivities are also accumulated:
      col_sens_P[i] = Σ_{x} Σ_{j (rows)} (∂L/∂W_P[j,i])²
    Stored as (d_in,) tensors — memory-efficient alternative to the full
    (d_out, d_in) FIM matrix; used for FIM-aligned LoRA-A initialization.

    Args:
        model:           Base model (no LoRA). Must use attn_implementation="eager".
        target_suffixes: All resolved LoRA target module suffixes (from
                         _expand_lora_targets). These are the candidate projections.
        dataset:         MRIVideoDataset instance (training or validation split).
        config:          Training config dict (passed to _build_batch).
        processor:       Processor corresponding to the model.
        n_samples:       Total number of successful backward passes across all rounds.
        n_rounds:        Number of iterative refinement rounds (R=4 per TaLoS paper).
        sparsity:        Fraction of projections to freeze (K). 0.7 = 70% frozen,
                         30% will receive LoRA adapters. Suggested sweep: {0.5,0.7,0.8,0.9}.

    Returns:
        {
          "projection_scores":  {suffix: float},       for projection selection
          "col_sensitivities":  {suffix: Tensor(d_in)}, for LoRA-A init
          "frozen_set":         [suffix, ...],          projections that will NOT get LoRA
        }
    """
    model.eval()
    proj_params = _get_projection_params(model, set(target_suffixes))
    if not proj_params:
        raise RuntimeError(
            "[pruners] No target projections found in model. "
            "Check that target_suffixes match the base model's named_modules."
        )
    print(f"[pruners] Found {len(proj_params)} target projections for FIM calibration")

    # Freeze all parameters, then re-enable only target projection weights.
    for p in model.parameters():
        p.requires_grad_(False)
    for param in proj_params.values():
        param.requires_grad_(True)

    scores    = {s: 0.0 for s in proj_params}
    col_sens  = {
        s: torch.zeros(param.shape[1], dtype=torch.float32)
        for s, param in proj_params.items()
    }
    frozen_set: set = set()
    storage: dict = {}  # _run_sample signature requires a storage dict (we ignore hook data)

    n_per_round = max(1, n_samples // n_rounds)
    k_per_round = sparsity / n_rounds  # fraction of ALL projections to freeze per round

    for r in range(n_rounds):
        cumulative_target = (r + 1) * k_per_round
        print(
            f"[pruners] FIM round {r + 1}/{n_rounds} "
            f"({n_per_round} samples, cumulative freeze target: {cumulative_target:.1%})"
        )

        # Freeze projections masked in earlier rounds.
        for suffix in frozen_set:
            proj_params[suffix].requires_grad_(False)

        active = {s for s in proj_params if s not in frozen_set}
        round_scores = {s: 0.0 for s in active}
        round_col    = {s: torch.zeros_like(col_sens[s]) for s in active}
        n_ok = 0

        for idx in range(len(dataset)):
            if n_ok >= n_per_round:
                break
            example = dataset[idx]
            if example is None:
                continue

            with tempfile.TemporaryDirectory() as tmpdir:
                batch = _build_batch(example, config, processor, tmpdir)
                if batch is None:
                    continue
                ok = _run_sample(model, batch, storage)

            if not ok:
                continue

            for suffix in active:
                param = proj_params[suffix]
                if param.grad is not None:
                    g2 = param.grad.detach().float().pow(2)
                    round_scores[suffix] += g2.sum().item()
                    round_col[suffix]    += g2.sum(dim=0).cpu()

            n_ok += 1
            print(f"[pruners]   sample {n_ok}/{n_per_round} (dataset idx={idx})")

        for suffix in active:
            scores[suffix]   += round_scores[suffix]
            col_sens[suffix] += round_col[suffix]

        # Freeze the bottom-(k_per_round) fraction of ALL projections this round,
        # ranked by current-round FIM score among active projections only.
        ranked = sorted(active, key=lambda s: round_scores[s])  # ascending = least sensitive
        n_freeze = max(1, int(k_per_round * len(proj_params)))
        newly_frozen = ranked[:n_freeze]
        frozen_set.update(newly_frozen)
        print(
            f"[pruners]   Froze {len(newly_frozen)} this round "
            f"({len(frozen_set)} total frozen / {len(proj_params)} projections)"
        )

    # Restore no-grad state for all projection parameters.
    for param in proj_params.values():
        param.requires_grad_(False)

    print(
        f"[pruners] FIM calibration complete. "
        f"Frozen (will NOT get LoRA): {len(frozen_set)}/{len(proj_params)} projections. "
        f"Selected (WILL get LoRA): {len(proj_params) - len(frozen_set)} projections."
    )

    return {
        "projection_scores": scores,
        "col_sensitivities": col_sens,
        "frozen_set":        list(frozen_set),
    }
