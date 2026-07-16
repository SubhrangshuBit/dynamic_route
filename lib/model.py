# coding=utf-8
"""Vision-language model loading with optional LoRA and vision component unfreezing."""

import random
import hashlib
import warnings
import contextlib

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from utils.io import print_lora_eval_config

# =============================================================================
# Suppress noisy library warnings
# =============================================================================


def _setup_warnings():
    warnings.filterwarnings("ignore", message=".*torchcodec.*")
    warnings.filterwarnings("ignore", message=".*torchvision.*")
    warnings.filterwarnings("ignore", message=".*TorchCodec.*")
    warnings.filterwarnings("ignore", message=".*torch_dtype.*")
    warnings.filterwarnings("ignore", message=".*TRANSFORMERS_CACHE.*")
    warnings.filterwarnings("ignore", message=".*use_cache.*")
    warnings.filterwarnings("ignore", message=".*video decoding.*")
    warnings.filterwarnings("ignore", message=".*deprecated.*video.*")
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module="transformers.video_processing_utils",
    )
    warnings.filterwarnings("ignore", category=UserWarning, module="transformers.video_utils")
    warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.utils.checkpoint")
    warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
    warnings.filterwarnings("ignore", category=DeprecationWarning)


_setup_warnings()


# =============================================================================
# LoRA target module resolution
# =============================================================================


def _expand_lora_targets(model, patterns: list) -> list:
    """
    Resolve target module patterns against the model's named modules.

    Patterns containing '*' are treated as glob wildcards where '*' matches
    exactly one dot-separated path segment (e.g. "visual.blocks.*.attn.qkv"
    expands to "visual.blocks.0.attn.qkv", "visual.blocks.1.attn.qkv", ...).
    Concrete names without '*' are passed through unchanged.

    Returns a deduplicated list of module name suffixes ready for LoraConfig.
    """
    import re

    all_names = [name for name, _ in model.named_modules() if name]
    resolved = []

    for pattern in patterns:
        if "*" not in pattern:
            resolved.append(pattern)
            continue

        # '*' -> match any single non-dot segment; anchor to name boundary
        regex_body = re.escape(pattern).replace(r"\*", "[^.]+")
        regex = re.compile(r"(?:(?<=\.)|^)" + regex_body + r"$")

        matched = [name for name in all_names if regex.search(name)]
        if matched:
            resolved.extend(matched)
        else:
            print(f"[LoRA] WARNING: no modules matched pattern '{pattern}' — keeping as-is")
            resolved.append(pattern)

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for name in resolved:
        if name not in seen:
            seen.add(name)
            deduped.append(name)

    print(f"[LoRA] Resolved {len(deduped)} target modules from {len(patterns)} patterns")
    return deduped


# =============================================================================
# Top-k layer selection
# =============================================================================

_TOP_K_ALGORITHMS = ("all", "random", "top-grads")


def _select_top_k_modules(
    modules: list,
    top_k: int | None,
    algo: str,
    seed: int,
    attr_path: str | None = None,
    disease: str | None = None,
) -> list:
    """
    Select up to *top_k* target modules from *modules* using *algo*.

    Args:
        modules:   Fully-resolved list of module name strings.
        top_k:     Maximum number of modules to keep.  None (or a value
                   >= len(modules)) means keep all.
        algo:      Selection algorithm.  One of:
                     "all"       - return all modules unchanged (default).
                     "random"    - draw top_k modules without replacement,
                                       using a fixed seed for reproducibility.
                     "top-grads" - keep modules whose layer index ranks in the
                                       top-k/bottom-k by grad_ratio, where grad_ratio
                                       = value / (value + Normal baseline)
                                       loaded from *attr_path*.
        seed:      Random seed for "random" algo.
        attr_path: Path to attr_results.pt.
        disease:   Disease label to select layers for (required for "top-grads").

    Returns:
        A (possibly shorter) deduplicated list of module names.
    """
    if algo not in _TOP_K_ALGORITHMS:
        raise ValueError(f"[LoRA] Unknown top_k_algo '{algo}'. " f"Valid options: {_TOP_K_ALGORITHMS}")

    if algo == "all" or top_k is None or top_k >= len(modules):
        if algo != "all" and top_k is not None:
            print(f"[LoRA] top_k={top_k} >= total modules ({len(modules)}); " "keeping all.")
        return modules

    if algo == "random":
        selected = random.Random(seed).sample(modules, top_k)
        # Preserve the original relative ordering for determinism in printing.
        order = {m: i for i, m in enumerate(modules)}
        selected = sorted(selected, key=lambda m: order[m])
        print(f"[LoRA] top_k={top_k}, algo=random -> selected {len(selected)} modules")
        return selected

    if algo == "top-grads":
        if not attr_path or not disease:
            raise ValueError("[LoRA] top-grads requires lora_attr_path and dataset_name in config")

        import re
        import pandas as pd

        data = torch.load(attr_path, map_location="cpu", weights_only=False)

        def _top_k_indices(grad_dict, cos_dict, k):
            rows = [
                {"disease": d, "layer": l, "value": v} for d, layers in grad_dict.items() for l, v in layers.items()
            ]
            df = pd.DataFrame(rows)
            normal = df[df.disease == "Normal"].set_index("layer")["value"]
            normal_values = df["layer"].map(normal)
            df["grad_ratio"] = df["value"] / (df["value"] + normal_values)
            # Per-layer cosine similarity between the disease-class gradient and the
            # Normal-class gradient (see compute_attr._cosine_vs_normal).
            df["cos_sim"] = df.apply(lambda r: cos_dict.get(r["disease"], {}).get(r["layer"], 1.0), axis=1)
            # Conflict-aware score: weight grad_ratio by (2 − cos_sim)
            # (cos -> +1) keep weight = 1, while layers whose disease gradient
            # conflicts with Normal (cos -> −1) are up-weighted toward ×3, so the
            # selection relatively favours the less-entangled (more discriminative)
            # layers and params.
            df["score"] = df["grad_ratio"] * (2.0 - df["cos_sim"])
            # NOTE:
            # Setting K automatically chooses max=k and min=k score layers
            scoring_var = "grad_ratio"
            return set(
                df[df.disease == disease].sort_values(scoring_var, ascending=False).head(k)["layer"].tolist()
            ) | set(df[df.disease == disease].sort_values(scoring_var, ascending=False).tail(k)["layer"].tolist())

        vis_top = _top_k_indices(data["visual_gradients"], data.get("visual_grad_cosine", {}), top_k)
        lang_top = _top_k_indices(data["lang_gradients"], data.get("lang_grad_cosine", {}), top_k)
        selected = []
        for mod in modules:
            m = re.search(r"visual\.blocks\.(\d+)\.", mod)
            if m:
                if int(m.group(1)) in vis_top:
                    selected.append(mod)
                continue
            m = re.search(r"language_model\.layers\.(\d+)\.", mod)
            if m:
                if int(m.group(1)) in lang_top:
                    selected.append(mod)
                continue
            # visual_merger and anything else: pruned

        print(f"[LoRA] top-grads: disease={disease}, top_k={top_k}")
        print(f"[LoRA]   Vision blocks selected: {sorted(vis_top)}")
        print(f"[LoRA]   Lang layers   selected: {sorted(lang_top)}")
        print(f"[LoRA]   Modules: {len(modules)} → {len(selected)}")
        return selected

    # Unreachable given the guard above, but keeps the function explicit.
    return modules


# =============================================================================
# Parameter freezing helpers
# =============================================================================


def freeze_all(model):
    """Freeze all model parameters."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_vision(model):
    """Unfreeze the visual encoder (model.visual), if present."""
    if hasattr(model, "visual"):
        for p in model.visual.parameters():
            p.requires_grad = True


def unfreeze_vision_merger(model):
    """Unfreeze the vision-to-language projection module, if present."""
    for name in [
        "multi_modal_projector",
        "vision_merger",
        "vision_proj",
        "visual_proj",
    ]:
        module = getattr(model, name, None)
        if module is not None:
            for p in module.parameters():
                p.requires_grad = True
            print(f"[model] Unfroze vision merger: {name}")
            break


# =============================================================================
# LoRA weight initialisation and gradient projection
# =============================================================================


def _get_lora_base_param(module):
    """Return the nn.Parameter for the frozen base weight (needed to pass to GatheredParameters)."""
    base = getattr(module, "base_layer", module)
    return getattr(base, "weight", None)


def _zero3_gather(params: list, modifier_rank=None):
    """Gather ZeRO-3 sharded params. modifier_rank=0 broadcasts writes; None is read-only. No-op without DeepSpeed."""
    try:
        import deepspeed

        return deepspeed.zero.GatheredParameters(params, modifier_rank=modifier_rank)
    except ImportError:
        return contextlib.nullcontext()


def _compute_svd_cache(model) -> dict:
    """
    Compute economy SVD of every LoRA base weight once and return a dict
    {module_name: (U, S, Vh)} stored on CPU.

    Shared between init_lora_weights and setup_lora_projection
    so that SVD is never computed twice per layer.  Tensors are kept on CPU
    to avoid holding large float32 matrices on the GPU during initialisation;
    they are moved to the appropriate device on demand when consumed.
    """
    try:
        from peft.tuners.lora.layer import LoraLayer
    except ImportError as exc:
        raise ImportError("peft is required for _compute_svd_cache") from exc

    cache = {}
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        w_param = _get_lora_base_param(module)
        if w_param is None:
            continue
        try:
            with _zero3_gather([w_param], modifier_rank=None):
                W0_f = w_param.data.float()
                U, S, Vh = torch.linalg.svd(W0_f, full_matrices=False)
                cache[name] = (U.cpu(), S.cpu(), Vh.cpu())
        except Exception as exc:
            print(f"[SVD cache] WARNING: SVD failed for '{name}' ({exc}); skipping")
    print(f"[SVD cache] Computed SVD for {len(cache)} LoRA modules")
    return cache


def init_lora_weights(model, mode: str = "default", svd_cache: dict | None = None) -> None:
    """
    Re-initialise all LoRA A/B matrices for every active adapter.

    default:      standard PEFT init — A ~ N(0,σ²), B = 0.
    column_space: A ← first-r right singular vectors of W_0 (largest singular values), B = 0.
    null_space:   A ← r vectors from the null space of W_0 (SVD near-zero singular vectors,
                  supplemented by the orthogonal complement via QR for wide matrices), B = 0.

    svd_cache: optional dict {module_name: (U, S, Vh)} from _compute_svd_cache.
               When provided, SVD is read from the cache instead of recomputed.
    """
    try:
        from peft.tuners.lora.layer import LoraLayer
    except ImportError as exc:
        raise ImportError("peft is required for init_lora_weights") from exc

    if mode not in ("default", "column_space", "null_space"):
        raise ValueError(f"init_lora_weights: unknown mode '{mode}'")

    def _fallback_default(A_param, B_param):
        with _zero3_gather([A_param, B_param], modifier_rank=0):
            torch.nn.init.kaiming_uniform_(A_param, a=5**0.5)
            torch.nn.init.zeros_(B_param)

    def _get_Vh(name, module, w_param):
        """Return Vh (full economy, float32, on w_param device) or None on failure."""
        if svd_cache and name in svd_cache:
            _, _, Vh = svd_cache[name]
            return Vh.to(device=A_param.device if w_param is None else w_param.device)
        if w_param is None:
            return None
        try:
            with _zero3_gather([w_param], modifier_rank=None):
                W0_f = w_param.data.float()
                _, _, Vh = torch.linalg.svd(W0_f, full_matrices=False)
            return Vh
        except Exception as exc:
            print(f"[LoRA init] WARNING: SVD failed for '{name}' ({exc})")
            return None

    def _get_SVh(name, module, w_param):
        """Return (S, Vh) (full economy, float32, on w_param device) or (None, None)."""
        if svd_cache and name in svd_cache:
            _, S, Vh = svd_cache[name]
            dev = A_param.device if w_param is None else w_param.device
            return S.to(device=dev), Vh.to(device=dev)
        if w_param is None:
            return None, None
        try:
            with _zero3_gather([w_param], modifier_rank=None):
                W0_f = w_param.data.float()
                _, S, Vh = torch.linalg.svd(W0_f, full_matrices=False)
            return S, Vh
        except Exception as exc:
            print(f"[LoRA init] WARNING: SVD failed for '{name}' ({exc})")
            return None, None

    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue

        w_param = _get_lora_base_param(module)

        for adapter_name in list(module.lora_A.keys()):
            A_param = module.lora_A[adapter_name].weight  # shape: r × d_in
            B_param = module.lora_B[adapter_name].weight  # shape: d_out × r
            r = A_param.shape[0]

            if mode == "default":
                _fallback_default(A_param, B_param)
                continue

            if mode == "column_space":
                Vh = _get_Vh(name, module, w_param)
                if Vh is None:
                    print(f"[LoRA init] WARNING: no SVD for '{name}'; falling back to default init")
                    _fallback_default(A_param, B_param)
                    continue
                A_init = Vh[:r, :].to(A_param.dtype)  # first-r right singular vectors (largest σ — row space of W_0)
                with _zero3_gather([A_param, B_param], modifier_rank=0):
                    with torch.no_grad():
                        A_param.copy_(A_init)
                        torch.nn.init.zeros_(B_param)
                continue

            if mode == "null_space":
                S, Vh = _get_SVh(name, module, w_param)
                if S is None:
                    print(f"[LoRA init] WARNING: no SVD for '{name}'; falling back to default init")
                    _fallback_default(A_param, B_param)
                    continue

                d_out = B_param.shape[0]
                d_in = A_param.shape[1]
                k = S.shape[0]
                eps = 1e-3
                tol = (S[0] * max(d_out, d_in) * eps) if S[0] > 0 else eps

                null_mask = S < tol
                null_vecs = Vh[null_mask]  # near-zero singular vectors

                # For wide matrices (d_in > d_out) recover the additional null space via complete QR.
                _QR_SIZE_LIMIT = 8192
                if d_in > k:
                    if d_in <= _QR_SIZE_LIMIT:
                        try:
                            Q, _ = torch.linalg.qr(Vh.T, mode="complete")  # d_in × d_in
                            extra_null = Q[:, k:].T  # (d_in - k) × d_in
                            null_vecs = torch.cat([null_vecs, extra_null], dim=0)
                        except Exception as exc:
                            print(
                                f"[LoRA init] WARNING: null-space QR failed for '{name}' ({exc}); using SVD null vectors only"
                            )
                    else:
                        print(
                            f"[LoRA init] '{name}': d_in={d_in} > QR size limit ({_QR_SIZE_LIMIT}); using SVD-only null space"
                        )

                n_null = null_vecs.shape[0]
                if n_null >= r:
                    A_init = null_vecs[:r]
                else:
                    non_null_vh = Vh[~null_mask]  # descending σ order
                    small_vecs = non_null_vh.flip(0)  # ascending σ order
                    n_needed = r - n_null
                    supplement = small_vecs[:n_needed]
                    A_init = torch.cat([null_vecs, supplement], dim=0) if n_null > 0 else supplement
                    if A_init.shape[0] < r:
                        print(
                            f"[LoRA init] WARNING: only {A_init.shape[0]}/{r} null-space vectors "
                            f"for '{name}'; falling back to default init"
                        )
                        _fallback_default(A_param, B_param)
                        continue

                with _zero3_gather([A_param, B_param], modifier_rank=0):
                    with torch.no_grad():
                        A_param.copy_(A_init[:r].to(A_param.dtype))
                        torch.nn.init.zeros_(B_param)
                continue

    print(f"[LoRA init] Completed weight initialisation (mode={mode})")


def _task_partition_id(task_name: str, task_set: list | None) -> tuple[int, int]:
    """(task_id, num_tasks), deterministic and communication-free.

    Primary path: canonical index of task_name in task_set (exact, collision-free).
    Fallback: stable SHA-1 hash into len(task_set) buckets for names not listed.
    """
    if not task_set:
        raise ValueError("[LoRA proj] task_partition requires lora_merge_task_set")
    T = len(task_set)
    if task_name in task_set:
        return task_set.index(task_name), T
    tid = int(hashlib.sha1(str(task_name).encode()).hexdigest(), 16) % T
    print(
        f"[LoRA proj] WARNING: '{task_name}' not in lora_merge_task_set; "
        f"hashed to band {tid}/{T} (collision possible)."
    )
    return tid, T


def _task_band_indices(task_id, num_tasks, rank, reserve_top_m=0, max_k=None):
    pool = list(range(reserve_top_m, rank))
    band = pool[task_id::num_tasks]  # disjoint across tasks
    if max_k is not None and len(band) > max_k:
        # keep max_k directions spread across the spectrum
        step = (len(band) - 1) / (max_k - 1) if max_k > 1 else 1
        band = [band[round(i * step)] for i in range(max_k)]
    return band


def setup_lora_projection(
    model,
    mode: str = "column_space",
    max_k: int | None = None,
    svd_cache: dict | None = None,
    task_partition: bool = False,
    task_name=None,
    task_set=None,
    reserve_top_m=0,
) -> None:
    """
    Register the SVD subspace buffers used to project the LoRA update step.
    For each LoRA layer this computes the SVD of the frozen base weight W_0 and
    stores the selected left/right singular vectors (U_k, Vh_k) as buffers on the
    module.  'project_lora_update' reads these buffers to confine the realised
    optimizer update Δ = θ_new − θ_old to the chosen subspace after every step

    Non-partition path: keep the top-k singular vectors, where k = min(rank(W_0),
    max_k).  column_space confines the update to that top-k subspace; null_space
    confines it to the complement.  max_k is therefore the sole control of the
    subspace size — keep it small enough that null_space leaves room to learn.

    Partition path (task_partition=True): each task gets a disjoint band of the
    shared basis (see _task_band_indices); mode is forced to column_space.

    svd_cache: optional {module_name: (U, S, Vh)} from _compute_svd_cache.
               When provided, SVD is read from the cache instead of recomputed.

    Stores cleanup metadata as model._lora_proj_cleanup so the projection-phase
    callback can free the buffers when the projected phase ends.
    """
    try:
        from peft.tuners.lora.layer import LoraLayer
    except ImportError as exc:
        raise ImportError("peft is required for setup_lora_projection") from exc

    if mode not in ("column_space", "null_space"):
        raise ValueError(f"Unknown projection mode '{mode}'")
    model._lora_proj_space = "column_space" if task_partition else mode

    cleanup_info = []  # [(module, buf_u_name, buf_vh_name), ...]

    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue

        w_param = _get_lora_base_param(module)

        # Obtain U, S, Vh — from cache or by computing SVD.
        if svd_cache and name in svd_cache:
            U, S, Vh = svd_cache[name]
            dev = w_param.device if w_param is not None else next(module.parameters()).device
            U = U.to(device=dev)
            S = S.to(device=dev)
            Vh = Vh.to(device=dev)
        elif w_param is not None:
            try:
                with _zero3_gather([w_param], modifier_rank=None):
                    W0_f = w_param.data.float()
                    U, S, Vh = torch.linalg.svd(W0_f, full_matrices=False)
            except Exception as exc:
                print(f"[LoRA proj] WARNING: SVD failed for '{name}' ({exc}); skipping")
                continue
        else:
            print(f"[LoRA proj] WARNING: no base weight for '{name}'; skipping")
            continue

        # Select the singular-vector indices to keep for this layer.
        R = S.shape[0]
        if task_partition:
            task_id, T = _task_partition_id(task_name, task_set)
            band = _task_band_indices(task_id, T, R, reserve_top_m=reserve_top_m, max_k=max_k)
            idx = torch.as_tensor(band, device=U.device, dtype=torch.long)
        else:
            # Keep the top-k directions; k is capped by max_k (the sole size knob).
            k = R if max_k is None else min(R, max_k)
            idx = torch.arange(k, device=U.device, dtype=torch.long)

        # Guard: column_space keeps only the top-k subspace, so a rank-r
        # adapter with r > k cannot be confined there — the extra r-k directions
        # seeded by column_space init leak into ΔW's row space and never receive a
        # projected gradient.  Require k >= r so init and projection agree.
        if model._lora_proj_space == "column_space" and module.lora_A:
            r_adapter = next(iter(module.lora_A.values())).weight.shape[0]
            assert idx.numel() >= r_adapter, (
                f"[LoRA proj] '{name}' selected {idx.numel()} < lora_r={r_adapter} directions; "
                f"lower reserve_top_m / task_count or raise max_k so the band can hold the adapter rank."
            )

        U_k = U[:, idx]  # top-k left singular vectors  (d_out × k)
        Vh_k = Vh[idx, :]  # top-k right singular vectors (k × d_in)

        buf_u = f"_proj_U_{name.replace('.', '_')}"
        buf_vh = f"_proj_Vh_{name.replace('.', '_')}"
        # Keep the SVD subspace in bf16 (halves its footprint) AND on CPU, held as
        # plain module attributes rather than registered buffers
        cpu_u = U_k.to(torch.bfloat16).cpu()
        cpu_vh = Vh_k.to(torch.bfloat16).cpu()
        try:
            cpu_u, cpu_vh = cpu_u.pin_memory(), cpu_vh.pin_memory()  # faster host->device copy
        except (RuntimeError, AssertionError):
            pass  # pinning unavailable (e.g. no CUDA host); fall back to pageable
        setattr(module, buf_u, cpu_u)
        setattr(module, buf_vh, cpu_vh)
        cleanup_info.append((module, buf_u, buf_vh))

    # Store cleanup metadata so the projection-phase callback can free buffers.
    model._lora_proj_cleanup = cleanup_info
    print(
        f"[LoRA proj] Registered projection subspaces for {len(cleanup_info)} LoRA layers "
        f"(mode={mode}, max_k={max_k}, task_partition={task_partition})"
    )


def snapshot_lora_parameters(model) -> dict:
    """
    Clone the current lora_A / lora_B weights so the *optimizer update* can be
    projected after the step (see 'project_lora_update').

    Must be called immediately before 'optimizer.step()' so the returned tensors
    are θ_old.  Returns a '{id(param): cloned_tensor}' map.  No-op (returns {})
    once the projection phase has ended and the SVD buffers have been freed.
    """
    cleanup = getattr(model, "_lora_proj_cleanup", None)
    if not cleanup:
        return {}

    snapshot: dict = {}
    for module, _buf_u, _buf_vh in cleanup:
        for adapter_name in list(module.lora_A.keys()):
            A_param = module.lora_A[adapter_name].weight
            B_param = module.lora_B[adapter_name].weight
            snapshot[id(A_param)] = A_param.data.detach().clone()
            snapshot[id(B_param)] = B_param.data.detach().clone()
    return snapshot


def project_lora_update(model, snapshot: dict) -> None:
    """
    Projected gradient descent applied to the *update step*.

    Standard PGD is "take an unconstrained step, then project the iterate back onto
    the feasible set".  Here the feasible set is the frozen-W_0 SVD subspace
    (A's rows → span(Vh_k), B's columns → span(U_k)).  Because that subspace is
    linear and θ_old already lies in it, projecting the updated parameters
    θ_new = θ_old + Δ is equivalent to θ_old + P(Δ): given θ_old (from
    'snapshot_lora_parameters') and the optimizer-updated θ_new, recover the
    realised update Δ = θ_new − θ_old, project it onto the subspace, and re-apply
    only the projected step θ = θ_old + P(Δ).

    Call once immediately after 'optimizer.step()'.  Uses the U_k / Vh_k buffers
    registered by 'setup_lora_projection' on each LoRA module, tracked via
    model._lora_proj_cleanup.  No-op once the projection phase has ended and the
    buffers have been freed.
    """
    cleanup = getattr(model, "_lora_proj_cleanup", None)
    if not cleanup or not snapshot:
        return

    for module, buf_u, buf_vh in cleanup:
        U_k = getattr(module, buf_u, None)
        Vh_k = getattr(module, buf_vh, None)
        if U_k is None or Vh_k is None:
            continue
        for adapter_name in list(module.lora_A.keys()):
            A_param = module.lora_A[adapter_name].weight  # r × d_in
            B_param = module.lora_B[adapter_name].weight  # d_out × r
            A_old = snapshot.get(id(A_param))
            B_old = snapshot.get(id(B_param))
            if A_old is None or B_old is None:
                continue
            with _zero3_gather([A_param, B_param], modifier_rank=0):
                with torch.no_grad():
                    # Compute in float32 (SVD buffers are float32) for stability,
                    # then cast back to the parameter dtype (typically bf16).
                    Vh = Vh_k.to(device=A_param.device, dtype=torch.float32)
                    U = U_k.to(device=B_param.device, dtype=torch.float32)
                    # Realised optimizer update Δ = θ_new − θ_old.
                    dA = A_param.data.float() - A_old.float()
                    dB = B_param.data.float() - B_old.float()
                    A_col = (dA @ Vh.T) @ Vh  # rows → span(Vh_k)
                    B_col = U @ (U.T @ dB)  # cols → span(U_k)
                    if model._lora_proj_space == "column_space":
                        dA_proj, dB_proj = A_col, B_col
                    elif model._lora_proj_space == "null_space":
                        dA_proj, dB_proj = dA - A_col, dB - B_col
                    else:
                        raise ValueError(f"model lora projection mode unknown: {model._lora_proj_space}")
                    A_param.copy_((A_old.float() + dA_proj).to(A_param.dtype))
                    B_param.copy_((B_old.float() + dB_proj).to(B_param.dtype))


def lora_subspace_penalty(model, normalize: bool = True) -> torch.Tensor:
    """
    Soft, differentiable replacement for hard project_lora_update

    Sum over all layers' squared Frobenius energe of delta W that violates the target:
        null_space -> energe inside the U_k/V_k subspace (push out)
        column_space -> energy outside the U_k/V_k subspace (push in)
    """
    cleanup = getattr(model, "_lora_proj_cleanup", None)
    if cleanup is None and hasattr(model, "module"):
        model = model.module  # unwrap deep-speed
        cleanup = getattr(model, "_lora_proj_cleanup", None)
    if not cleanup:
        return torch.zeros((), device=next(model.parameters()).device)
    mode = getattr(model, "_lora_proj_space", "null_space")

    total = None
    for module, buf_u, buf_vh in cleanup:
        U_k = getattr(module, buf_u, None)
        Vh_k = getattr(module, buf_vh, None)
        if U_k is None or Vh_k is None:
            continue
        for adapter in module.lora_A:
            A_param = module.lora_A[adapter].weight
            B_param = module.lora_B[adapter].weight
            with _zero3_gather([A_param, B_param], modifier_rank=None):
                A = A_param.float()
                B = B_param.float()
                s = float(module.scaling[adapter])
                Uk = U_k.to(A.device, torch.float32)
                Vk = Vh_k.to(A.device, torch.float32)
                AAt, BtB = A @ A.T, B.T @ B  # r x r
                Bk = Uk.T @ B  # k x r
                Ak = A @ Vk.T  # r x k
                full = (BtB * AAt).sum()
                pB = ((Bk.T @ Bk) * AAt).sum()  # column energy
                pA = (BtB * (Ak @ Ak.T)).sum()
                bad = (2.0 * full - pB - pA) if mode == "column_space" else (pB + pA)
                term = bad / (2.0 * full + 1e-12) if normalize else (s**2) * bad
                total = term if total is None else total + term
    if total is None:
        print("[LoRA proj] Total penalty is 0!")
        return torch.zeros((), device=next(model.parameters()).device)
    return total


# =============================================================================
# Model loading
# =============================================================================


def load_model(config: dict):
    """
    Load a vision-language model and processor from config.

    Supports optional LoRA (PEFT), and selective unfreezing of vision components.

    Args:
        config: Dict with keys:
            model_id, train_max_len, hf_read_token (opt), device_map (opt),
            use_lora (opt), lora_r, lora_alpha, lora_dropout, lora_target_modules,
            lora_init_mode (opt, "default"|"column_space"|"null_space"), lora_grad_projection (opt, bool),
            train_vision_encoder (opt), train_vision_merger (opt).

    Returns:
        (model, processor)
    """
    model_id = config["model_id"]
    train_max_len = config["train_max_len"]
    hf_read_token = config.get("hf_read_token")
    device_map = config.get("device_map", None)

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        token=hf_read_token,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        ignore_mismatched_sizes=True,
        attn_implementation=config.get("attn_implementation", "eager"),
    )
    processor = AutoProcessor.from_pretrained(model_id, token=hf_read_token)

    if config.get("use_lora", False):
        from peft import LoraConfig, get_peft_model

        raw_targets = config.get("lora_target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"])
        target_modules = _expand_lora_targets(model, raw_targets)
        target_modules = _select_top_k_modules(
            target_modules,
            top_k=config.get("lora_top_k", None),
            algo=config.get("lora_top_k_algo", "all"),
            seed=config.get("seed", 42),
            attr_path=config.get("lora_attr_path"),
            disease=config.get("dataset_name"),
        )

        print_lora_eval_config(config, target_modules)

        peft_kwargs = dict(
            r=config.get("lora_r", 8),
            lora_alpha=config.get("lora_alpha", 16),
            lora_dropout=config.get("lora_dropout", 0.05),
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        # Per-layer rank/alpha overrides (PEFT ≥ 0.7): e.g. give LM layers a
        # higher rank than vision encoder layers without separate configs.
        if config.get("lora_rank_pattern"):
            peft_kwargs["rank_pattern"] = config["lora_rank_pattern"]
        if config.get("lora_alpha_pattern"):
            peft_kwargs["alpha_pattern"] = config["lora_alpha_pattern"]

        peft_config = LoraConfig(**peft_kwargs)
        with _zero3_gather(list(model.parameters()), modifier_rank=0):
            model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

        lora_init_mode = config.get("lora_init_mode", "default")
        lora_grad_projection = config.get("lora_grad_projection", False)

        # Compute SVD once and share between init and hook registration so that
        # neither function has to recompute it for the same layer.
        needs_svd = lora_init_mode in ("column_space", "null_space") or lora_grad_projection
        svd_cache = _compute_svd_cache(model) if needs_svd else {}

        init_lora_weights(model, mode=lora_init_mode, svd_cache=svd_cache)

        if lora_grad_projection:
            lora_proj_space = config.get("lora_proj_space", "column_space")
            # max_k is the sole control of the kept-subspace size.  Keep it small so
            # null_space leaves directions to learn in (a huge value collapses it).
            lora_proj_max_k = config.get("lora_proj_max_k", 10)
            setup_lora_projection(
                model,
                mode=lora_proj_space,
                max_k=lora_proj_max_k,
                svd_cache=svd_cache,
                task_partition=config.get("lora_proj_task_partition", False),
                task_name=config.get("dataset_name"),
                task_set=config.get("lora_merge_task_set"),
                reserve_top_m=config.get("lora_proj_reserve_top_m", 0),
            )
        del svd_cache  # release CPU memory now that init and hooks are set up

    if config.get("train_vision_encoder", False):
        unfreeze_vision(model)
    if config.get("train_vision_merger", False):
        unfreeze_vision_merger(model)

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"Trainable parameters: {len(trainable)}\n{'=' * 50}")

    processor.model_max_length = train_max_len
    processor.padding_side = "right"
    for cfg in [model.config, getattr(model, "generation_config", None)]:
        if cfg is not None:
            cfg.pad_token_id = processor.tokenizer.pad_token_id
            cfg.eos_token_id = processor.tokenizer.eos_token_id
            cfg.bos_token_id = processor.tokenizer.bos_token_id

    return model, processor


if __name__ == "__main__":
    import os
    import tempfile

    # Synthetic LoRA-style module names (match regexes in _select_top_k_modules).
    _fake_modules = [
        "visual.blocks.0.attn.q_proj",
        "visual.blocks.1.attn.q_proj",
        "visual.blocks.2.attn.q_proj",
        "language_model.layers.0.self_attn.q_proj",
        "language_model.layers.1.self_attn.q_proj",
        "language_model.layers.2.self_attn.q_proj",
    ]

    print("--- _select_top_k_modules: algo=all ---")
    _out = _select_top_k_modules(_fake_modules, None, "all", seed=0)
    assert _out == _fake_modules, "all should return the full list unchanged"
    print(f"  kept {len(_out)} modules (ok)")

    print("--- _select_top_k_modules: algo=random ---")
    _out = _select_top_k_modules(_fake_modules, top_k=3, algo="random", seed=12345)
    assert len(_out) == 3 and set(_out) <= set(_fake_modules)
    _again = _select_top_k_modules(_fake_modules, top_k=3, algo="random", seed=12345)
    assert _out == _again, "random selection should be reproducible for the same seed"
    print(f"  sample: {_out}")

    print("--- _select_top_k_modules: algo=top-grads (temp attr file) ---")
    # Minimal attr_results-like payload: Normal baseline + Hemorrhage so that
    # head(top_k) ∩ tail(top_k) is non-empty for top_k=2 with three layers.
    # *_grad_cosine exercises the conflict-aware weighting grad_ratio·(2−cos_sim).
    _attr = {
        "visual_gradients": {
            "Normal": {0: 1.0, 1: 1.0, 2: 1.0},
            "Hemorrhage": {0: 4.0, 1: 2.0, 2: 1.0},
        },
        "lang_gradients": {
            "Normal": {0: 1.0, 1: 1.0, 2: 1.0},
            "Hemorrhage": {0: 4.0, 1: 2.0, 2: 1.0},
        },
        "visual_grad_cosine": {
            "Normal": {0: 1.0, 1: 1.0, 2: 1.0},
            "Hemorrhage": {0: 0.9, 1: -0.5, 2: 0.0},
        },
        "lang_grad_cosine": {
            "Normal": {0: 1.0, 1: 1.0, 2: 1.0},
            "Hemorrhage": {0: 0.9, 1: -0.5, 2: 0.0},
        },
    }
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as _tf:
        _path = _tf.name
    try:
        torch.save(_attr, _path)
        _out = _select_top_k_modules(
            _fake_modules,
            top_k=2,
            algo="top-grads",
            seed=0,
            attr_path=_path,
            disease="Hemorrhage",
        )
        assert isinstance(_out, list)
        assert all(m in _fake_modules for m in _out)
        print(f"  selected {len(_out)} modules (ok)")
    finally:
        os.unlink(_path)

    print("All _select_top_k_modules smoke checks passed.")
