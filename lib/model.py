# coding=utf-8
"""Vision-language model loading with optional LoRA and vision component unfreezing."""

import contextlib
import random
import warnings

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

        # '*' → match any single non-dot segment; anchor to name boundary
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
        top_k:     Maximum number of modules to keep.  ``None`` (or a value
                   >= len(modules)) means keep all.
        algo:      Selection algorithm.  One of:
                     ``"all"``       - return all modules unchanged (default).
                     ``"random"``    - draw *top_k* modules without replacement,
                                       using a fixed seed for reproducibility.
                     ``"top-grads"`` - keep modules whose layer index ranks in the
                                       top-k by grad_ratio (value / Normal baseline)
                                       for the given disease, loaded from *attr_path*.
        seed:      Random seed for ``"random"`` algo.
        attr_path: Path to ``attr_results.pt`` (required for ``"top-grads"``).
        disease:   Disease label to select layers for (required for ``"top-grads"``).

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
        print(f"[LoRA] top_k={top_k}, algo=random → selected {len(selected)} modules")
        return selected

    if algo == "top-grads":
        if not attr_path or not disease:
            raise ValueError("[LoRA] top-grads requires lora_attr_path and dataset_name in config")

        import re
        import pandas as pd

        data = torch.load(attr_path, map_location="cpu", weights_only=False)

        def _top_k_indices(grad_dict, k):
            rows = [
                {"disease": d, "layer": l, "value": v} for d, layers in grad_dict.items() for l, v in layers.items()
            ]
            df = pd.DataFrame(rows)
            normal = df[df.disease == "Normal"].set_index("layer")["value"]
            normal_values = df["layer"].map(normal)
            df["grad_ratio"] = df["value"] / (normal_values + df["layer"].map(normal))
            # NOTE: Returns the set of top-k max and min gradient ratio
            return set(
                df[df.disease == disease].sort_values("grad_ratio", ascending=False).head(k)["layer"].tolist()
            ) | set(df[df.disease == disease].sort_values("grad_ratio", ascending=False).tail(k)["layer"].tolist())

        vis_top = _top_k_indices(data["visual_gradients"], top_k)
        lang_top = _top_k_indices(data["lang_gradients"], top_k)
        # breakpoint()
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
        for m in selected:
            print(f"[LoRA]     {m}")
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


def _get_lora_base_weight(module) -> torch.Tensor | None:
    """Return W_0.data — must be called inside a _zero3_gather context under ZeRO-3."""
    p = _get_lora_base_param(module)
    return p.data if p is not None else None


def _zero3_gather(params: list, modifier_rank=None):
    """
    Context manager that gathers ZeRO-3 sharded parameters for the duration of the block.

    modifier_rank=None  → read-only gather (no parameter is modified).
    modifier_rank=0     → rank 0's writes are broadcast to all ranks on exit
                          (use when initialising / overwriting parameter data).

    Falls back to a no-op context when DeepSpeed is not installed.
    """
    try:
        import deepspeed

        return deepspeed.zero.GatheredParameters(params, modifier_rank=modifier_rank)
    except ImportError:
        return contextlib.nullcontext()


def init_lora_weights(model, mode: str = "default") -> None:
    """
    Re-initialise all LoRA A/B matrices for every active adapter.

    mode="default"      : standard PEFT init — A ~ N(0,σ²), B = 0.
    mode="column_space" : A ← last-r right singular vectors of W_0 (smallest
                          singular values), B = 0.  Places A in the low-variance
                          subspace of W_0 to minimise inter-task merging conflict.
    mode="null_space"   : A ← r vectors from the null space of W_0, B = 0.
                          For rank-deficient or wide matrices the null space is
                          computed exactly (SVD near-zero singular vectors, plus
                          the orthogonal complement of the row space via complete
                          QR for wide matrices with d_in ≤ 8192).  When the true
                          null space has fewer than r vectors, the deficit is
                          filled with the smallest-σ right singular vectors
                          (i.e. the vectors closest to the null space).  This
                          initialises the LoRA adapter in a direction that W_0
                          maps to zero, so the fine-tuning update begins
                          orthogonal to the pre-trained representation.
    """
    try:
        from peft.tuners.lora.layer import LoraLayer
    except ImportError as exc:
        raise ImportError("peft is required for init_lora_weights") from exc

    if mode not in ("default", "column_space", "null_space"):
        raise ValueError(f"init_lora_weights: unknown mode '{mode}'")

    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue

        w_param = _get_lora_base_param(module)

        for adapter_name in list(module.lora_A.keys()):
            A_param = module.lora_A[adapter_name].weight  # shape: r × d_in
            B_param = module.lora_B[adapter_name].weight  # shape: d_out × r
            r = A_param.shape[0]

            if mode == "default":
                # Gather A and B so ZeRO-3 ranks all see the written values.
                with _zero3_gather([A_param, B_param], modifier_rank=0):
                    torch.nn.init.kaiming_uniform_(A_param, a=5**0.5)
                    torch.nn.init.zeros_(B_param)
                continue

            # mode == "column_space" — gather W0 alongside A/B so the SVD sees
            # the full matrix on every rank, not just the local ZeRO-3 shard.
            if mode == "column_space":
                if w_param is None:
                    print(f"[LoRA init] WARNING: no base weight found for '{name}'; skipping column_space init")
                    with _zero3_gather([A_param, B_param], modifier_rank=0):
                        torch.nn.init.kaiming_uniform_(A_param, a=5**0.5)
                        torch.nn.init.zeros_(B_param)
                    continue

                with _zero3_gather([w_param, A_param, B_param], modifier_rank=0):
                    W0_f = w_param.data.float()
                    try:
                        _, _, Vh = torch.linalg.svd(W0_f, full_matrices=False)  # Vh: r_full × d_in
                    except Exception as exc:
                        print(f"[LoRA init] WARNING: SVD failed for '{name}' ({exc}); falling back to default init")
                        torch.nn.init.kaiming_uniform_(A_param, a=5**0.5)
                        torch.nn.init.zeros_(B_param)
                        continue

                    # Last r right singular vectors (smallest singular values)
                    A_init = Vh[-r:, :].to(A_param.dtype)  # r × d_in
                    with torch.no_grad():
                        A_param.copy_(A_init)
                        torch.nn.init.zeros_(B_param)
                continue

            # mode == "null_space" — initialise A with vectors that W_0 maps to
            # (near-)zero, so the adapter update starts orthogonal to the frozen
            # pre-trained representation.
            if mode == "null_space":
                if w_param is None:
                    print(f"[LoRA init] WARNING: no base weight found for '{name}'; skipping null_space init")
                    with _zero3_gather([A_param, B_param], modifier_rank=0):
                        torch.nn.init.kaiming_uniform_(A_param, a=5**0.5)
                        torch.nn.init.zeros_(B_param)
                    continue

                with _zero3_gather([w_param, A_param, B_param], modifier_rank=0):
                    W0_f = w_param.data.float()
                    d_out, d_in = W0_f.shape
                    try:
                        _, S, Vh = torch.linalg.svd(W0_f, full_matrices=False)  # Vh: k × d_in
                    except Exception as exc:
                        print(f"[LoRA init] WARNING: SVD failed for '{name}' ({exc}); falling back to default init")
                        torch.nn.init.kaiming_uniform_(A_param, a=5**0.5)
                        torch.nn.init.zeros_(B_param)
                        continue

                    k = S.shape[0]  # min(d_out, d_in)
                    # eps = torch.finfo(torch.float32).eps
                    eps = 1e-3
                    tol = (S[0] * max(d_out, d_in) * eps) if S[0] > 0 else eps

                    # Right singular vectors whose singular value is ~0 lie in the null space.
                    null_mask = S < tol
                    null_vecs = Vh[null_mask]  # shape: (n_near_zero, d_in)

                    # For wide matrices (d_in > d_out) the null space has dimension
                    # d_in - d_out, spanned by vectors orthogonal to the entire row
                    # space of W_0.  Recover via complete QR of Vh.T when feasible.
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
                        # Fill the deficit with the smallest-σ non-null vectors —
                        # these are closest to the null space among the remaining directions.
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
                            torch.nn.init.kaiming_uniform_(A_param, a=5**0.5)
                            torch.nn.init.zeros_(B_param)
                            continue

                    with torch.no_grad():
                        A_param.copy_(A_init[:r].to(A_param.dtype))
                        torch.nn.init.zeros_(B_param)
                continue

    print(f"[LoRA init] Completed weight initialisation (mode={mode})")


def register_gradient_projection_hooks(model, mode: str = "column_space") -> list:
    """
    Register backward hooks on every lora_A and lora_B parameter so that
    gradients are projected onto the row/column space of the frozen base weight
    W_0 at every backward pass.

    lora_A grad → projected onto row space of W_0  (Q from QR of W_0.T)
    lora_B grad → projected onto column space of W_0 (Q from QR of W_0)

    The Q matrices are computed once here and stored as module buffers so they
    are not recomputed at every step.

    Returns the list of hook handles (keep alive for the duration of training;
    call handle.remove() to deregister).
    """
    try:
        from peft.tuners.lora.layer import LoraLayer
    except ImportError as exc:
        raise ImportError("peft is required for register_gradient_projection_hooks") from exc

    handles = []

    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue

        w_param = _get_lora_base_param(module)
        if w_param is None:
            print(f"[LoRA proj] WARNING: no base weight for '{name}'; skipping projection hooks")
            continue

        # Read-only gather: we only need the full W_0 to compute Q; we never
        # write back to it.  Under ZeRO-3 without this, w_param.data is a
        # zero-filled local shard and the QR would be computed from garbage.
        try:
            with _zero3_gather([w_param], modifier_rank=None):
                W0_f = w_param.data.float()
                Q_col, R_col = torch.linalg.qr(W0_f)  # d_out × min(d_out, d_in)
                Q_row, R_row = torch.linalg.qr(W0_f.T)  # d_in  × min(d_out, d_in)
        except Exception as exc:
            print(f"[LoRA proj] WARNING: QR failed for '{name}' ({exc}); skipping")
            continue

        # Store as buffers keyed by a safe attr name so the closures can look up
        # the current tensor through the module — this way if the module is moved
        # with .to(device) after registration the hooks see the moved tensors.
        buf_col = f"_proj_Q_col_{name.replace('.', '_')}"
        buf_row = f"_proj_Q_row_{name.replace('.', '_')}"
        module.register_buffer(buf_col, Q_col, persistent=False)
        module.register_buffer(buf_row, Q_row, persistent=False)

        if mode not in ("column_space", "null_space"):
            raise ValueError("Unknown lora projection space")

        for adapter_name in list(module.lora_A.keys()):
            A_param = module.lora_A[adapter_name].weight  # r × d_in
            B_param = module.lora_B[adapter_name].weight  # d_out × r

            if mode == "column_space":

                def _make_A_hook(mod, bname):
                    def _hook(grad):
                        Q = getattr(mod, bname).to(dtype=grad.dtype, device=grad.device)
                        return grad @ Q @ Q.T

                    return _hook

                def _make_B_hook(mod, bname):
                    def _hook(grad):
                        Q = getattr(mod, bname).to(dtype=grad.dtype, device=grad.device)
                        return Q @ Q.T @ grad

                    return _hook

            else:  # null_space: project onto the orthogonal complement of row/column space

                def _make_A_hook(mod, bname):
                    def _hook(grad):
                        Q = getattr(mod, bname).to(dtype=grad.dtype, device=grad.device)
                        return grad - grad @ Q @ Q.T

                    return _hook

                def _make_B_hook(mod, bname):
                    def _hook(grad):
                        Q = getattr(mod, bname).to(dtype=grad.dtype, device=grad.device)
                        return grad - Q @ Q.T @ grad

                    return _hook

            if A_param.requires_grad:
                handles.append(A_param.register_hook(_make_A_hook(module, buf_row)))
            if B_param.requires_grad:
                handles.append(B_param.register_hook(_make_B_hook(module, buf_col)))

    print(f"[LoRA proj] Registered {len(handles)} gradient projection hooks")
    return handles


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
        import deepspeed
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
        with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
            model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

        lora_init_mode = config.get("lora_init_mode", "default")
        init_lora_weights(model, mode=lora_init_mode)

        if config.get("lora_grad_projection", False):
            # Attach handles to the model so they stay alive for the full training run.
            lora_proj_space = config.get("lora_proj_space", "column_space")
            model._lora_proj_hooks = register_gradient_projection_hooks(model, mode=lora_proj_space)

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
    _attr = {
        "visual_gradients": {
            "Normal": {0: 1.0, 1: 1.0, 2: 1.0},
            "Hemorrhage": {0: 4.0, 1: 2.0, 2: 1.0},
        },
        "lang_gradients": {
            "Normal": {0: 1.0, 1: 1.0, 2: 1.0},
            "Hemorrhage": {0: 4.0, 1: 2.0, 2: 1.0},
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
