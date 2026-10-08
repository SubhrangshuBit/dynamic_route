import argparse
import contextlib
import os
import random
import sys
import types

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Stub skips neurovfm/__init__.py, whose eager flash-attn/lightning imports need a GPU.
_pkg = types.ModuleType("neurovfm")
_pkg.__path__ = [os.path.join(ROOT, "baselines", "neurovfm")]
sys.modules.setdefault("neurovfm", _pkg)


def load_config():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.path.join(ROOT, "configs/vfm.yml"))
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for kv in args.overrides:
        k, v = kv.split("=", 1)
        v = yaml.safe_load(v)
        if isinstance(v, str):  # YAML 1.1 reads 3e-4 (no dot) as a string
            with contextlib.suppress(ValueError):
                v = float(v)
        cfg[k] = v
    for k in ("data_dir", "cache_dir", "out_dir", "result_dir"):
        cfg[k] = os.path.join(ROOT, cfg[k])
    return cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_name(cfg):
    return (
        cfg["ft_mode"]
        + (f"_sam{cfg['sam_rho']}" if cfg["sam_rho"] > 0 else "")
        + (f"_{cfg['tag']}" if cfg["tag"] else "")
    )


def run_dir(cfg, dataset, name=None):
    return os.path.join(
        cfg["out_dir"], name or run_name(cfg), dataset, f"seed{cfg['seed']}"
    )
