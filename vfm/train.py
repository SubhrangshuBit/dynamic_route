import json
import math
import os
import time

import torch
import torch.nn.functional as F
import yaml

from vfm import load_config, run_dir, seed_everything
from vfm.data import build_table, get_loader
from vfm.evaluate import fit_offsets, predict, score, select_score
from vfm.model import Model


def loss_fn(logits, labels, weights):
    losses = [
        F.cross_entropy(
            l.float(), labels[:, i], weight=weights[i], ignore_index=-1
        )
        for i, l in enumerate(logits)
        if (labels[:, i] >= 0).any()
    ]
    return sum(losses) / len(losses)


def class_weights(table):
    ys = torch.tensor(
        [s["labels"] for s in table["studies"] if s["split"] == "train"]
    )
    out = []
    for i, c in enumerate(table["classes"]):
        n = (
            torch.bincount(ys[:, i][ys[:, i] >= 0], minlength=len(c))
            .float()
            .clamp(min=1)
        )
        out.append((n.sum() / (len(c) * n)).cuda())
    return out


def asam_perturb(params, rho, eta=0.01):
    """
    ASAM (Kwon et al., 2021) ascent step, for merging-aware fine-tuning by Lee et al. (ICLR 2025).
    """
    params = [p for p in params if p.grad is not None]
    with torch.no_grad():
        t = [p.abs() + eta for p in params]
        norm = (
            torch.norm(
                torch.stack([(ti * p.grad).norm() for ti, p in zip(t, params)])
            )
            + 1e-12
        )
        eps = [(p, rho * ti * ti * p.grad / norm) for ti, p in zip(t, params)]
        for p, e in eps:
            p.add_(e)
    return eps


def talos_mask(model, loader, weights, cfg):
    """
    TaLoS (Iurada et al., ICLR 2025): train only the backbone weights with the lowest Fisher sensitivity.
    """
    params = {n: p for n, p in model.vit.named_parameters() if p.requires_grad}
    fisher = {n: torch.zeros_like(p) for n, p in params.items()}
    for i, batch in enumerate(loader):
        if i == cfg["talos_batches"]:
            break
        if batch is None:
            continue
        model.zero_grad()
        loss_fn(model(batch), batch["labels"].cuda(), weights).backward()
        for n, p in params.items():
            fisher[n] += p.grad.float() ** 2
    model.zero_grad()
    scores = torch.cat([f.flatten() for f in fisher.values()])
    thr = scores.kthvalue(
        max(1, int((1 - cfg["talos_sparsity"]) * len(scores)))
    ).values
    return {n: fisher[n] <= thr for n in params}, {
        n: p.detach().clone() for n, p in params.items()
    }


def main():
    cfg = load_config()
    seed_everything(cfg["seed"])
    name, mode = cfg["dataset"], cfg["ft_mode"]
    table = build_table(cfg, name)
    out = run_dir(cfg, name)
    os.makedirs(out, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yml"), "w"))

    model = Model(cfg, [len(c) for c in table["classes"]]).cuda()
    frozen_head = mode != "head" and cfg["freeze_head"]
    if mode != "head":
        model.head.load_state_dict(
            torch.load(
                os.path.join(run_dir(cfg, name, cfg["head_run"]), "head.pt")
            )
        )
        model.head.requires_grad_(not frozen_head)

    loaders = {
        s: get_loader(cfg, table, s, shuffle=s == "train")
        for s in ("train", "val", "test")
    }
    weights = class_weights(table)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {
            "params": [p for p in model.head.parameters() if p.requires_grad],
            "lr": cfg["head_lr"],
        },
        {
            "params": [p for p in model.vit.parameters() if p.requires_grad],
            "lr": cfg["backbone_lr"],
        },
    ]
    opt = torch.optim.AdamW(
        [g for g in groups if g["params"]], weight_decay=cfg["weight_decay"]
    )
    total = cfg["epochs"] * len(loaders["train"])
    warm = max(1, int(cfg["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warm)
        * 0.5
        * (1 + math.cos(math.pi * min(1.0, s / total))),
    )
    mask = (
        talos_mask(model, loaders["train"], weights, cfg)
        if mode == "talos"
        else None
    )
    print(
        f"{name} | {mode} | variables={len(table['variables'])} | trainable={sum(p.numel() for p in params):,}",
        flush=True,
    )

    best, log = -math.inf, []
    for epoch in range(cfg["epochs"]):
        model.train()
        model.vit.train(mode != "head")
        model.head.train(not frozen_head)
        t0, tot, n = time.time(), 0.0, 0
        for batch in loaders["train"]:
            if batch is None:
                continue
            labels = batch["labels"].cuda()
            loss = loss_fn(model(batch), labels, weights)
            loss.backward()
            if cfg["sam_rho"] > 0:
                eps = asam_perturb(params, cfg["sam_rho"])
                opt.zero_grad()
                loss_fn(model(batch), labels, weights).backward()
                with torch.no_grad():
                    for p, e in eps:
                        p.sub_(e)
            # torch.nn.utils.clip_grad_norm_(params, 1.0) NOTE: https://kolachalamalab.slack.com/archives/C07MXQJ3M4L/p1790787328949059
            opt.step()
            opt.zero_grad()
            sched.step()
            if mask:
                with torch.no_grad():
                    for n_, p in model.vit.named_parameters():
                        if n_ in mask[0]:
                            p.copy_(torch.where(mask[0][n_], p, mask[1][n_]))
            tot, n = tot + loss.item(), n + 1

        val_out = predict(model, loaders["val"])
        val = score(*val_out, table)
        s = select_score(val, cfg)
        entry = {
            "epoch": epoch,
            "loss": tot / max(n, 1),
            "val": val["summary"],
            "sec": round(time.time() - t0),
        }
        if s > best:
            best = s
            torch.save(model.head.state_dict(), os.path.join(out, "head.pt"))
            torch.save(model.task_vector(), os.path.join(out, "delta.pt"))
            offsets = fit_offsets(*val_out) if cfg["tune_cutoff"] else None
            test_out = predict(model, loaders["test"])
            test = score(*test_out, table, offsets)
            json.dump(
                {
                    "epoch": epoch,
                    "val": val,
                    "test": test,
                    "test_argmax": score(*test_out, table),
                    "offsets": offsets,
                },
                open(os.path.join(out, "metrics.json"), "w"),
                indent=1,
            )
            entry["test"] = test["summary"]
        log.append(entry)
        print(json.dumps(entry), flush=True)
    json.dump(log, open(os.path.join(out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
