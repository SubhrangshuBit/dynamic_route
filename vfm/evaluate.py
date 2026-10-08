import json
import os
import warnings

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from vfm import load_config, run_dir
from vfm.data import build_table, get_loader
from vfm.merge import merge
from vfm.model import Head, Model

warnings.filterwarnings("ignore")
METRICS = ("bacc", "f1", "auroc", "nll")


def bacc(y, pred):
    return float(np.mean([(pred[y == k] == k).mean() for k in np.unique(y)]))


def auroc(y, p):
    """Macro one-vs-rest over the classes present in y (equals the binary AUROC for 2 classes)."""
    s = [roc_auc_score(y == k, p[:, k]) for k in range(p.shape[1]) if 0 < (y == k).sum() < len(y)]
    return float(np.mean(s)) if s else float("nan")


def nll(y, p):
    """Class-balanced negative log-likelihood."""
    return float(np.mean([-np.log(p[y == k, k] + 1e-12).mean() for k in np.unique(y)]))


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        if batch is None:
            continue
        probs.append([o.float().softmax(-1).cpu() for o in model(batch)])
        labels.append(batch["labels"])
    return [torch.cat(p) for p in zip(*probs)], torch.cat(labels)


def score(probs, labels, table, offsets=None):
    """Per-variable metrics; bacc/f1 take the argmax of log-probs shifted by per-variable `offsets`."""
    res = {}
    for i, var in enumerate(table["variables"]):
        m = labels[:, i] >= 0
        y, p = labels[m, i].numpy(), probs[i][m].numpy()
        if len(y):
            pred = (np.log(p + 1e-12) + (offsets[i] if offsets else 0)).argmax(1)
            res[var] = {"n": len(y), "bacc": bacc(y, pred), "f1": f1_score(y, pred, average="macro"),
                        "auroc": auroc(y, p), "nll": nll(y, p)}
    summary = {k: float(np.nanmean([r[k] for r in res.values()])) for k in METRICS}
    return {"summary": summary, "variables": res}


def fit_offsets(probs, labels):
    """Per-variable log-prob offsets that maximise balanced accuracy on (probs, labels), by coordinate ascent."""
    out = []
    for i, p in enumerate(probs):
        m = labels[:, i] >= 0
        y, lp = labels[m, i].numpy(), np.log(p[m].numpy() + 1e-12)
        b = np.zeros(lp.shape[1])
        for _ in range(3 if len(np.unique(y)) > 1 else 0):
            for c in range(1, lp.shape[1]):
                # sample j is predicted c iff b[c] > t[j]
                t = np.unique(np.delete(lp + b, c, 1).max(1) - lp[:, c])
                cand = np.r_[t[0] - 1, (t[:-1] + t[1:]) / 2, t[-1] + 1]
                accs = np.array([bacc(y, (lp + np.r_[b[:c], v, b[c + 1:]]).argmax(1)) for v in cand])
                if accs.max() > bacc(y, (lp + b).argmax(1)) + 1e-9:
                    best = cand[np.isclose(accs, accs.max())]
                    b[c] = best[np.abs(best - b[c]).argmin()]
        out.append(b.tolist())
    return out


def select_score(res, cfg):
    """Higher is better: select_metric over variables, weighted by labelled studies if select_weighted."""
    m = cfg["select_metric"]
    r = [v for v in res["variables"].values() if not np.isnan(v[m])]
    s = np.average([v[m] for v in r], weights=[v["n"] for v in r] if cfg["select_weighted"] else None)
    return -s if m == "nll" else s


def main():
    cfg = load_config()
    run = cfg["merge_runs"]
    cfg["ft_mode"] = "head"
    tables = {d: build_table(cfg, d) for d in cfg["datasets"]}
    model = Model(cfg, [2]).cuda()
    heads, tvs, loaders = {}, {}, {}
    for d in cfg["datasets"]:
        out = run_dir(cfg, d, run)
        heads[d] = Head([len(c) for c in tables[d]["classes"]]).cuda()
        heads[d].load_state_dict(torch.load(os.path.join(out, "head.pt")))
        tvs[d] = torch.load(os.path.join(out, "delta.pt"))
        loaders[d] = {s: get_loader(cfg, tables[d], s) for s in ("val", "test")}

    def evaluate(tv, datasets=cfg["datasets"], test=True):
        """Val metrics (argmax) and test metrics (cut-offs fitted on val if tune_cutoff) for θ_0 + tv."""
        model.load_task_vector(tv)
        res = {}
        for d in datasets:
            model.head = heads[d]
            val = predict(model, loaders[d]["val"])
            res[d] = {"val": score(*val, tables[d])}
            if test:
                offsets = fit_offsets(*val) if cfg["tune_cutoff"] else None
                res[d]["test"] = score(*predict(model, loaders[d]["test"]), tables[d], offsets)
        return res

    def summary(res, split):
        return {d: r[split]["summary"] for d, r in res.items()}

    results = {"pretrained": {"test": summary(evaluate({}), "test")}}
    results["individual"] = {"test": {d: evaluate(tvs[d], [d])[d]["test"]["summary"] for d in cfg["datasets"]}}
    tv_list = [tvs[d] for d in cfg["datasets"]]
    for method in cfg["merge_methods"]:
        lams = [1.0] if method == "avg" else cfg["lams"]
        val = {lam: evaluate(merge(tv_list, method, lam, cfg["ties_k"]), test=False) for lam in lams}
        best = max(lams, key=lambda lam: np.mean([select_score(r["val"], cfg) for r in val[lam].values()]))
        res = evaluate(merge(tv_list, method, best, cfg["ties_k"]))
        results[method] = {"lam": best, "val": summary(val[best], "val"), "test": summary(res, "test")}
        print(f"{method}: lam={best}", flush=True)

    os.makedirs(cfg["result_dir"], exist_ok=True)
    path = os.path.join(cfg["result_dir"], f"merge_{run}_seed{cfg['seed']}.json")
    json.dump(results, open(path, "w"), indent=1)
    for metric in ("bacc", "auroc"):
        print(f"\n{metric} (test) | run={run}\n{'':<12}" + "".join(f"{d:>10}" for d in cfg["datasets"]) + f"{'mean':>10}")
        for row, r in results.items():
            vals = [r["test"][d][metric] for d in cfg["datasets"]]
            print(f"{row:<12}" + "".join(f"{v:>10.4f}" for v in vals) + f"{np.mean(vals):>10.4f}")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
