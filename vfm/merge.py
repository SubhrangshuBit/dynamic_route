import torch


def merge(tvs, method, lam=1.0, k=0.2):
    """Merge task vectors {name: delta} with weight averaging, task arithmetic or TIES."""
    keys = sorted(set().union(*tvs))
    ref = {key: next(tv[key] for tv in tvs if key in tv) for key in keys}
    T = torch.stack([torch.cat([tv.get(key, torch.zeros_like(ref[key])).flatten() for key in keys]) for tv in tvs])
    if method == "avg":
        m = T.mean(0)
    elif method == "ta":
        m = lam * T.sum(0)
    elif method == "ties":
        thr = torch.stack([t.abs().kthvalue(max(1, int(len(t) * (1 - k)))).values for t in T])[:, None]
        T = T * (T.abs() >= thr)
        agree = (torch.sign(T) == torch.sign(T.sum(0))) & (T != 0)
        m = lam * (T * agree).sum(0) / agree.sum(0).clamp(min=1)
    else:
        raise ValueError(method)
    out, i = {}, 0
    for key in keys:
        n = ref[key].numel()
        out[key] = m[i:i + n].view_as(ref[key])
        i += n
    return out
