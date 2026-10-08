import os
import io
import json
import hashlib
import contextlib
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vfm import load_config
from neurovfm.data.io import load_image
from neurovfm.data.preprocess import prepare_for_inference, tokenize_volume

PATIENT = {
    "ARC": lambda r: r["ID"],
    "BRATS": lambda r: r["ID"].rsplit("-", 1)[0],
    "MSLESSEG": lambda r: r["ID"].split("_")[0],
    "NACC": lambda r: r["NACCID"],
}

# New variable -> source variables: "Yes" if any source is "Yes", "No" only if all are "No"; others dropped.
COMBINE = {
    "NACC": {
        "Hemorrhage": ["IMAGMICH"],
        "Atrophy": ["HIPPATR", "MRFTLD"],
        "Infarcts": ["CVDIMAG1", "CVDIMAG2"],
        "White matter hyperintensity": ["INFWMH", "IMAGEWMH"],
    },
}


def answer(q):
    return (
        q["Source QA"].rsplit("?", 1)[-1].strip()
        if "Source QA" in q
        else q["Answer Text"]
    )


def combine(per_var, sources):
    out = {}
    for key in set().union(*(per_var[v] for v in sources)):
        a = [per_var[v].get(key) for v in sources]
        if "Yes" in a:
            out[key] = "Yes"
        elif all(x == "No" for x in a):
            out[key] = "No"
    return out


def build_table(cfg, name):
    """Collapse the QA records into one label per (study, Source Variable)."""
    path = os.path.join(cfg["cache_dir"], f"{name}_table.json")
    if os.path.exists(path):
        return json.load(open(path))

    records = json.load(
        open(os.path.join(cfg["data_dir"], f"{name}_DATA.json"))
    )
    studies, answers = {}, defaultdict(Counter)
    for r in records:
        key = "|".join(r["3Dimage"])
        if key not in studies:
            imgs = {}
            for p, m in r["modality_map"].items():
                if m in cfg["modalities"] and m not in imgs:
                    imgs[m] = p
            images = [imgs[m] for m in cfg["modalities"] if m in imgs]
            studies[key] = {
                "id": r["ID"],
                "patient": PATIENT[name](r),
                "images": images,
            }
        for q in r["QAs"]:
            answers[(key, q["Source Variable"])][answer(q)] += 1

    per_var = defaultdict(dict)
    for (key, var), c in answers.items():
        a = c.most_common(1)[0][0]
        if a not in cfg["drop_answers"]:
            per_var[var][key] = a
    if name in COMBINE:
        per_var = {
            new: combine(per_var, src) for new, src in COMBINE[name].items()
        }
    classes = {}
    for var, lab in per_var.items():
        cnt = Counter(lab.values())
        keep = sorted(a for a, n in cnt.items() if n >= cfg["min_class_count"])
        if len(keep) >= 2:
            classes[var] = keep
    variables = sorted(classes)

    patients = sorted({s["patient"] for s in studies.values()})
    np.random.RandomState(cfg["seed"]).shuffle(patients)
    n_tr, n_va = int(cfg["split"][0] * len(patients)), int(
        cfg["split"][1] * len(patients)
    )
    split = {
        p: "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
        for i, p in enumerate(patients)
    }

    rows = []
    for key, s in studies.items():
        labels = [
            (
                classes[v].index(per_var[v][key])
                if per_var[v].get(key) in classes[v]
                else -1
            )
            for v in variables
        ]
        if s["images"] and max(labels) >= 0:
            rows.append({**s, "split": split[s["patient"]], "labels": labels})
    table = {
        "variables": variables,
        "classes": [classes[v] for v in variables],
        "studies": rows,
    }
    os.makedirs(cfg["cache_dir"], exist_ok=True)
    json.dump(table, open(path, "w"), indent=1)
    return table


def load_volume(path, cache_dir):
    """
    NeuroVFM preprocessing:
    RPI --> 1x1x4mm --> 4x16x16 tokens --> background removal
    Cached as uint8
    """
    f = os.path.join(
        cache_dir, "vols", hashlib.md5(path.encode()).hexdigest() + ".pt"
    )
    if os.path.exists(f):
        return torch.load(f)
    with contextlib.redirect_stdout(io.StringIO()):
        img = load_image(path)
        out = prepare_for_inference(img, "mri") if img is not None else None

    vol = None
    if out is not None:
        tokens, coords, _ = tokenize_volume(
            out[0][0], out[1], remove_background=True
        )
        if len(tokens):
            vol = (
                torch.from_numpy(np.round(tokens * 255)).to(torch.uint8),
                torch.from_numpy(coords).short(),
            )
    os.makedirs(os.path.dirname(f), exist_ok=True)
    torch.save(vol, f + f".{os.getpid()}")
    os.replace(f + f".{os.getpid()}", f)
    return vol


class StudyDataset(Dataset):
    def __init__(self, table, split, cache_dir):
        self.items = [s for s in table["studies"] if s["split"] == split]
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        s = self.items[i]
        vols = [
            v
            for v in (load_volume(p, self.cache_dir) for p in s["images"])
            if v is not None
        ]
        return {
            "id": s["id"],
            "vols": vols,
            "labels": torch.tensor(s["labels"]),
        }


def collate(batch):
    batch = [b for b in batch if b["vols"]]
    if not batch:
        return None
    img, coords, series, studies = [], [], [0], [0]
    for b in batch:
        for t, c in b["vols"]:
            img.append(t)
            coords.append(c)
            series.append(series[-1] + len(t))
        studies.append(series[-1])
    return {
        "img": torch.cat(img),
        "coords": torch.cat(coords).long(),
        "series_cu": torch.tensor(series, dtype=torch.int32),
        "series_max": int(np.diff(series).max()),
        "study_cu": torch.tensor(studies, dtype=torch.int32),
        "labels": torch.stack([b["labels"] for b in batch]),
        "ids": [b["id"] for b in batch],
    }


def get_loader(cfg, table, split, shuffle=False):
    ds = StudyDataset(table, split, cfg["cache_dir"])
    return DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=cfg["num_workers"],
        persistent_workers=False,
    )


if __name__ == "__main__":
    cfg = load_config()
    for name in cfg["datasets"]:
        table = build_table(cfg, name)
        n = Counter(s["split"] for s in table["studies"])
        print(
            f"{name}: {len(table['variables'])} variables, studies {dict(n)}",
            flush=True,
        )
        for split in ("train", "val", "test"):
            for _ in get_loader(cfg, table, split):
                pass
        print(f"{name}: cached", flush=True)
