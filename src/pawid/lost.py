"""Lost-pet test: match pets photographed months or years apart.

Pairs were picked by eye from Wikimedia Commons before any model was scored.
600 validation pets are added to the gallery as decoys. Runs locally only,
on the CPU, so it fits beside other programs.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torchvision.transforms.functional import normalize

from . import train
from .cache import Small, area_of, save
from .gonogo import MEAN, STD, VOC_CLASS
from .pairs import PAIRS


@torch.inference_mode()
def prepare(rows, folder: Path, weights: Path, photos: Path):
    folder.mkdir(parents=True, exist_ok=True)
    seg = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, aux_loss=True)
    seg.load_state_dict(torch.load(
        weights / "deeplabv3_mobilenet_v3_large-fc3c493d.pth", weights_only=True))
    seg = seg.eval()
    ds = Small([photos / r["file"] for r in rows])
    for i, r in enumerate(rows):
        x, size = ds[i]
        pred = seg(normalize(x[None].float() / 255, MEAN, STD))["out"].argmax(1)[0]
        stem = folder / Path(r["file"]).stem
        save(x.numpy(), (pred == VOC_CLASS[r["type"]]).numpy(), size.tolist(), stem)
        r["small"], r["area"] = str(stem), area_of(stem)


def load(out: Path, name: str):
    model = train.build(out / "weights")
    if name != "pretrained":
        model.load_state_dict(torch.load(out / f"{name}.pt", weights_only=True))
    return model.eval()


@torch.inference_mode()
def embed(model, stems):
    ds = train.Eval(stems)
    out = [model(torch.stack([ds[i] for i in range(k, min(k + 16, len(ds)))])) for k in range(0, len(ds), 16)]
    return torch.nn.functional.normalize(torch.cat(out), dim=1).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--photos", type=Path, default=Path("data/commons"))
    p.add_argument("--names", nargs="+", default=["pretrained", "kaggle_plain"])
    args = p.parse_args()
    meta = {r["file"][:3]: r for r in json.loads((args.photos / "meta.json").read_text())}
    pairs = [[meta[k] for k in s.split()] for s in PAIRS.replace("\n", "").split(";")]
    assert all(a["pet"] == b["pet"] for a, b in pairs)
    days = np.array([(date.fromisoformat(b["date"]) - date.fromisoformat(a["date"])).days for a, b in pairs])
    prepare([r for pair in pairs for r in pair], args.out / "commons", args.out / "weights", args.photos)
    g = pd.DataFrame([a for a, _ in pairs])
    q = pd.DataFrame([b for _, b in pairs])
    decoys, _, _ = train.val_pairs(pd.read_csv(args.out / "small/index_val.csv"))
    decoys = decoys.groupby("Type").sample(300, random_state=0)
    types = np.concatenate([g["type"], decoys["Type"]])
    table = pd.DataFrame({"pet": g["pet"].str[:26], "days": days, "crop": q["area"].round(2)})
    rows = []
    rng = np.random.default_rng(0)
    for name in args.names:
        model = load(args.out, name)
        ge = embed(model, [*g["small"], *decoys["small"]])
        s = embed(model, list(q["small"])) @ ge.T
        rank, hundred = [], []
        for i in range(len(q)):
            others = np.flatnonzero((types == q["type"][i]) & (np.arange(len(types)) != i))
            rank.append(1 + int((s[i, others] >= s[i, i]).sum()))
            hundred.append([1 + int((s[i, rng.choice(others, 99, replace=False)] >= s[i, i]).sum())
                            for _ in range(200)])
        rank, hundred = np.array(rank), np.array(hundred)
        table[name] = rank
        rows.append({"model": name, "pets": len(q), "top1": (rank == 1).mean(), "top10": (rank <= 10).mean(),
                     "mrr": (1 / rank).mean(), "median_rank": np.median(rank),
                     "top1_of_100": (hundred == 1).mean(), "top10_of_100": (hundred <= 10).mean()})
    print(table.to_string(index=False))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("registered per species", {int(t): int((types == t).sum()) for t in (1, 2)}, "median days", np.median(days))
    (args.out / "lost.json").write_text(json.dumps(
        {"rows": rows, "pets": table.to_dict("records")}, indent=2, default=float))


if __name__ == "__main__":
    main()
