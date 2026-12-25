"""One-time score on the held-back test rescuers, with alert cut-offs set on val."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import train
from .analysis import by_gallery_size, interval, ranks


def alerts(s, n=100, draws=20, seed=0):
    """For each query: the right pet's score, and the best wrong score among n-1 others."""
    rng = np.random.default_rng(seed)
    wrong = np.empty((len(s), draws))
    for i, row in enumerate(s):
        others = np.flatnonzero(np.isfinite(row) & (np.arange(len(row)) != i))
        for d in range(draws):
            wrong[i, d] = row[rng.choice(others, n - 1, replace=False)].max()
    return s.diagonal(), wrong


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--name", default="plain")
    args = p.parse_args()
    out = {"rows": []}
    for name in ("pretrained", args.name):
        model = train.build(args.out / "weights")
        if name != "pretrained":
            model.load_state_dict(torch.load(args.out / f"{name}.pt", weights_only=True))
        model = model.eval().cuda()
        scores = {}
        for split in ("val", "test"):
            g, q, _ = train.val_pairs(pd.read_csv(args.out / f"small/index_{split}.csv"))
            ge, qe = (train.embed(model, train.Eval(d["small"])) for d in (g, q))
            rank, scores[split] = ranks(qe, ge, q["Type"], g["Type"])
        for species, keep in (("all", q["Type"] > 0), ("dogs", q["Type"] == 1), ("cats", q["Type"] == 2)):
            hit = rank[keep] == 1
            low, high = interval(hit, q["RescuerID"][keep])
            out["rows"].append({"model": name, "test pets": species, "n": int(keep.sum()), "top1": hit.mean(),
                                "low": low, "high": high, "top10": (rank[keep] <= 10).mean()})
    out["gallery"] = by_gallery_size(scores["test"]).to_dict("records")
    _, wrong = alerts(scores["val"])
    right_t, wrong_t = alerts(scores["test"])
    out["alerts"] = []
    for label, rate in (("strong", 0.01), ("possible", 0.2)):
        cut = float(np.quantile(wrong, 1 - rate))
        out["alerts"].append({"label": label, "cut_off": cut, "aimed_false_alerts": rate,
                              "test_false_alerts": (wrong_t >= cut).mean(), "test_right_pet_reaches_it": (right_t >= cut).mean()})
    (args.out / "final.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
