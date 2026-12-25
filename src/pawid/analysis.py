"""Error analysis on validation pets: uncertainty, gallery size and hard cases."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import train

COLOURS = {1: "black", 2: "brown", 3: "golden", 4: "yellow", 5: "cream", 6: "grey", 7: "white"}


def ranks(qe, ge, q_type, g_type):
    """Rank of the right pet for each query; rows of q and g are aligned."""
    s = np.where(np.asarray(q_type)[:, None] == np.asarray(g_type)[None, :], qe @ ge.T, -np.inf)
    return (s >= s.diagonal()[:, None]).sum(1), s


def interval(hits, clusters, draws=2000, seed=0):
    """95% bootstrap interval, resampling rescuers because their pets are related."""
    df = pd.DataFrame({"h": np.asarray(hits, float), "c": np.asarray(clusters)})
    c = df.groupby("c")["h"].agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(c), (draws, len(c)))
    t = c[pick].sum(1)
    return np.quantile(t[:, 0] / t[:, 1], [0.025, 0.975])


def by_gallery_size(s, sizes=(10, 30, 100, 300), draws=20, seed=0):
    """Top-1 and top-10 when only n pets of the species are registered."""
    rng = np.random.default_rng(seed)
    out = []
    for n in sizes:
        top1, top10 = [], []
        for i, row in enumerate(s):
            others = np.flatnonzero(np.isfinite(row) & (np.arange(len(row)) != i))
            for _ in range(draws):
                rank = 1 + (row[rng.choice(others, n - 1, replace=False)] >= row[i]).sum()
                top1.append(rank == 1)
                top10.append(rank <= 10)
        out.append({"registered": n, "top1": np.mean(top1), "top10": np.mean(top10)})
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--data", type=Path, default=Path("data/petfinder-adoption-prediction"))
    p.add_argument("--names", nargs="+", default=["pretrained", "ablate_nomove", "ft"])
    args = p.parse_args()
    g, q, _ = train.val_pairs(pd.read_csv(args.out / "small/index_val.csv"))
    info = pd.read_csv(args.data / "train/train.csv").set_index("PetID").loc[q["PetID"]]
    z = np.load(args.out / "gonogo_emb.npz")
    moved = q["PetID"].isin(z["pets"][z["moved"]]).to_numpy()
    owner = q["RescuerID"].to_numpy()
    out, rank = {"models": [], "gaps": []}, {}
    for name in args.names:
        model = train.build(args.out / "weights")
        if name != "pretrained":
            model.load_state_dict(torch.load(args.out / f"{name}.pt", weights_only=True))
        model = model.eval().cuda()
        ge, qe = (train.embed(model, train.Eval(d["small"])) for d in (g, q))
        rank[name], s = ranks(qe, ge, q["Type"], g["Type"])
        for test, keep in (("all", np.ones(len(q), bool)), ("real scene change", moved)):
            hit = rank[name][keep] == 1
            low, high = interval(hit, owner[keep])
            out["models"].append({"model": name, "test": test, "n": int(keep.sum()),
                                  "top1": hit.mean(), "low": low, "high": high})
    last = args.names[-1]
    for other in args.names[:-1]:
        for test, keep in (("all", np.ones(len(q), bool)), ("real scene change", moved)):
            d = (rank[last] == 1).astype(float) - (rank[other] == 1)
            low, high = interval(d[keep], owner[keep])
            out["gaps"].append({"gap": f"{last} - {other}", "test": test,
                                "points": d[keep].mean(), "low": low, "high": high})
    single = (info["Color2"] == 0).to_numpy()
    groups = {
        "species": info["Type"].map({1: "dog", 2: "cat"}).to_numpy(),
        "coat": np.where(single, "plain " + info["Color1"].map(COLOURS).to_numpy(object), "mixed"),
        "age": pd.cut(info["Age"], [-1, 3, 12, 999], labels=["0-3 mo", "4-12 mo", "over 1 yr"]).astype(str).to_numpy(),
        "animal in found photo": pd.cut(q["area"], [0, 0.15, 0.35, 1], labels=["small", "medium", "large"]).astype(str).to_numpy(),
    }
    rows = []
    for kind, v in groups.items():
        t = pd.DataFrame({"v": v, "top1": rank[last] == 1, "top10": rank[last] <= 10})
        t = t.groupby("v").agg(n=("top1", "size"), top1=("top1", "mean"), top10=("top10", "mean"))
        rows += [{"kind": kind, "group": i} | r for i, r in t[t["n"] >= 30].to_dict("index").items()]
    out["groups"] = rows
    out["gallery"] = by_gallery_size(s).to_dict("records")
    (args.out / "analysis.json").write_text(json.dumps(out, indent=2, default=float))
    for k, v in out.items():
        print(f"\n{k}\n{pd.DataFrame(v).round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
