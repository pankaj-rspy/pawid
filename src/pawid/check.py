"""Compare saved models on real scene changes and on uncropped photos (val only)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import metrics, train


class Whole(train.Eval):
    """The photo as uploaded, letterboxed, with no cropping to the animal."""

    def __getitem__(self, i):
        img, _ = train.load(self.stems[i])
        return train.to_tensor(train.crop(img, Image.new("L", img.size, 255)))


def recall(qe, ge, q, g, keep=None):
    keep = np.ones(len(q), bool) if keep is None else keep
    r = metrics.closed_set(
        qe[keep], ge, q["PetID"][keep], g["PetID"], q["Type"][keep], g["Type"]
    )
    return {k: round(r[k], 3) for k in ("recall@1", "recall@5", "recall@10")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--names", nargs="+", default=["pretrained", "ft"])
    args = p.parse_args()
    g, q, _ = train.val_pairs(pd.read_csv(args.out / "small/index_val.csv"))
    z = np.load(args.out / "gonogo_emb.npz")
    moved = q["PetID"].isin(z["pets"][z["moved"]]).to_numpy()
    rows = []
    for name in args.names:
        model = train.build(args.out / "weights")
        if name != "pretrained":
            model.load_state_dict(torch.load(args.out / f"{name}.pt", weights_only=True))
        model = model.eval().cuda()
        crop_g, crop_q = (train.embed(model, train.Eval(d["small"])) for d in (g, q))
        whole_g, whole_q = (train.embed(model, Whole(d["small"])) for d in (g, q))
        for test, qe, ge, keep in (
            ("cropped, all", crop_q, crop_g, None),
            ("cropped, real new scene", crop_q, crop_g, moved),
            ("whole photo, all", whole_q, whole_g, None),
            ("whole photo, real new scene", whole_q, whole_g, moved),
            ("whole query, cropped gallery", whole_q, crop_g, None),
        ):
            rows.append({"model": name, "test": test} | recall(qe, ge, q, g, keep))
        for kind, t in (("dogs", 1), ("cats", 2)):
            keep = (q["Type"] == t).to_numpy()
            rows.append({"model": name, "test": kind} | recall(crop_q, crop_g, q, g, keep))
    print("pets", len(g), "new scene", int(moved.sum()))
    print(pd.DataFrame(rows).to_string(index=False))
    (args.out / "check.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
