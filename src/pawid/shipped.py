"""Check the exact model file the app ships, on this laptop, without loading PyTorch.

Sets the app's match labels on validation pets, then repeats the lost-pet test.
`crop` mirrors train.crop; top 1 here should agree with check.json.
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

from . import data
from .pairs import PAIRS

SIDE, GREY = 224, (124, 124, 124)


def crop(stem):
    with Image.open(f"{stem}.jpg") as a, Image.open(f"{stem}.png") as m:
        img, mask = a.convert("RGB"), m.convert("L")
    l, t, r, b = mask.getbbox() or (0, 0, *img.size)
    side = max(r - l, b - t) * 1.15
    cx, cy = (l + r) / 2, (t + b) / 2
    box = [round(v) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)]
    out = Image.new("RGB", (max(box[2] - box[0], 1),) * 2, GREY)
    out.paste(img, (-box[0], -box[1]))
    out = out.resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    return np.asarray(out, np.float32).transpose(2, 0, 1) / 255


def embed(session, stems, n=8):
    stems = list(stems)
    return np.concatenate([session.run(None, {"image": np.stack([crop(s) for s in stems[i : i + n]])})[0]
                           for i in range(0, len(stems), n)])


def scores(qe, ge, qt, gt):
    return np.where(np.asarray(qt)[:, None] == np.asarray(gt)[None], qe @ ge.T, -np.inf)


def main():
    out, rng = Path("artifacts"), np.random.default_rng(0)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads, opt.enable_cpu_mem_arena = 8, False
    session = ort.InferenceSession("app/model/pawid.onnx", opt, providers=["CPUExecutionProvider"])

    g, q = data.gallery_and_queries(pd.read_csv(out / "small/index_val.csv"))
    ok = (g["clear"] & q["clear"]).to_numpy()
    g, q = g[ok].reset_index(drop=True), q[ok].reset_index(drop=True)
    ge = embed(session, g["small"])
    s = scores(embed(session, q["small"]), ge, q["Type"], g["Type"])
    right, rank = s.diagonal(), (s >= s.diagonal()[:, None]).sum(1)
    # Best wrong score among 99 other registered pets, as in final.alerts.
    wrong = []
    for i, row in enumerate(s):
        others = np.flatnonzero(np.isfinite(row) & (np.arange(len(row)) != i))
        wrong += [row[rng.choice(others, 99, replace=False)].max() for _ in range(20)]
    off = s[~np.eye(len(s), dtype=bool)]
    res = {"pets": len(s), "top1": (rank == 1).mean(), "top10": (rank <= 10).mean(),
           "closest_wrong_pairs": np.sort(off[np.isfinite(off)])[::-1][:10].tolist(),
           "right_pairs_over_0.97": (right >= 0.97).mean(), "cuts": {}}
    for label, rate in (("strong", 0.01), ("possible", 0.2)):
        cut = np.quantile(wrong, 1 - rate)
        res["cuts"][label] = {"cut_off": cut, "right_pet_reaches_it": (right >= cut).mean()}

    # Lost-pet test: the photos were cropped earlier by pawid.lost.
    meta = {r["file"][:3]: r for r in json.loads(Path("data/commons/meta.json").read_text())}
    pairs = [p.split() for p in PAIRS.replace("\n", "").split(";")]
    types = np.array([meta[a]["type"] for a, _ in pairs])
    decoys = g.groupby("Type").sample(300, random_state=0)
    gal = np.concatenate([embed(session, [out / "commons" / a for a, _ in pairs]), ge[decoys.index]])
    s = scores(embed(session, [out / "commons" / b for _, b in pairs]), gal, types,
               np.concatenate([types, decoys["Type"]]))
    right = s.diagonal()
    rank = (s >= right[:, None]).sum(1)
    res["lost"] = {"pets": len(s), "top1": int((rank == 1).sum()), "top10": int((rank <= 10).sum()),
                   "ranks": {meta[a]["pet"][:26]: int(r) for (a, _), r in zip(pairs, rank)}}
    for label, c in res["cuts"].items():
        res["lost"][f"right_pet_{label}"] = int((right >= c["cut_off"]).sum())
    text = json.dumps(res, indent=2, default=float)
    (out / "shipped.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
