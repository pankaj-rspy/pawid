"""Export to ONNX, shrink for the browser, and re-measure accuracy on val."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from . import train
from .check import recall


class Embedder(torch.nn.Module):
    """Takes RGB in 0-1, so the browser needs no normalisation constants."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(train.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(train.STD).view(1, 3, 1, 1))

    def forward(self, x):
        return torch.nn.functional.normalize(self.model((x - self.mean) / self.std), dim=1)


def run(path: Path, ds) -> tuple[np.ndarray, float]:
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = min(8, os.cpu_count())
    s = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in (train.MEAN, train.STD))
    out, spent = [], 0.0
    for x in torch.utils.data.DataLoader(
        ds, 16, num_workers=2, multiprocessing_context="fork"
    ):
        x = (x * std + mean).numpy()
        t = time.time()
        out.append(s.run(None, {"image": x})[0])
        spent += time.time() - t
    return np.concatenate(out), 1000 * spent / len(ds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--name", default="ft")
    p.add_argument("--pets", type=int, default=0, help="score a random subset; 0 = all")
    args = p.parse_args()
    timm_model = train.build(args.out / "weights")
    timm_model.load_state_dict(torch.load(args.out / f"{args.name}.pt", weights_only=True))
    model = Embedder(timm_model.eval()).eval()
    full, small = args.out / "pawid_fp32.onnx", args.out / "pawid_int8.onnx"
    torch.onnx.export(
        model, (torch.rand(2, 3, train.SIDE, train.SIDE),), str(full),
        input_names=["image"], output_names=["embedding"], opset_version=18,
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}}, dynamo=True, external_data=False,
    )
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QUInt8, per_channel=True,
                     op_types_to_quantize=["MatMul", "Gemm"])
    g, q, _ = train.val_pairs(pd.read_csv(args.out / "small/index_val.csv"))
    if args.pets and args.pets < len(g):
        keep = np.sort(np.random.default_rng(0).choice(len(g), args.pets, replace=False))
        g, q = g.iloc[keep].reset_index(drop=True), q.iloc[keep].reset_index(drop=True)
    x = torch.rand(4, 3, train.SIDE, train.SIDE)
    with torch.no_grad():
        a = model(x).numpy()
    b = ort.InferenceSession(str(full)).run(None, {"image": x.numpy()})[0]
    result = {"pets": len(g), "fp32_max_difference": float(np.abs(a - b).max())}
    with torch.no_grad():
        timm_model.cuda()
        result["torch"] = recall(
            *(train.embed(timm_model, train.Eval(d["small"])) for d in (q, g)), q, g)
    qe, ms = run(small, train.Eval(q["small"]))
    ge, _ = run(small, train.Eval(g["small"]))
    result["int8"] = recall(qe, ge, q, g) | {"ms_per_photo_cpu": round(ms, 1)}
    result["size_mb"] = {f.name: round(f.stat().st_size / 1e6, 1) for f in (full, small)}
    (args.out / "export.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
