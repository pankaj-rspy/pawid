"""Does a pretrained model recognise the animal, or just the room?

Scores the same validation pets on three versions of each photo:
  full        the photo as uploaded
  animal      only the cat or dog, cropped, everything else grey
  background  the animal's bounding box painted grey
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torchvision.transforms.functional import normalize

from . import WORKERS, data, metrics

VOC_CLASS = {1: 12, 2: 8}  # dataset Type (1 dog, 2 cat) -> Pascal VOC label
MIN_AREA = 0.03
GREY = 124
SEG, SIDE = 520, 336
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Photos(torch.utils.data.Dataset):
    """Letterboxed to a square so masks and photos stay aligned."""

    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        im.thumbnail((SEG, SEG))
        out = Image.new("RGB", (SEG, SEG), (GREY,) * 3)
        out.paste(im)
        return torch.from_numpy(np.array(out)).permute(2, 0, 1), torch.tensor(im.size)


def box_of(mask: torch.Tensor):
    ys, xs = torch.nonzero(mask, as_tuple=True)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def square(img: torch.Tensor) -> torch.Tensor:
    """Pad a CHW float image to a square with grey, then resize."""
    _, h, w = img.shape
    s = max(h, w)
    out = img.new_full((3, s, s), GREY / 255)
    top, left = (s - h) // 2, (s - w) // 2
    out[:, top : top + h, left : left + w] = img
    return torch.nn.functional.interpolate(
        out[None], (SIDE, SIDE), mode="bilinear", antialias=True, align_corners=False
    )[0]


def variants(img: torch.Tensor, mask: torch.Tensor, w: int, h: int):
    """Return full / animal / background versions, or None without a clear animal."""
    img, mask = img[:, :h, :w], mask[:h, :w]
    if mask.float().mean() < MIN_AREA:
        return None
    t, b, l, r = box_of(mask)
    animal = torch.where(mask, img, GREY / 255)[:, t:b, l:r]
    background = img.clone()
    background[:, t:b, l:r] = GREY / 255
    return torch.stack([square(img), square(animal), square(background)])


def colour_histogram(img: torch.Tensor, bins: int = 8) -> torch.Tensor:
    """Colour baseline on the same pixels, ignoring grey fill."""
    px = (img * 255).round().long().clamp(0, 255)
    keep = (px != GREY).any(0)
    px = px[:, keep] // (256 // bins)
    idx = px[0] * bins * bins + px[1] * bins + px[2]
    h = torch.bincount(idx, minlength=bins**3).float().sqrt()
    return h / h.norm().clamp_min(1e-6)


@torch.inference_mode()
def embed(paths, types, weights: Path, batch: int = 16):
    dev = "cuda"
    seg = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, aux_loss=True)
    seg.load_state_dict(
        torch.load(weights / "deeplabv3_mobilenet_v3_large-fc3c493d.pth", weights_only=True)
    )
    seg = seg.eval().to(dev)
    vit = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=True,
        pretrained_cfg_overlay={"file": str(weights / "dinov2_small.safetensors")},
        img_size=SIDE,
        num_classes=0,
    ).eval().to(dev)
    loader = torch.utils.data.DataLoader(
        Photos(paths), batch, num_workers=WORKERS, multiprocessing_context="fork"
    )
    labels = torch.tensor([VOC_CLASS[t] for t in types], device=dev)
    ok = np.zeros(len(paths), dtype=bool)
    dino = np.zeros((3, len(paths), 384), dtype=np.float32)
    colour = np.zeros((3, len(paths), 512), dtype=np.float32)
    start = 0
    for x, size in loader:
        x = x.to(dev).float() / 255
        with torch.autocast(dev):
            pred = seg(normalize(x, MEAN, STD))["out"].argmax(1)
        masks = pred == labels[start : start + len(x), None, None]
        made = {
            start + k: v
            for k in range(len(x))
            if (v := variants(x[k], masks[k], *size[k].tolist())) is not None
        }
        if made:
            idx = list(made)
            v = torch.stack(list(made.values()), 1)
            with torch.autocast(dev):
                e = vit(normalize(v.flatten(0, 1), MEAN, STD))
            e = torch.nn.functional.normalize(e.float(), dim=1).view(3, len(idx), -1)
            dino[:, idx] = e.cpu().numpy()
            colour[:, idx] = (
                torch.stack([colour_histogram(i) for i in v.flatten(0, 1)])
                .view(3, len(idx), -1).cpu().numpy()
            )
            ok[idx] = True
        start += len(x)
    return ok, {"dinov2": dino, "colour": colour}


def score(qe, ge, g, q) -> dict:
    ids, types = (q["PetID"], g["PetID"]), (q["Type"], g["Type"])
    same = metrics.same_rescuer_accuracy(
        qe, ge, *ids, q["RescuerID"], g["RescuerID"], *types
    )
    return metrics.closed_set(qe, ge, *ids, *types) | {
        "same_rescuer": same["accuracy"],
        "same_rescuer_chance": same["chance"],
        "same_rescuer_n": same["n"],
        "hit_at_1pct_false_alarm": metrics.open_set(qe, ge, *ids, *types)["hit_rate"],
    }


def new_scene(background: np.ndarray, n: int) -> np.ndarray:
    """The third of pets whose two backgrounds look least alike.

    Closest this data gets to a lost pet, which is found somewhere else.
    """
    sim = (background[:n] * background[n:]).sum(1)
    return sim <= np.quantile(sim, 1 / 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    args = p.parse_args()
    photos = pd.read_csv(args.out / "photos.csv")
    g, q = data.gallery_and_queries(photos[photos["split"] == "val"])
    n = len(g)
    ok, emb = embed(
        [*g["path"], *q["path"]], [*g["Type"], *q["Type"]], args.out / "weights"
    )
    both = ok[:n] & ok[n:]
    g, q = g[both].reset_index(drop=True), q[both].reset_index(drop=True)
    keep = np.concatenate([both, both])
    emb = {k: v[:, keep] for k, v in emb.items()}
    m = len(g)
    moved = new_scene(emb["dinov2"][2], m)
    rows = []
    for model, e in emb.items():
        for v, name in enumerate(("full", "animal", "background")):
            ge, qe = e[v, :m], e[v, m:]
            rows.append({"pets": "all", "model": model, "photo": name} | score(qe, ge, g, q))
            # Same full gallery; only the queries are restricted.
            s = metrics.closed_set(
                qe[moved], ge, q["PetID"][moved], g["PetID"], q["Type"][moved], g["Type"]
            )
            rows.append({"pets": "new scene", "model": model, "photo": name} | s)
    result = {"val_pets": n, "with_clear_animal": m, "new_scene": int(moved.sum()), "rows": rows}
    np.savez(args.out / "gonogo_emb.npz", **emb, pets=g["PetID"].to_numpy(str), moved=moved)
    (args.out / "gonogo.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != "rows"})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
