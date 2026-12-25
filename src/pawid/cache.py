"""Save small photos and animal masks once, so training does not re-segment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torchvision.transforms.functional import normalize

from . import WORKERS
from .gonogo import MEAN, MIN_AREA, STD, VOC_CLASS

SIDE = 384


class Small(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im.draft("RGB", (SIDE, SIDE))
            im = im.convert("RGB")
        im.thumbnail((SIDE, SIDE))
        out = Image.new("RGB", (SIDE, SIDE), (124,) * 3)
        out.paste(im)
        return torch.from_numpy(np.array(out)).permute(2, 0, 1), torch.tensor(im.size)


def limit_photos(photos: pd.DataFrame, per_pet: int) -> pd.DataFrame:
    """Always keep first and last (the evaluation pair), then the earliest others."""
    p = photos.sort_values(["PetID", "photo"])
    rank = p.groupby("PetID").cumcount()
    last = rank == p.groupby("PetID")["photo"].transform("size") - 1
    return p[(rank < per_pet - 1) | last].reset_index(drop=True)


def save(img, mask, size, stem: Path) -> None:
    w, h = size
    m = mask[:h, :w]
    Image.fromarray(img[:, :h, :w].transpose(1, 2, 0)).save(f"{stem}.jpg", quality=92)
    # The mask is written last, so its presence marks a finished photo.
    Image.fromarray(m.astype(np.uint8) * 255).save(f"{stem}.tmp", format="png")
    Path(f"{stem}.tmp").rename(f"{stem}.png")


def area_of(stem: Path) -> float:
    with Image.open(f"{stem}.png") as m:
        return float((np.asarray(m) > 0).mean())


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--per-pet", type=int, default=5)
    args = p.parse_args()
    photos = pd.read_csv(args.out / "photos.csv")
    photos = limit_photos(photos[photos["split"].isin(args.splits)], args.per_pet)
    folder = args.out / "small"
    folder.mkdir(exist_ok=True)
    seg = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, aux_loss=True)
    seg.load_state_dict(torch.load(
        args.out / "weights/deeplabv3_mobilenet_v3_large-fc3c493d.pth", weights_only=True))
    seg = seg.eval().cuda()
    photos["small"] = [str(folder / Path(x).stem) for x in photos["path"]]
    todo = photos[[not Path(f"{s}.png").exists() for s in photos["small"]]]
    labels, stems = todo["Type"].map(VOC_CLASS).to_numpy(), todo["small"].tolist()
    i = 0
    with ThreadPoolExecutor(4) as pool:
        for x, size in torch.utils.data.DataLoader(Small(todo["path"]), 32, num_workers=WORKERS,
                                                   multiprocessing_context="fork"):
            with torch.autocast("cuda"):
                pred = seg(normalize(x.cuda().float() / 255, MEAN, STD))["out"].argmax(1)
            lab = torch.as_tensor(labels[i : i + len(x)]).cuda()[:, None, None]
            masks = (pred == lab).cpu().numpy()
            list(pool.map(save, x.numpy(), masks, size.tolist(), stems[i : i + len(x)]))
            i += len(x)
        photos["area"] = list(pool.map(area_of, photos["small"]))
    photos["clear"] = photos["area"] >= MIN_AREA
    photos.to_csv(folder / f"index_{'_'.join(args.splits)}.csv", index=False)
    print(photos.groupby("split").agg(photos=("clear", "size"), clear=("clear", "mean")))


if __name__ == "__main__":
    main()
