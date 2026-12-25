"""Fine-tune DINOv2-small to recognise the animal wherever it is photographed.

Training pastes animals onto other photos' backgrounds, so the room carries no
signal. Validation does the same to every query ("moved"), with fixed pairs.
Epoch count is fixed in advance; the test split is never read here.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2

from . import WORKERS, data, metrics

SIDE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
GREY = (124, 124, 124)
to_tensor = v2.Compose(
    [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
)
jitter = v2.Compose(
    [
        v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.3, 0.03)], 0.8),
        v2.RandomApply([v2.GaussianBlur(5, (0.1, 2.0))], 0.2),
        v2.RandomRotation(12, fill=GREY),
    ]
)


def load(stem: str):
    with Image.open(f"{stem}.jpg") as a, Image.open(f"{stem}.png") as m:
        return a.convert("RGB"), m.convert("L")


def move(img, mask, other_stem: str):
    """Put the animal on another photo's background, that photo's animal removed."""
    room, animal = load(other_stem)
    room.paste(GREY, mask=animal)
    room = room.resize(img.size)
    room.paste(img, mask=mask)
    return room


def crop(img, mask, rng=None):
    """Square crop round the animal: margin 15%, or random when training."""
    l, t, r, b = mask.getbbox() or (0, 0, *img.size)
    margin = 0.15 if rng is None else rng.uniform(-0.05, 0.6)
    side = max(r - l, b - t) * (1 + margin)
    cx, cy = (l + r) / 2, (t + b) / 2
    if rng is not None:
        cx, cy = cx + rng.uniform(-0.08, 0.08) * side, cy + rng.uniform(-0.08, 0.08) * side
    box = [round(v) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)]
    out = Image.new("RGB", (max(box[2] - box[0], 1),) * 2, GREY)
    out.paste(img, (-box[0], -box[1]))
    return out.resize((SIDE, SIDE), Image.Resampling.BILINEAR)


class Pairs(torch.utils.data.Dataset):
    """Two different photos of one pet, each possibly moved to a new background."""

    def __init__(self, photos, p_move):
        self.groups = [g.to_numpy() for _, g in photos.groupby("PetID")["small"]]
        self.all = photos["small"].to_numpy()
        self.p_move = p_move

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        rng = np.random.default_rng(torch.randint(2**31, (1,)).item())
        views = []
        for stem in rng.choice(self.groups[i], 2, replace=False):
            img, mask = load(stem)
            if rng.random() < self.p_move:
                img = move(img, mask, rng.choice(self.all))
            views.append(to_tensor(jitter(crop(img, mask, rng))))
        return torch.stack(views), i


class Batches(torch.utils.data.Sampler):
    """Keep a rescuer's pets together: same home, so the hardest negatives."""

    def __init__(self, photos, size):
        pets = photos.groupby("PetID")[["RescuerID", "Type"]].first().reset_index()
        self.blocks = []
        for (_, _), g in pets.groupby(["RescuerID", "Type"]):
            idx = g.index.to_numpy()
            self.blocks += [idx[k : k + 6] for k in range(0, len(idx), 6)]
        self.n, self.size = len(pets), size

    def __len__(self):
        return self.n // self.size

    def __iter__(self):
        order = np.random.permutation(len(self.blocks))
        flat = np.concatenate([self.blocks[k] for k in order])
        for k in range(len(self)):
            yield flat[k * self.size : (k + 1) * self.size].tolist()


class Eval(torch.utils.data.Dataset):
    def __init__(self, stems, rooms=None):
        self.stems, self.rooms = list(stems), rooms

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        img, mask = load(self.stems[i])
        if self.rooms is not None:
            img = move(img, mask, self.rooms[i])
        return to_tensor(crop(img, mask))


def build(weights: Path):
    return timm.create_model(
        "vit_small_patch14_dinov2.lvd142m", pretrained=True,
        pretrained_cfg_overlay={"file": str(weights / "dinov2_small.safetensors")},
        img_size=SIDE, num_classes=0,  # drop_path wrecks these features: keep it off
    )


@torch.inference_mode()
def embed(model, ds):
    out = []
    for x in torch.utils.data.DataLoader(
        ds, 64, num_workers=WORKERS, multiprocessing_context="fork"
    ):
        with torch.autocast("cuda"):
            out.append(F.normalize(model(x.cuda()).float(), dim=1).cpu())
    return torch.cat(out).numpy()


def val_pairs(index: pd.DataFrame, seed=0):
    g, q = data.gallery_and_queries(index)
    ok = (g["clear"] & q["clear"]).to_numpy()
    g, q = g[ok].reset_index(drop=True), q[ok].reset_index(drop=True)
    # Shift by a random non-zero amount, so nobody keeps their own room.
    order = np.random.default_rng(seed).permutation(len(g))
    rooms = np.empty(len(g), dtype=object)
    rooms[order] = q["small"].to_numpy()[np.roll(order, 1)]
    return g, q, rooms


def evaluate(model, g, q, rooms) -> dict:
    model.eval()
    ge = embed(model, Eval(g["small"]))
    out = {}
    for name, r in (("original", None), ("moved", rooms)):
        qe = embed(model, Eval(q["small"], r))
        ids, types = (q["PetID"], g["PetID"]), (q["Type"], g["Type"])
        same = metrics.same_rescuer_accuracy(
            qe, ge, *ids, q["RescuerID"], g["RescuerID"], *types
        )
        out[name] = metrics.closed_set(qe, ge, *ids, *types) | {
            "same_rescuer": same["accuracy"],
            "hit_at_1pct": metrics.open_set(qe, ge, *ids, *types)["hit_rate"],
        }
    return out


def loss_fn(e, types, scale):
    """Symmetric InfoNCE; only same-species pets count as negatives."""
    s = scale * e[:, 0] @ e[:, 1].T
    s = s.masked_fill(types[:, None] != types[None, :], -1e4)
    y = torch.arange(len(s), device=s.device)
    return (F.cross_entropy(s, y) + F.cross_entropy(s.T, y)) / 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--name", default="ft")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--p-move", type=float, default=0.7)
    p.add_argument("--train-index", default="small/index_train.csv")
    p.add_argument("--max-steps", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    val = val_pairs(pd.read_csv(args.out / "small/index_val.csv"))
    photos = pd.read_csv(args.out / args.train_index)
    photos = photos[photos["clear"]]
    photos = photos[photos.groupby("PetID")["small"].transform("size") >= 2]
    ds = Pairs(photos, args.p_move)
    types = torch.tensor(photos.groupby("PetID")["Type"].first().to_numpy()).cuda()
    loader = torch.utils.data.DataLoader(
        ds, batch_sampler=Batches(photos, args.batch), num_workers=WORKERS,
        multiprocessing_context="fork", persistent_workers=True
    )

    model = build(args.out / "weights").cuda()
    for part in (model.patch_embed, *model.blocks[:4]):
        part.requires_grad_(False)
    model.pos_embed.requires_grad_(False)
    model.cls_token.requires_grad_(False)
    log_scale = torch.nn.Parameter(torch.tensor(math.log(20.0), device="cuda"))
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": params, "weight_decay": 0.05}, {"params": [log_scale], "weight_decay": 0}],
        lr=args.lr,
    )
    total = args.max_steps or args.epochs * len(loader)
    warm = max(total // 20, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * s / total)))
    )
    scaler = torch.amp.GradScaler()
    log = [{"epoch": 0, "pets": len(ds), **evaluate(model, *val)}]
    print(json.dumps(log[0]), flush=True)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t, losses = time.time(), []
        for x, i in loader:
            with torch.autocast("cuda"):
                e = model(x.flatten(0, 1).cuda())
            e = F.normalize(e.float(), dim=1).view(len(x), 2, -1)
            loss = loss_fn(e, types[i.cuda()], log_scale.exp().clamp(max=100))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            step += 1
            if step >= total:
                break
        log.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4),
                    "seconds": round(time.time() - t), **evaluate(model, *val)})
        print(json.dumps(log[-1]), flush=True)
        (args.out / f"{args.name}_log.json").write_text(
            json.dumps({"args": vars(args) | {"out": str(args.out)}, "log": log}, indent=2))
        torch.save(model.state_dict(), args.out / f"{args.name}.pt")
        if step >= total:
            break


if __name__ == "__main__":
    main()
