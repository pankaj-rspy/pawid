from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from pawid import train


def _photo(tmp_path, name, animal, room):
    img = Image.new("RGB", (100, 80), room)
    mask = Image.new("L", (100, 80))
    img.paste(animal, (30, 20, 70, 60))
    mask.paste(255, (30, 20, 70, 60))
    img.save(tmp_path / f"{name}.jpg", quality=100, subsampling=0)
    mask.save(tmp_path / f"{name}.png")
    return str(tmp_path / name)


def test_move_keeps_animal_and_replaces_room(tmp_path):
    a = _photo(tmp_path, "a", (0, 0, 255), (255, 0, 0))
    b = _photo(tmp_path, "b", (255, 255, 255), (0, 255, 0))
    out = np.asarray(train.move(*train.load(a), b)).astype(int)
    assert out[40, 50, 2] > 240 and out[40, 50].sum() < 270
    assert out[5, 5, 1] > 240 and out[5, 5, 0] < 15


def test_loss_ignores_other_species():
    e = torch.eye(2)[:, None].repeat(1, 2, 1)
    e[1] = e[0]  # a cat and a dog with identical embeddings
    assert train.loss_fn(e, torch.tensor([1, 2]), 10) < 1e-6
    assert train.loss_fn(e, torch.tensor([1, 1]), 10) > 0.5


def test_val_rooms_never_own():
    n = 50
    index = pd.DataFrame({
        "PetID": np.repeat([f"p{i:02}" for i in range(n)], 2), "photo": [1, 2] * n,
        "small": [f"s{i}" for i in range(2 * n)], "clear": True,
    })
    g, q, rooms = train.val_pairs(index)
    assert (rooms != q["small"].to_numpy()).all() and len(set(rooms)) == n


def test_batches_cover_distinct_pets():
    photos = pd.DataFrame({
        "PetID": [f"p{i}" for i in range(40)], "RescuerID": ["r"] * 20 + ["s"] * 20,
        "Type": [1, 2] * 20,
    })
    seen = [i for b in train.Batches(photos, 8) for i in b]
    assert len(seen) == len(set(seen)) == 40


def test_model_has_no_train_time_noise():
    model = train.build(Path("artifacts/weights")).train()
    x = torch.randn(2, 3, train.SIDE, train.SIDE)
    with torch.no_grad():
        assert torch.allclose(model(x), model.eval()(x), atol=1e-4)
