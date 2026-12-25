import numpy as np
import pandas as pd
from PIL import Image

from pawid import dedupe


def test_dhash_survives_resave_and_separates_images(tmp_path):
    rng = np.random.default_rng(0)
    a, b = (
        Image.fromarray(rng.integers(0, 255, (8, 9, 3), dtype=np.uint8)).resize((360, 320))
        for _ in range(2)
    )
    a.save(tmp_path / "a.jpg", quality=95)
    a.resize((180, 160)).save(tmp_path / "a2.jpg", quality=50)
    b.save(tmp_path / "b.jpg")
    x, y, z = dedupe.hashes([str(tmp_path / f) for f in ("a.jpg", "a2.jpg", "b.jpg")], 1)
    assert np.bitwise_count(x ^ y) <= dedupe.WITHIN_PET < np.bitwise_count(x ^ z)


def test_clean_removes_copies_reposts_and_leftover_singles():
    far = 0xFFFFFFFF
    rows = [
        ("ok", 0), ("ok", far),
        ("copy", 0xF0F0F0F0F0F0F0F0), ("copy", 0xF0F0F0F0F0F0F0F1),
        ("x", 0xAAAAAAAAAAAAAAAA), ("x", 0x123456789ABCDEF0),
        ("y", 0xAAAAAAAAAAAAAAAA), ("y", 0x0FEDCBA987654321),
    ]
    photos = pd.DataFrame({"PetID": [r[0] for r in rows], "path": range(len(rows))})
    out, stats = dedupe.clean(photos, np.array([r[1] for r in rows], dtype=np.uint64))
    assert set(out["PetID"]) == {"ok"}
    assert stats["near_duplicate_photos"] == 1
    assert stats["pets_sharing_a_photo"] == 2
