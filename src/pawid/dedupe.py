"""Remove near-duplicate photos, which would make matching look too easy."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from . import WORKERS

WITHIN_PET = 8  # of 64 bits: crops, re-saves and burst shots of one pose
ACROSS_PETS = 2  # stricter: a false hit here discards a whole pet


def dhash(path: str) -> int:
    with Image.open(path) as im:
        im.draft("L", (64, 64))
        px = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return int.from_bytes(np.packbits(px[:, 1:] > px[:, :-1]).tobytes(), "big")


def hashes(paths, workers: int = WORKERS) -> np.ndarray:
    with ProcessPoolExecutor(workers) as pool:
        return np.array(list(pool.map(dhash, paths, chunksize=128)), dtype=np.uint64)


def _keep_within(h: np.ndarray) -> np.ndarray:
    kept: list[int] = []
    for i, x in enumerate(h):
        if all(np.bitwise_count(x ^ h[j]) > WITHIN_PET for j in kept):
            kept.append(i)
    mask = np.zeros(len(h), dtype=bool)
    mask[kept] = True
    return mask


def _reposted(pet: np.ndarray, h: np.ndarray, chunk: int = 1000) -> set:
    """Pets sharing a photo with another listing, so their identity is unclear."""
    bad = set()
    for start in range(0, len(h), chunk):
        near = np.bitwise_count(h[start : start + chunk, None] ^ h[None, :]) <= ACROSS_PETS
        i, j = np.nonzero(near)
        clash = pet[start + i] != pet[j]
        bad.update(pet[start + i[clash]])
    return bad


def clean(photos: pd.DataFrame, h: np.ndarray) -> tuple[pd.DataFrame, dict]:
    photos = photos.reset_index(drop=True)
    pet = photos["PetID"].to_numpy()
    bad = _reposted(pet, h)
    keep = np.zeros(len(photos), dtype=bool)
    for idx in photos.groupby("PetID").indices.values():
        keep[idx] = _keep_within(h[idx])
    out = photos[keep & ~photos["PetID"].isin(bad)]
    out = out[out.groupby("PetID")["path"].transform("size") >= 2].reset_index(drop=True)
    return out, {
        "photos_before": len(photos),
        "pets_before": int(photos["PetID"].nunique()),
        "near_duplicate_photos": int((~keep).sum()),
        "pets_sharing_a_photo": len(bad),
        "photos_after": len(out),
        "pets_after": int(out["PetID"].nunique()),
    }
