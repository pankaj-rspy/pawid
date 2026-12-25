"""Index the Adoption Prediction photos and split them without leakage."""

import hashlib
import re
from pathlib import Path

import pandas as pd

PHOTO = re.compile(r"^(?P<pet>[^-]+)-(?P<n>\d+)\.jpg$")


def photo_index(root: Path) -> pd.DataFrame:
    """One row per training photo of a single-animal listing with 2+ photos.

    Listings with Quantity > 1 show several animals under one PetID, so a
    "same pet" label would be wrong for them.
    """
    root = Path(root)
    pets = pd.read_csv(root / "train" / "train.csv")
    pets = pets.loc[pets["Quantity"] == 1, ["PetID", "RescuerID", "Type"]]
    rows = []
    for path in sorted((root / "train_images").glob("*.jpg")):
        if m := PHOTO.match(path.name):
            rows.append((m["pet"], int(m["n"]), str(path)))
    photos = pd.DataFrame(rows, columns=["PetID", "photo", "path"])
    photos = photos.merge(pets, on="PetID", validate="many_to_one")
    counts = photos.groupby("PetID")["path"].transform("size")
    return photos[counts >= 2].sort_values(["PetID", "photo"]).reset_index(drop=True)


def split_of(rescuer_id: str, val: float = 0.15, test: float = 0.15) -> str:
    """Stable split by rescuer, so a rescuer's home never spans two splits."""
    u = int(hashlib.sha256(rescuer_id.encode()).hexdigest()[:8], 16) / 2**32
    return "test" if u < test else "val" if u < test + val else "train"


def add_split(photos: pd.DataFrame) -> pd.DataFrame:
    return photos.assign(split=photos["RescuerID"].map(split_of))


def gallery_and_queries(photos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First photo is the registered one, last is the "found" one; rows align by pet."""
    by_pet = photos.sort_values(["PetID", "photo"]).groupby("PetID")
    return by_pet.head(1).reset_index(drop=True), by_pet.tail(1).reset_index(drop=True)
