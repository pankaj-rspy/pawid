"""Colour-histogram baseline: the floor any learned model has to beat."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from . import WORKERS, data, dedupe, metrics


def colour_histogram(path: str, bins: int = 8) -> np.ndarray:
    with Image.open(path) as im:
        im.draft("RGB", (256, 256))
        px = np.asarray(im.convert("RGB").resize((96, 96))).reshape(-1, 3) // (256 // bins)
    idx = px[:, 0].astype(int) * bins * bins + px[:, 1] * bins + px[:, 2]
    h = np.sqrt(np.bincount(idx, minlength=bins**3).astype(np.float32))
    return h / np.linalg.norm(h)


def embed(paths, workers: int = WORKERS) -> np.ndarray:
    with ProcessPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(colour_histogram, paths, chunksize=64)))


def evaluate(photos) -> dict:
    g, q = data.gallery_and_queries(photos)
    ge, qe = embed(g["path"]), embed(q["path"])
    ids = (q["PetID"], g["PetID"])
    types = (q["Type"], g["Type"])
    return {
        "pets": len(g),
        "closed_set": metrics.closed_set(qe, ge, *ids, *types),
        "same_rescuer": metrics.same_rescuer_accuracy(
            qe, ge, *ids, q["RescuerID"], g["RescuerID"], *types
        ),
        "open_set": metrics.open_set(qe, ge, *ids, *types),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/petfinder-adoption-prediction"))
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    args = p.parse_args()
    photos = data.photo_index(args.data)
    photos, stats = dedupe.clean(photos, dedupe.hashes(photos["path"]))
    photos = data.add_split(photos)
    args.out.mkdir(exist_ok=True)
    photos.to_csv(args.out / "photos.csv", index=False)
    result = {"cleaning": stats, "val": evaluate(photos[photos["split"] == "val"])}
    (args.out / "baseline.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
