import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pawid import baseline, data, metrics


@pytest.fixture
def root(tmp_path):
    """Synthetic pets: p0-p5 are single, p6 is a litter, p7 has one photo."""
    (tmp_path / "train").mkdir()
    (tmp_path / "train_images").mkdir()
    pd.DataFrame(
        {
            "PetID": [f"p{i}" for i in range(8)],
            "RescuerID": [f"r{i // 2}" for i in range(8)],
            "Type": [1, 1, 2, 2, 1, 2, 1, 1],
            "Quantity": [1, 1, 1, 1, 1, 1, 3, 1],
        }
    ).to_csv(tmp_path / "train" / "train.csv", index=False)
    for i in range(8):
        for n in range(1, 2 if i == 7 else 4):
            colour = (i * 32 + 5, 255 - i * 32, 40)
            Image.new("RGB", (120, 90), colour).save(
                tmp_path / "train_images" / f"p{i}-{n}.jpg"
            )
    return tmp_path


def test_index_drops_litters_and_single_photos(root):
    photos = data.photo_index(root)
    assert set(photos["PetID"]) == {f"p{i}" for i in range(6)}
    assert len(photos) == 18


def test_photos_order_numerically():
    photos = pd.DataFrame({"PetID": ["a"] * 3, "photo": [10, 2, 1], "path": list("xyz")})
    g, q = data.gallery_and_queries(photos)
    assert (g["photo"][0], q["photo"][0]) == (1, 10)


def test_split_is_by_rescuer_and_sized():
    s = pd.Series([data.split_of(f"r{i}") for i in range(20000)]).value_counts(normalize=True)
    assert s["test"] == pytest.approx(0.15, abs=0.01)
    assert s["val"] == pytest.approx(0.15, abs=0.01)


def test_baseline_end_to_end(root):
    r = baseline.evaluate(data.photo_index(root))
    assert r["closed_set"]["recall@1"] == 1
    assert r["same_rescuer"] == {"n": 4, "accuracy": 1.0, "chance": 0.5}


def test_constant_embedding_gets_no_credit():
    e, ids, one = np.ones((4, 1)), list("abcd"), [1] * 4
    assert metrics.closed_set(e, e, ids, ids, one, one)["recall@1"] == 0
    assert metrics.same_rescuer_accuracy(e, e, ids, ids, one, one, one, one)["accuracy"] == 0
    assert metrics.open_set(e, e, ids, ids, one, one)["hit_rate"] == 0


def test_background_matching_is_exposed():
    """Embedding encodes only the home: rank among housemates earns nothing."""
    e = np.repeat(np.eye(2), 2, axis=0)
    ids, home, one = list("abcd"), [0, 0, 1, 1], [1] * 4
    assert metrics.closed_set(e, e, ids, ids, one, one, ks=(2,))["recall@2"] == 1
    assert metrics.same_rescuer_accuracy(e, e, ids, ids, home, home, one, one)["accuracy"] == 0


def test_open_set_known_values():
    g = np.eye(3)
    q = np.array([[1, 0, 0], [0, 1, 0], [0.8, 0, 0.6]])
    r = metrics.open_set(q, g, list("abc"), list("abc"), [1] * 3, [1] * 3)
    assert r["threshold"] == pytest.approx(0.8)
    assert r["hit_rate"] == pytest.approx(2 / 3)


def test_gallery_and_queries_rows_align():
    photos = pd.DataFrame(
        {"PetID": list("babba"), "photo": [1, 2, 3, 5, 9], "path": list("vwxyz")}
    )
    g, q = data.gallery_and_queries(photos)
    assert list(g["PetID"]) == list(q["PetID"]) == ["a", "b"]
    assert list(q["photo"]) == [9, 5]
