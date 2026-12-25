import torch

from pawid import gonogo


def test_variants_separate_animal_from_background():
    img = torch.zeros(3, 100, 100)
    img[0] = 1.0  # red room
    mask = torch.zeros(100, 100, dtype=torch.bool)
    mask[20:60, 30:70] = True
    img[:, mask] = torch.tensor([0.0, 0.0, 1.0])[:, None]  # blue animal
    full, animal, background = gonogo.variants(img, mask, 100, 100)
    assert animal[2].mean() > 0.95 and animal[0].mean() < 0.05
    assert background[2].max() < 0.6 and background[0].max() > 0.95
    assert full[0].max() > 0.95 and full[2].max() > 0.95


def test_no_clear_animal_is_skipped():
    mask = torch.zeros(100, 100, dtype=torch.bool)
    mask[0, 0] = True
    assert gonogo.variants(torch.zeros(3, 100, 100), mask, 100, 100) is None


def test_histogram_ignores_grey_fill():
    img = torch.full((3, 10, 10), gonogo.GREY / 255)
    img[:, :2] = 1.0
    h = gonogo.colour_histogram(img)
    assert (h > 0).sum() == 1
