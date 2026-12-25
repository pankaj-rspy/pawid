import numpy as np
import pytest

from pawid import analysis


def test_ranks_ignore_other_species_and_count_ties():
    g = np.array([[1.0, 0], [1.0, 0], [0, 1.0]])
    r, _ = analysis.ranks(g, g, [1, 1, 1], [1, 1, 1])
    assert list(r) == [2, 2, 1]
    r, _ = analysis.ranks(g, g, [1, 2, 1], [1, 2, 1])
    assert list(r) == [1, 1, 1]


def test_interval_is_wider_when_rescuers_cluster():
    hits = np.repeat([0, 1] * 20, 10)
    spread = lambda c: np.ptp(analysis.interval(hits, c))
    assert spread(np.repeat(np.arange(40), 10)) > 2 * spread(np.arange(400))


def test_gallery_size_with_random_scores_matches_chance():
    s = np.random.default_rng(0).random((400, 400))
    t = analysis.by_gallery_size(s, sizes=(10, 100), draws=5)
    assert t["top1"][0] == pytest.approx(0.1, abs=0.03)
    assert t["top10"][1] == pytest.approx(0.1, abs=0.03)


def test_alerts_exclude_the_right_pet_and_other_species():
    from pawid import final

    s = np.full((6, 6), 0.1)
    np.fill_diagonal(s, 0.9)
    s[:, 5] = -np.inf
    s[5, 5] = 0.9
    s[5, :5] = 0.1
    right, wrong = final.alerts(s, n=4, draws=5)
    assert (right == 0.9).all() and (wrong == 0.1).all()
