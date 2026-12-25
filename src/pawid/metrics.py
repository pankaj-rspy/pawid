"""Retrieval metrics. Embeddings are L2-normalised, so dot product = cosine."""

import numpy as np


def _scores(query, gallery, q_type, g_type):
    s = np.asarray(query) @ np.asarray(gallery).T
    # A finder can always tell a cat from a dog.
    return np.where(np.asarray(q_type)[:, None] == np.asarray(g_type)[None, :], s, -np.inf)


def closed_set(query, gallery, q_pet, g_pet, q_type, g_type, ks=(1, 5, 10)) -> dict:
    """Every query pet is registered exactly once. Ties count against us."""
    s = _scores(query, gallery, q_type, g_type)
    match = np.asarray(q_pet)[:, None] == np.asarray(g_pet)[None, :]
    if not (match.sum(1) == 1).all():
        raise ValueError("each query needs exactly one gallery match")
    true = s[match][:, None]
    rank = (s >= true).sum(1)
    return {f"recall@{k}": float((rank <= k).mean()) for k in ks} | {
        "mrr": float((1 / rank).mean())
    }


def same_rescuer_accuracy(query, gallery, q_pet, g_pet, q_group, g_group, q_type, g_type):
    """Rank 1 among the same rescuer's pets only, with chance level.

    These photos share a home and camera, so a model that matches backgrounds
    instead of animals falls towards chance here.
    """
    s = _scores(query, gallery, q_type, g_type)
    same = (np.asarray(q_group)[:, None] == np.asarray(g_group)[None, :]) & np.isfinite(s)
    match = np.asarray(q_pet)[:, None] == np.asarray(g_pet)[None, :]
    hard = same.sum(1) >= 2
    if not hard.any():
        return {"n": 0, "accuracy": float("nan"), "chance": float("nan")}
    s, same, match = s[hard], same[hard], match[hard]
    best_other = np.where(same & ~match, s, -np.inf).max(1)
    return {
        "n": int(hard.sum()),
        "accuracy": float((s[match] > best_other).mean()),
        "chance": float((1 / same.sum(1)).mean()),
    }


def open_set(query, gallery, q_pet, g_pet, q_type, g_type, false_alarm=0.01) -> dict:
    """Hit rate when at most `false_alarm` of unregistered pets raise an alert.

    Each query's own gallery entry is hidden to simulate an unregistered pet.
    The threshold is fitted on the same queries, so set it on val, not test.
    """
    s = _scores(query, gallery, q_type, g_type)
    match = np.asarray(q_pet)[:, None] == np.asarray(g_pet)[None, :]
    impostor = np.where(match, -np.inf, s).max(1)
    threshold = float(np.quantile(impostor, 1 - false_alarm, method="higher"))
    true = s[match]
    hit = (true > threshold) & (true > impostor)
    return {"threshold": threshold, "hit_rate": float(hit.mean())}
