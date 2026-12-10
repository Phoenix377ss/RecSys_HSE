"""Temporal test metrics shared by every recommender."""

from __future__ import annotations

import pandas as pd


def recommendations(
    preds: pd.DataFrame, gt: pd.DataFrame, k: int
) -> list[tuple[list, set]]:
    """Top-k item ids per test user, paired with that user's relevant items."""
    relevant = gt.groupby("user_id")["item_id"].agg(set)
    ranked = (
        preds.sort_values(["user_id", "score"], ascending=[True, False])
        .groupby("user_id")["item_id"]
        .apply(list)
    )
    return [(list(ranked.get(user, []))[:k], set(items)) for user, items in relevant.items()]


def recall_at_k(preds: pd.DataFrame, gt: pd.DataFrame, k: int = 20) -> float:
    pairs = recommendations(preds, gt, k)
    hits = sum(len(set(rec) & items) for rec, items in pairs)
    denom = sum(len(items) for _, items in pairs)
    return hits / denom if denom else 0.0


def precision_at_k(preds: pd.DataFrame, gt: pd.DataFrame, k: int = 20) -> float:
    pairs = recommendations(preds, gt, k)
    hits = sum(len(set(rec) & items) for rec, items in pairs)
    n = len(pairs)
    return hits / (n * k) if n else 0.0


def hit_rate_at_k(preds: pd.DataFrame, gt: pd.DataFrame, k: int = 20) -> float:
    pairs = recommendations(preds, gt, k)
    hits = sum(len(set(rec) & items) > 0 for rec, items in pairs)
    n = len(pairs)
    return hits / n if n else 0.0


def map_at_k(preds: pd.DataFrame, gt: pd.DataFrame, k: int = 10) -> float:
    pairs = recommendations(preds, gt, k)
    if not pairs or k <= 0:
        return 0.0
    total = 0.0
    for rec, items in pairs:
        if not items:
            continue
        hit_count = 0
        score = 0.0
        for rank, item in enumerate(rec[:k], start=1):
            if item in items:
                hit_count += 1
                score += hit_count / rank
        total += score / min(len(items), k)
    return total / len(pairs)


def metrics_at_k(preds: pd.DataFrame, gt: pd.DataFrame, k: int = 20) -> dict:
    """Строка отчёта: Recall, Precision, HitRate на k и MAP@5, MAP@10."""
    return {
        "Recall@K": recall_at_k(preds, gt, k),
        "Precision@K": precision_at_k(preds, gt, k),
        "HitRate@K": hit_rate_at_k(preds, gt, k),
        "MAP@5": map_at_k(preds, gt, min(5, k)),
        "MAP@10": map_at_k(preds, gt, min(10, k)),
        "users": float(gt["user_id"].nunique()),
        "K": float(k),
    }


def item_popularity(train: pd.DataFrame) -> pd.Series:
    rows: list[int] = []
    for items in train["item_id"]:
        rows.extend(int(x) for x in items)
    return pd.Series(rows).value_counts()
