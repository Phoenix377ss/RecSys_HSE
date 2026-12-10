"""Fit LogReg on popularity, activity, and interaction features."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from loguru import logger
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from res_sys.modeling.als.train import ensure_user_items


def _gather(matrix, users: np.ndarray, items: np.ndarray) -> np.ndarray:
    out = np.zeros(len(users), dtype=np.float32)
    order = np.argsort(users, kind="mergesort")
    users_sorted = users[order]
    items_sorted = items[order]
    cuts = np.flatnonzero(np.diff(users_sorted)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(users_sorted)]
    for start, end in zip(starts, ends):
        user = int(users_sorted[start])
        cols = items_sorted[start:end]
        values = np.asarray(matrix[user, cols].todense()).ravel()
        out[order[start:end]] = values
    return out


def _features(item_pop_log, user_act_log, users, items, interaction) -> np.ndarray:
    pop = item_pop_log[items]
    act = user_act_log[users]
    return np.column_stack(
        [
            pop,
            act,
            np.log1p(interaction.astype(np.float64)),
            (interaction > 0).astype(np.float64),
            pop * act / 10.0,
        ]
    )


def train(
    base_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    raw_dir: Path = RAW_DATA_DIR,
    als_cache_dir: Path = MODELS_DIR / "als_temporal_weighted",
    ckpt_dir: Path = MODELS_DIR / "logreg_temporal",
    max_positives: int = 300_000,
    seed: int = 42,
) -> None:
    matrix = ensure_user_items(base_dir, raw_dir, als_cache_dir)
    n_items = matrix.shape[1]
    item_pop_log = np.log1p(np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64))
    user_act_log = np.log1p(np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64))

    sequences = pd.read_parquet(base_dir / "train.parquet")
    pairs = [
        (int(user), int(item))
        for user, items in zip(sequences["user_id"].to_numpy(), sequences["item_id"])
        for item in items
    ]
    positives = np.asarray(pairs, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if len(positives) > max_positives:
        positives = positives[rng.choice(len(positives), size=max_positives, replace=False)]
    negatives_user = positives[:, 0].copy()
    negatives_item = rng.integers(0, n_items, size=len(positives), dtype=np.int64)

    logger.info(f"LogReg positives={len(positives):,}")
    features = np.vstack(
        [
            _features(
                item_pop_log,
                user_act_log,
                positives[:, 0],
                positives[:, 1],
                _gather(matrix, positives[:, 0], positives[:, 1]),
            ),
            _features(
                item_pop_log,
                user_act_log,
                negatives_user,
                negatives_item,
                _gather(matrix, negatives_user, negatives_item),
            ),
        ]
    )
    labels = np.concatenate([np.ones(len(positives)), np.zeros(len(positives))])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = LogisticRegression(max_iter=200, n_jobs=2)
    model.fit(scaled, labels)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "logreg.joblib"
    joblib.dump({"model": model, "scaler": scaler}, path)
    logger.success(f"LogReg → {path}")
