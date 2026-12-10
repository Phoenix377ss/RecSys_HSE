"""Recommend with saved ALS factors."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR
from res_sys.modeling.als.train import ensure_user_items
from res_sys.modeling.inference import test_labels


def recommend(
    base_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    ckpt_dir: Path = MODELS_DIR / "als_temporal_weighted",
    factors: int = 64,
    regularization: float = 0.01,
    top_k: int = 20,
    users: np.ndarray | None = None,
) -> pd.DataFrame:
    import implicit

    weights_path = ckpt_dir / "als_model.npz"
    if not weights_path.exists():
        raise FileNotFoundError(f"Нет {weights_path}. Сначала train('als').")

    user_items = ensure_user_items(base_dir=base_dir, ckpt_dir=ckpt_dir)
    saved = np.load(weights_path)
    model = implicit.als.AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        random_state=32,
    )
    model.user_factors = saved["user_factors"]
    model.item_factors = saved["item_factors"]
    if users is None:
        users, _labels = test_labels(base_dir)

    rows = []
    for start in range(0, len(users), 512):
        batch = users[start : start + 512]
        ids, scores = model.recommend(
            userid=batch,
            user_items=user_items[batch],
            N=top_k,
            filter_already_liked_items=False,
        )
        for user, rec_ids, rec_scores in zip(batch, ids, scores):
            for item_id, score in zip(rec_ids, rec_scores):
                rows.append({"user_id": int(user), "item_id": int(item_id), "score": float(score)})
    return pd.DataFrame(rows, columns=["user_id", "item_id", "score"])
