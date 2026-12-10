"""Score the top popular items with a saved LogReg."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from res_sys.modeling.als.train import ensure_user_items
from res_sys.modeling.inference import test_labels
from res_sys.modeling.logreg.train import _features


def recommend(
    base_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    raw_dir: Path = RAW_DATA_DIR,
    als_cache_dir: Path = MODELS_DIR / "als_temporal_weighted",
    ckpt_dir: Path = MODELS_DIR / "logreg_temporal",
    n_candidates: int = 500,
    top_k: int = 20,
    users: np.ndarray | None = None,
) -> pd.DataFrame:
    weights_path = ckpt_dir / "logreg.joblib"
    if not weights_path.exists():
        raise FileNotFoundError(f"Нет {weights_path}. Сначала train('logreg').")

    saved = joblib.load(weights_path)
    model = saved["model"]
    scaler = saved["scaler"]
    matrix = ensure_user_items(base_dir, raw_dir, als_cache_dir)
    item_pop = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
    item_pop_log = np.log1p(item_pop)
    user_act_log = np.log1p(np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64))
    candidates = np.argsort(-item_pop)[:n_candidates]
    if users is None:
        users, _labels = test_labels(base_dir)

    rows = []
    for user in tqdm(users, desc="LogReg"):
        user = int(user)
        interaction = np.asarray(matrix[user, candidates].todense()).ravel().astype(np.float32)
        features = scaler.transform(
            _features(
                item_pop_log,
                user_act_log,
                np.full(n_candidates, user),
                candidates,
                interaction,
            )
        )
        scores = model.decision_function(features)
        chosen = np.argpartition(-scores, kth=top_k - 1)[:top_k]
        chosen = chosen[np.argsort(-scores[chosen])]
        for index in chosen:
            rows.append(
                {"user_id": user, "item_id": int(candidates[index]), "score": float(scores[index])}
            )
    return pd.DataFrame(rows, columns=["user_id", "item_id", "score"])
