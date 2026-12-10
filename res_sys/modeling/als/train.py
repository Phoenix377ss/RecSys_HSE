"""Build the weighted user–item matrix and fit ALS factors."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from loguru import logger
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, load_npz, save_npz

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR

ACTION_W = {"view": 0.1, "click": 1.0, "like": 3.0, "clickout": 5.0}
HALF_LIFE = 30.0


def user_items_path(ckpt_dir: Path = MODELS_DIR / "als_temporal_weighted") -> Path:
    return ckpt_dir / "user_items.npz"


def ensure_user_items(
    base_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    raw_dir: Path = RAW_DATA_DIR,
    ckpt_dir: Path = MODELS_DIR / "als_temporal_weighted",
):
    """Load the cached matrix, or build it from raw events on the temporal train window."""
    path = user_items_path(ckpt_dir)
    if path.exists():
        matrix = load_npz(path).tocsr()
        logger.info(f"loaded ALS matrix {matrix.shape}, nnz={matrix.nnz:,}")
        return matrix

    from replay.preprocessing import LabelEncoder

    from res_sys.modeling.events import load_events_with_day_action

    meta = pd.read_json(base_dir / "meta.json", typ="series")
    last_day = int(meta["last_day"])
    test_days = int(meta["test_days"])
    encoder = LabelEncoder.load(base_dir / "encoder")
    known_users = set(encoder.mapping["user_id"].keys())
    known_items = set(encoder.mapping["item_id"].keys())

    events = load_events_with_day_action(raw_dir)
    events = events[events["action_type"].isin(ACTION_W)]
    events = events[~((events["day"] == last_day) & (events["hour"] >= 12))]
    events = events[events["day"] <= last_day - test_days]
    events = events[events["user_id"].isin(known_users) & events["item_id"].isin(known_items)]
    encoded = encoder.transform(events[["user_id", "item_id"]].copy())
    uid = encoded["user_id"].to_numpy()
    iid = encoded["item_id"].to_numpy()
    age = (events["day"].max() - events["day"]).to_numpy(dtype=np.float32)
    weights = events["action_type"].map(ACTION_W).astype("float32").to_numpy() * np.power(
        np.float32(0.5), age / HALF_LIFE
    )
    matrix = coo_matrix(
        (weights, (uid, iid)),
        shape=(int(uid.max()) + 1, int(iid.max()) + 1),
    ).tocsr()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_npz(path, matrix)
    logger.success(f"ALS matrix {matrix.shape}, nnz={matrix.nnz:,} → {path}")
    return matrix


def train(
    base_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    raw_dir: Path = RAW_DATA_DIR,
    ckpt_dir: Path = MODELS_DIR / "als_temporal_weighted",
    factors: int = 64,
    iterations: int = 20,
    regularization: float = 0.01,
    seed: int = 32,
) -> None:
    import implicit

    user_items = ensure_user_items(base_dir, raw_dir, ckpt_dir)
    model = implicit.als.AlternatingLeastSquares(
        factors=factors,
        iterations=iterations,
        regularization=regularization,
        random_state=seed,
    )
    model.fit(user_items)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "als_model.npz"
    np.savez(
        path,
        user_factors=np.asarray(model.user_factors),
        item_factors=np.asarray(model.item_factors),
    )
    logger.success(f"ALS factors → {path}")
