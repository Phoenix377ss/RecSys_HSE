"""Fit item–item cosine neighbors."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from loguru import logger
import numpy as np
from sklearn.preprocessing import normalize

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from res_sys.modeling.als.train import ensure_user_items


def train(
    base_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    raw_dir: Path = RAW_DATA_DIR,
    als_cache_dir: Path = MODELS_DIR / "als_temporal_weighted",
    ckpt_dir: Path = MODELS_DIR / "itemknn_temporal",
    top_items: int = 5000,
    n_neighbors: int = 100,
) -> None:
    matrix = ensure_user_items(base_dir, raw_dir, als_cache_dir)
    col_sum = np.asarray(matrix.sum(axis=0)).ravel()
    item_idx = np.argsort(-col_sum)[: int(top_items)].astype(np.int64)
    items = normalize(matrix[:, item_idx], norm="l2", axis=0)
    logger.info(f"ItemKNN cosine n_items={len(item_idx)} k={n_neighbors}")
    similarity = (items.T @ items).toarray().astype(np.float32)
    np.fill_diagonal(similarity, 0.0)
    neighbors = np.argpartition(-similarity, kth=n_neighbors, axis=1)[:, :n_neighbors]
    kept = np.zeros_like(similarity)
    rows = np.arange(similarity.shape[0])[:, None]
    kept[rows, neighbors] = similarity[rows, neighbors]
    kept[kept < 0] = 0

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "similarity.npz"
    np.savez(path, similarity=kept, item_idx=item_idx, n_neighbors=np.int32(n_neighbors))
    logger.success(f"ItemKNN → {path}")
