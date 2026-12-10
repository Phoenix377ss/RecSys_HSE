"""Score truncated RDLAE from saved weights."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR
from res_sys.modeling.inference import test_labels, topk_frame


def recommend(
    base_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    als_cache_dir: Path = MODELS_DIR / "als_temporal_weighted",
    ckpt_dir: Path = MODELS_DIR / "rdlae_temporal",
    top_k: int = 20,
    users: np.ndarray | None = None,
) -> pd.DataFrame:
    weights_path = ckpt_dir / "weights.npz"
    matrix_path = als_cache_dir / "user_items.npz"
    if not weights_path.exists():
        raise FileNotFoundError(f"Нет {weights_path}. Сначала train('rdlae').")
    if not matrix_path.exists():
        raise FileNotFoundError(f"Нет {matrix_path}")

    weights = np.load(weights_path)
    item_ids = weights["item_idx"].astype(np.int64)
    user_items: csr_matrix = load_npz(matrix_path).tocsr().astype(np.float32)[:, item_ids]
    weights_w = weights["W"]
    if users is None:
        users, _labels = test_labels(base_dir)
    return topk_frame(users, lambda batch: user_items[batch] @ weights_w, item_ids, top_k, "RDLAE")
