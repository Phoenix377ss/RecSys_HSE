"""Fit truncated EASE and save item weights."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from loguru import logger
import numpy as np
from scipy.sparse import csr_matrix, load_npz

from res_sys.config import MODELS_DIR


def _fit_ease(X: csr_matrix, lam: float) -> np.ndarray:
    """X: users × items → B (items × items), zero diagonal."""
    G = (X.T @ X).toarray().astype(np.float64)
    n = G.shape[0]
    G.flat[:: n + 1] += float(lam)
    P = np.linalg.inv(G)
    diag = np.diag(P).copy()
    diag[diag == 0] = 1e-12
    B = P / (-diag[:, None])
    np.fill_diagonal(B, 0.0)
    return B.astype(np.float32)


def train(
    als_cache_dir: Path = MODELS_DIR / "als_temporal_weighted",
    ckpt_dir: Path = MODELS_DIR / "ease_temporal",
    top_items: int = 5000,
    lam: float = 10000,
) -> None:
    matrix_path = als_cache_dir / "user_items.npz"
    if not matrix_path.exists():
        raise FileNotFoundError(f"Нет {matrix_path}. Сначала обучи weighted ALS (кэш матрицы).")

    X_full: csr_matrix = load_npz(matrix_path).tocsr().astype(np.float32)
    logger.info(f"loaded X {X_full.shape}, nnz={X_full.nnz:,}")
    col_sum = np.asarray(X_full.sum(axis=0)).ravel()
    item_idx = np.argsort(-col_sum)[: int(top_items)].astype(np.int64)
    logger.info(f"EASE fit n_items={len(item_idx)} λ={lam:g}")
    B = _fit_ease(X_full[:, item_idx], lam=lam)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ckpt_dir / "weights.npz", B=B, item_idx=item_idx)
    logger.success(f"EASE weights → {ckpt_dir / 'weights.npz'}")
