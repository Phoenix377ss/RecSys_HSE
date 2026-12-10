"""Fit truncated RDLAE and save item weights."""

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


def _fit_rdlae(X: csr_matrix, reg_p: float, drop_p: float, xi: float) -> np.ndarray:
    """Closed-form RDLAE as in jaewan7599/RDLAE_SIGIR2023."""
    G = (X.T @ X).toarray().astype(np.float64)
    n = G.shape[0]
    gamma = np.diag(G) * (drop_p / max(1.0 - drop_p, 1e-8)) + float(reg_p)
    G.flat[:: n + 1] += gamma
    C = np.linalg.inv(G)
    diag_C = np.diag(C).copy()
    diag_C[diag_C == 0] = 1e-12
    condition = (1.0 - gamma * diag_C) > float(xi)
    if not condition.any():
        W = C * (-gamma)
    else:
        lagrangian = ((1.0 - float(xi)) / diag_C - gamma) * condition.astype(np.float64)
        W = C * -(gamma + lagrangian)
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float32)


def train(
    als_cache_dir: Path = MODELS_DIR / "als_temporal_weighted",
    ckpt_dir: Path = MODELS_DIR / "rdlae_temporal",
    top_items: int = 5000,
    reg_p: float = 5000,
    drop_p: float = 0.5,
    xi: float = 0.0,
) -> None:
    matrix_path = als_cache_dir / "user_items.npz"
    if not matrix_path.exists():
        raise FileNotFoundError(f"Нет {matrix_path}")

    X_full: csr_matrix = load_npz(matrix_path).tocsr().astype(np.float32)
    logger.info(f"loaded X {X_full.shape}, nnz={X_full.nnz:,}")
    col_sum = np.asarray(X_full.sum(axis=0)).ravel()
    item_idx = np.argsort(-col_sum)[: int(top_items)].astype(np.int64)
    tag = f"RDLAE top{len(item_idx)} λ={reg_p:g} p={drop_p:g} ξ={xi:g}"
    logger.info(f"fit {tag}")
    W = _fit_rdlae(X_full[:, item_idx], reg_p=reg_p, drop_p=drop_p, xi=xi)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        ckpt_dir / "weights.npz",
        W=W,
        item_idx=item_idx,
        reg_p=np.float64(reg_p),
        drop_p=np.float64(drop_p),
        xi=np.float64(xi),
    )
    logger.success(f"{tag} → {ckpt_dir / 'weights.npz'}")
