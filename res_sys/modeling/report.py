"""Metrics on the temporal test and a CSV in reports/.

Pass `preds` from `recommend`, or omit them and the matching model is scored first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from res_sys.modeling.inference import recommend, test_labels
from res_sys.modeling.metrics import item_popularity, metrics_at_k
from res_sys.modeling.models import Model


def _toppop(data_dir: Path, users: np.ndarray, top_k: int) -> pd.DataFrame:
    items = item_popularity(pd.read_parquet(data_dir / "train.parquet")).index.to_numpy()[:top_k]
    return pd.DataFrame(
        [
            {"user_id": int(user), "item_id": int(item), "score": float(top_k - rank)}
            for user in users
            for rank, item in enumerate(items)
        ]
    )


def _ease_label(kwargs: dict) -> str:
    ckpt = kwargs.get("ckpt_dir", MODELS_DIR / "ease_temporal")
    lam = kwargs.get("lam", 10000)
    n_keep = len(np.load(ckpt / "weights.npz")["item_idx"])
    return f"EASE weighted top{n_keep} λ={lam:g}"


def _rdlae_label(kwargs: dict) -> str:
    ckpt = kwargs.get("ckpt_dir", MODELS_DIR / "rdlae_temporal")
    saved = np.load(ckpt / "weights.npz")
    return (
        f"RDLAE top{len(saved['item_idx'])} λ={float(saved['reg_p']):g} "
        f"p={float(saved['drop_p']):g} ξ={float(saved['xi']):g}"
    )


def _itemknn_label(kwargs: dict) -> str:
    ckpt = kwargs.get("ckpt_dir", MODELS_DIR / "itemknn_temporal")
    saved = np.load(ckpt / "similarity.npz")
    return f"ItemKNN cosine top{len(saved['item_idx'])} k={int(saved['n_neighbors'])}"


def _logreg_label(kwargs: dict) -> str:
    n_candidates = kwargs.get("n_candidates", 500)
    return f"LogReg (pop+hist features, top{n_candidates} cand)"


def _als_rows(reports_dir: Path) -> list[dict]:
    path = reports_dir / "sasrec_temporal_vs_als.csv"
    if not path.exists():
        return []
    saved = pd.read_csv(path)
    keep = saved[saved["model"].isin(["ALS (temporal, view/like/decay)", "ALS (view/like/decay)"])]
    return keep.to_dict("records")


@dataclass(frozen=True)
class _Spec:
    filename: str
    label: Callable[[dict], str]
    toppop: str | None = None
    toppop_first: bool = False
    extra: Callable[[Path], list[dict]] | None = None


_SPECS = {
    Model.ALS: _Spec("als_temporal.csv", lambda kwargs: "ALS (temporal, view/like/decay)"),
    Model.EASE: _Spec("ease_temporal.csv", _ease_label, toppop="Top-Pop", toppop_first=True),
    Model.ITEM_KNN: _Spec("itemknn_temporal.csv", _itemknn_label),
    Model.LOGREG: _Spec("logreg_temporal.csv", _logreg_label),
    Model.RDLAE: _Spec("rdlae_temporal.csv", _rdlae_label, toppop="Top-Pop", toppop_first=True),
    Model.SASREC: _Spec("sasrec_temporal_vs_toppop.csv", lambda kwargs: "SASRec-CE", toppop="Top-Pop"),
    Model.TWO_TOWER: _Spec(
        "two_tower_temporal.csv",
        lambda kwargs: "Two-Tower (temporal)",
        toppop="Top-Pop (temporal)",
        extra=_als_rows,
    ),
}


def report(
    model: Model | str,
    preds: pd.DataFrame | None = None,
    *,
    reports_dir: Path = REPORTS_DIR,
    **kwargs,
) -> pd.DataFrame:
    """Write Recall/Precision/HitRate/MAP for `preds`. Score the model when `preds` is omitted."""
    target = Model(model)
    spec = _SPECS[target]
    if preds is None:
        forwarded = {key: value for key, value in kwargs.items() if key != "lam"}
        preds = recommend(target, **forwarded)

    data_dir = kwargs.get("base_dir", kwargs.get("data_dir", PROCESSED_DATA_DIR / "sasrec_temporal"))
    top_k = int(kwargs.get("top_k", 20))
    users, gt = test_labels(data_dir)
    model_row = {"model": spec.label(kwargs), **metrics_at_k(preds, gt, k=top_k)}
    rows = [model_row]
    if spec.toppop:
        toppop = {"model": spec.toppop, **metrics_at_k(_toppop(data_dir, users, top_k), gt, k=top_k)}
        rows = [toppop, model_row] if spec.toppop_first else [model_row, toppop]
    if spec.extra:
        rows.extend(spec.extra(reports_dir))

    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / spec.filename
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.success(f"{model_row['model']}: Recall@K={model_row['Recall@K']:.5f} → {path}")
    return preds


def main() -> None:
    import sys

    try:
        model = Model(sys.argv[1])
    except (IndexError, ValueError):
        names = "|".join(item.value for item in Model)
        raise SystemExit(f"usage: python -m res_sys.modeling.report <{names}>") from None
    report(model)


if __name__ == "__main__":
    main()
