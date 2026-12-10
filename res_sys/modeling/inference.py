"""One inference call for every recommender.

`recommend` returns a frame with columns `user_id`, `item_id`, `score`.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
from tqdm import tqdm

from res_sys.modeling.models import Model


def test_labels(base_dir) -> tuple[np.ndarray, pd.DataFrame]:
    test = pd.read_parquet(base_dir / "test.parquet")[["user_id", "ground_truth"]]
    labels = test.explode("ground_truth").rename(columns={"ground_truth": "item_id"})
    labels["item_id"] = labels["item_id"].astype("int64")
    users = labels["user_id"].unique().astype(np.int64)
    return users, labels


def topk_frame(
    users: np.ndarray,
    scores_of,
    item_ids: np.ndarray,
    top_k: int,
    desc: str,
) -> pd.DataFrame:
    """`scores_of(batch)` returns a dense score matrix aligned with `item_ids`."""
    rows: list[dict] = []
    n_items = len(item_ids)
    kth = min(top_k, n_items) - 1
    for start in tqdm(range(0, len(users), 512), desc=desc):
        batch = users[start : start + 512]
        scores = scores_of(batch)
        chosen = np.argpartition(-scores, kth=kth, axis=1)[:, :top_k]
        for i, user in enumerate(batch):
            order = chosen[i]
            order = order[np.argsort(-scores[i, order])]
            for index in order[:top_k]:
                rows.append(
                    {
                        "user_id": int(user),
                        "item_id": int(item_ids[index]),
                        "score": float(scores[i, index]),
                    }
                )
    return pd.DataFrame(rows, columns=["user_id", "item_id", "score"])


def recommend(model: Model | str, **kwargs) -> pd.DataFrame:
    target = Model(model)
    module = importlib.import_module(target.entry("recommend"))
    frame = module.recommend(**kwargs)
    missing = {"user_id", "item_id", "score"} - set(frame.columns)
    if missing:
        raise TypeError(f"{target.value} recommend missing columns: {sorted(missing)}")
    return frame
