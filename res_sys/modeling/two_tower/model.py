"""Two-Tower."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

from loguru import logger
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from res_sys.modeling.events import load_events_with_day_action
from res_sys.modeling.sasrec.runtime import _enable_mps_under_rosetta

ACTION_W = {"view": 0.1, "click": 1.0, "like": 3.0, "clickout": 5.0}
HALF_LIFE = 30.0


class TwoTower(nn.Module):
    def __init__(self, n_items: int, dim: int = 64, hidden: int = 128):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, dim, padding_idx=None)
        self.user_mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )
        nn.init.xavier_uniform_(self.item_emb.weight)

    def encode_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_mlp(self.item_emb(item_ids)), dim=-1)

    def encode_users(self, hist: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        # hist: [B, L], weights: [B, L]
        emb = self.item_emb(hist)  # [B, L, D]
        w = weights.unsqueeze(-1)
        pooled = (emb * w).sum(dim=1) / w.sum(dim=1).clamp_min(1e-6)
        return F.normalize(self.user_mlp(pooled), dim=-1)

    def forward(self, hist, weights, pos_items):
        u = self.encode_users(hist, weights)
        i = self.encode_items(pos_items)
        return u, i


def _device() -> torch.device:
    _enable_mps_under_rosetta()
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_weighted_history(
    base_dir: Path,
    raw_dir: Path,
    max_hist: int = 50,
    test_days: int = 7,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], list[tuple[int, int]], int]:
    """user -> (item_ids, weights); click positives (user, item); n_items."""
    from replay.preprocessing import LabelEncoder

    encoder = LabelEncoder.load(base_dir / "encoder")
    known_users = set(encoder.mapping["user_id"].keys())
    known_items = set(encoder.mapping["item_id"].keys())
    n_items = len(encoder.mapping["item_id"])
    meta = pd.read_json(base_dir / "meta.json", typ="series")
    last_day = int(meta.get("last_day", 1308))

    events = load_events_with_day_action(raw_dir, actions=("view", "click", "like", "clickout"))
    events = events[~((events["day"] == last_day) & (events["hour"] >= 12))]
    train = events[events["day"] <= last_day - test_days].copy()
    del events
    train = train[train["user_id"].isin(known_users) & train["item_id"].isin(known_items)]

    enc = encoder.transform(train[["user_id", "item_id"]].copy())
    train = train.assign(uid=enc["user_id"].to_numpy(), iid=enc["item_id"].to_numpy())
    age = (train["day"].max() - train["day"]).to_numpy(dtype=np.float32)
    w = train["action_type"].map(ACTION_W).astype("float32").to_numpy() * np.power(
        np.float32(0.5), age / np.float32(HALF_LIFE)
    )
    train = train.assign(w=w)

    # histories + click positives
    hist: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    positives: list[tuple[int, int]] = []
    for uid, g in tqdm(train.groupby("uid", sort=False), desc="build hist"):
        g = g.sort_values("timestamp")
        iids = g["iid"].to_numpy(dtype=np.int64)
        ws = g["w"].to_numpy(dtype=np.float32)
        actions = g["action_type"].to_numpy()
        if len(iids) > max_hist:
            iids, ws, actions = iids[-max_hist:], ws[-max_hist:], actions[-max_hist:]
        hist[int(uid)] = (iids, ws)
        for iid, act in zip(iids, actions):
            if act == "click":
                positives.append((int(uid), int(iid)))

    logger.info(
        f"users with hist={len(hist):,} click-positives={len(positives):,} n_items={n_items}"
    )
    return hist, positives, n_items


class ClickDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        hist: dict[int, tuple[np.ndarray, np.ndarray]],
        positives: list[tuple[int, int]],
        max_hist: int = 50,
    ):
        self.hist = hist
        self.positives = [p for p in positives if p[0] in hist]
        self.max_hist = max_hist

    def __len__(self) -> int:
        return len(self.positives)

    def __getitem__(self, idx: int):
        uid, pos = self.positives[idx]
        iids, ws = self.hist[uid]
        # exclude positive occurrence (best-effort: drop matching ids)
        mask = iids != pos
        if mask.any():
            iids, ws = iids[mask], ws[mask]
        if len(iids) == 0:
            iids = np.array([pos], dtype=np.int64)
            ws = np.array([1.0], dtype=np.float32)
        if len(iids) > self.max_hist:
            iids, ws = iids[-self.max_hist :], ws[-self.max_hist :]
        L = self.max_hist
        hist_pad = np.zeros(L, dtype=np.int64)
        w_pad = np.zeros(L, dtype=np.float32)
        hist_pad[-len(iids) :] = iids
        w_pad[-len(ws) :] = ws
        return (
            torch.from_numpy(hist_pad),
            torch.from_numpy(w_pad),
            torch.tensor(pos, dtype=torch.long),
            torch.tensor(uid, dtype=torch.long),
        )


def _infonce(u: torch.Tensor, i: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = (u @ i.T) / temperature
    labels = torch.arange(u.size(0), device=u.device)
    return F.cross_entropy(logits, labels)


def train(
    base_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    raw_dir: Path = RAW_DATA_DIR,
    ckpt_dir: Path = MODELS_DIR / "two_tower_temporal",
    dim: int = 64,
    hidden: int = 128,
    max_hist: int = 50,
    batch_size: int = 512,
    max_epochs: int = 5,
    lr: float = 1e-3,
    max_train_pairs: int = 500_000,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _device()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cache = ckpt_dir / "hist_cache.pt"
    if cache.exists():
        data = torch.load(cache, map_location="cpu", weights_only=False)
        hist = data["hist"]
        positives = data["positives"]
        n_items = int(data["n_items"])
        logger.info(f"loaded hist cache users={len(hist)} positives={len(positives)}")
    else:
        hist, positives, n_items = _build_weighted_history(base_dir, raw_dir, max_hist=max_hist)
        torch.save({"hist": hist, "positives": positives, "n_items": n_items}, cache)
        logger.info(f"saved hist cache → {cache}")

    if len(positives) > max_train_pairs:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(positives), size=max_train_pairs, replace=False)
        positives = [positives[i] for i in idx]
        logger.info(f"subsampled positives → {len(positives):,}")

    ds = ClickDataset(hist, positives, max_hist=max_hist)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True
    )
    model = TwoTower(n_items=n_items, dim=dim, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    best_loss = float("inf")
    for epoch in range(max_epochs):
        model.train()
        total = 0.0
        n = 0
        pbar = tqdm(loader, desc=f"epoch {epoch}")
        for hist_b, w_b, pos_b, _uid in pbar:
            hist_b = hist_b.to(device)
            w_b = w_b.to(device)
            pos_b = pos_b.to(device)
            u, i = model(hist_b, w_b, pos_b)
            loss = _infonce(u, i)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            n += 1
            pbar.set_postfix(loss=total / n)
        avg = total / max(n, 1)
        logger.info(f"epoch {epoch}: loss={avg:.4f}")
        if avg < best_loss:
            best_loss = avg
            torch.save(
                {
                    "model": model.state_dict(),
                    "n_items": n_items,
                    "dim": dim,
                    "hidden": hidden,
                    "max_hist": max_hist,
                },
                ckpt_dir / "best.pt",
            )
            logger.success(f"saved best.pt loss={best_loss:.4f}")


def recommend(
    base_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    ckpt_dir: Path = MODELS_DIR / "two_tower_temporal",
    top_k: int = 20,
    batch_users: int = 256,
    users: np.ndarray | None = None,
) -> pd.DataFrame:
    device = _device()
    ckpt = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    model = TwoTower(n_items=ckpt["n_items"], dim=ckpt["dim"], hidden=ckpt["hidden"])
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    cache = torch.load(ckpt_dir / "hist_cache.pt", map_location="cpu", weights_only=False)
    hist: dict = cache["hist"]
    max_hist = int(ckpt["max_hist"])

    if users is None:
        from res_sys.modeling.inference import test_labels

        users, _labels = test_labels(base_dir)

    # precompute all item vectors
    with torch.no_grad():
        all_items = torch.arange(ckpt["n_items"], device=device)
        item_mat = model.encode_items(all_items)  # [N, D]

    rows = []
    for start in tqdm(range(0, len(users), batch_users), desc="predict"):
        batch_u = users[start : start + batch_users]
        hist_pad = np.zeros((len(batch_u), max_hist), dtype=np.int64)
        w_pad = np.zeros((len(batch_u), max_hist), dtype=np.float32)
        for i, u in enumerate(batch_u):
            u = int(u)
            if u not in hist:
                continue
            iids, ws = hist[u]
            if len(iids) > max_hist:
                iids, ws = iids[-max_hist:], ws[-max_hist:]
            hist_pad[i, -len(iids) :] = iids
            w_pad[i, -len(ws) :] = ws
        with torch.no_grad():
            u_vec = model.encode_users(
                torch.from_numpy(hist_pad).to(device),
                torch.from_numpy(w_pad).to(device),
            )
            scores = u_vec @ item_mat.T  # [B, N]
            topk = torch.topk(scores, k=top_k, dim=1)
        for i, u in enumerate(batch_u):
            for rank, (it, sc) in enumerate(
                zip(topk.indices[i].tolist(), topk.values[i].tolist())
            ):
                rows.append({"user_id": int(u), "item_id": int(it), "score": float(sc)})

    return pd.DataFrame(rows, columns=["user_id", "item_id", "score"])
