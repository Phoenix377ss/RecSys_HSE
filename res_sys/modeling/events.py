"""Load T-ECD marketplace events from raw parquet shards."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

from loguru import logger
import numpy as np
import pandas as pd
from tqdm import tqdm


def _events_dir(raw_dir: Path) -> Path:
    return raw_dir / "dataset/small/marketplace/events"


def _add_day_hour(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if np.issubdtype(df["timestamp"].dtype, np.timedelta64):
        df["day"] = df["timestamp"].dt.days.astype("int32")
        df["hour"] = df["timestamp"].dt.components["hours"].astype("int8")
        df["timestamp"] = df["timestamp"].dt.total_seconds().astype("int64")
    else:
        df["day"] = df["timestamp"].dt.dayofyear.astype("int32")
        df["hour"] = df["timestamp"].dt.hour.astype("int8")
        df["timestamp"] = df["timestamp"].astype("int64") // 10**9
    return df


def load_clicks_with_day(
    raw_dir: Path,
    actions: tuple[str, ...] = ("click",),
) -> pd.DataFrame:
    """Clicks with day/hour (timestamp = timedelta in T-ECD)."""
    events_dir = _events_dir(raw_dir)
    files = sorted(events_dir.glob("*.pq"))
    if not files:
        raise FileNotFoundError(f"Нет events в {events_dir}. Сначала: make download")

    parts: list[pd.DataFrame] = []
    for f in tqdm(files, desc="load events"):
        df = pd.read_parquet(f, columns=["user_id", "item_id", "action_type", "timestamp"])
        df = df[df["action_type"].isin(actions)]
        if len(df) == 0:
            continue
        df = _add_day_hour(df)
        parts.append(df[["user_id", "item_id", "timestamp", "day", "hour"]])
    if not parts:
        raise RuntimeError(f"Нет событий типов {actions}")
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    logger.info(
        f"loaded clicks: {len(out):,} users={out.user_id.nunique():,} "
        f"items={out.item_id.nunique():,} days={out.day.min()}..{out.day.max()}"
    )
    return out


def load_events_with_day_action(
    raw_dir: Path,
    actions: tuple[str, ...] = ("view", "click", "like", "clickout"),
) -> pd.DataFrame:
    """Events with day/hour and action_type."""
    events_dir = _events_dir(raw_dir)
    files = sorted(events_dir.glob("*.pq"))
    if not files:
        raise FileNotFoundError(f"Нет events в {events_dir}. Сначала: make download")

    parts: list[pd.DataFrame] = []
    for f in tqdm(files, desc="load multi-action"):
        df = pd.read_parquet(f, columns=["user_id", "item_id", "action_type", "timestamp"])
        df = df[df["action_type"].isin(actions)]
        if len(df) == 0:
            continue
        df = _add_day_hour(df)
        parts.append(df[["user_id", "item_id", "action_type", "timestamp", "day", "hour"]])
    if not parts:
        raise RuntimeError(f"Нет событий типов {actions}")
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    logger.info(
        f"loaded multi-action: {len(out):,} users={out.user_id.nunique():,} "
        f"items={out.item_id.nunique():,} days={out.day.min()}..{out.day.max()}"
    )
    return out