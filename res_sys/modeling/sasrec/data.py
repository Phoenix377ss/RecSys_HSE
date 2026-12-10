"""Prepare temporal SASRec parquet sequences."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

from loguru import logger
import pandas as pd

from res_sys.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from res_sys.modeling.events import load_clicks_with_day


def _filter_interactions(
    df: pd.DataFrame,
    min_user_count: int,
    min_item_count: int,
    max_user_interactions: int,
) -> pd.DataFrame:
    df = df.sort_values(["user_id", "timestamp"])
    df = df.groupby("user_id", sort=False).tail(max_user_interactions).reset_index(drop=True)

    for _ in range(3):
        uc = df.groupby("user_id").size()
        ic = df.groupby("item_id").size()
        keep_u = uc[uc >= min_user_count].index
        keep_i = ic[ic >= min_item_count].index
        before = len(df)
        df = df[df.user_id.isin(keep_u) & df.item_id.isin(keep_i)].reset_index(drop=True)
        logger.info(f"filter pass: {before:,} → {len(df):,}")
        if len(df) == before:
            break
    logger.info(
        f"after filter: events={len(df):,} users={df.user_id.nunique():,} items={df.item_id.nunique():,}"
    )
    return df


def _bake(df: pd.DataFrame) -> pd.DataFrame:
    from replay.data.nn.utils import groupby_sequences

    return groupby_sequences(events=df, groupby_col="user_id", sort_col="timestamp")


def _add_gt(events_df: pd.DataFrame, gt_df: pd.DataFrame) -> pd.DataFrame:
    gt_to_join = gt_df[["user_id", "item_id"]].rename(columns={"item_id": "ground_truth"})
    return events_df.merge(gt_to_join, on="user_id", how="inner")


def prepare_temporal(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    test_days: int = 7,
    min_user_count: int = 5,
    min_item_count: int = 5,
    max_user_interactions: int = 100,
    seed: int = 42,
) -> None:
    """test = последние test_days дней, без последних 12ч последнего дня."""
    from replay.preprocessing import LabelEncoder, LabelEncodingRule
    from replay.splitters import LastNSplitter

    output_dir.mkdir(parents=True, exist_ok=True)
    clicks = load_clicks_with_day(raw_dir, actions=("click",))

    last_day = int(clicks["day"].max())
    clicks = clicks[~((clicks["day"] == last_day) & (clicks["hour"] >= 12))].reset_index(drop=True)
    train_raw = clicks[clicks["day"] <= last_day - test_days].copy()
    test_raw = clicks[clicks["day"] > last_day - test_days].copy()
    logger.info(
        f"temporal split last_day={last_day} test_days={test_days}: "
        f"train={len(train_raw):,} test={len(test_raw):,}"
    )

    train_filt = _filter_interactions(
        train_raw[["user_id", "item_id", "timestamp"]],
        min_user_count,
        min_item_count,
        max_user_interactions,
    )

    encoder = LabelEncoder([LabelEncodingRule("user_id"), LabelEncodingRule("item_id")])
    train_enc = encoder.fit_transform(train_filt)
    known_items = set(encoder.mapping["item_id"].keys())
    known_users = set(encoder.mapping["user_id"].keys())

    test_gt = test_raw[
        test_raw["user_id"].isin(known_users) & test_raw["item_id"].isin(known_items)
    ].copy()
    test_gt = encoder.transform(test_gt[["user_id", "item_id", "timestamp"]])
    logger.info(
        f"test GT after cold drop: events={len(test_gt):,} "
        f"users={test_gt.user_id.nunique():,} items={test_gt.item_id.nunique():,}"
    )

    splitter = LastNSplitter(
        N=1,
        divide_column="user_id",
        query_column="user_id",
        strategy="interactions",
        drop_cold_users=True,
        drop_cold_items=True,
    )
    val_events, val_gt = splitter.split(train_enc)
    train_events = val_events

    train_seq = _bake(train_events)
    val_seq = _add_gt(_bake(val_events), _bake(val_gt))

    full_train_seq = _bake(train_enc)
    gt_lists = (
        test_gt.groupby("user_id")["item_id"]
        .agg(list)
        .reset_index()
        .rename(columns={"item_id": "ground_truth"})
    )
    test_seq = full_train_seq.merge(gt_lists, on="user_id", how="inner")

    train_seq.to_parquet(output_dir / "train.parquet")
    val_seq.to_parquet(output_dir / "val.parquet")
    test_seq.to_parquet(output_dir / "test.parquet")
    encoder.save(output_dir / "encoder")

    meta = {
        "split": "temporal",
        "test_days": test_days,
        "last_day": last_day,
        "drop_last_12h": True,
        "n_train_users": int(len(train_seq)),
        "n_val_users": int(len(val_seq)),
        "n_test_users": int(len(test_seq)),
        "n_test_gt_events": int(len(test_gt)),
        "n_items": int(len(encoder.mapping["item_id"])),
        "n_users": int(len(encoder.mapping["user_id"])),
        "min_user_count": min_user_count,
        "min_item_count": min_item_count,
        "max_user_interactions": max_user_interactions,
        "seed": seed,
        "protocol": "notebook_2_baseline_top_pop",
    }
    pd.Series(meta).to_json(output_dir / "meta.json")
    logger.success(f"Prepared temporal SASRec data in {output_dir}: {meta}")