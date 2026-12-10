"""SASRec predictions on the temporal test."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR
from res_sys.modeling.sasrec.runtime import (
    _build_schema,
    _enable_mps_under_rosetta,
    _make_sasrec,
)


def _predict_temporal_topk(
    *,
    data_dir: Path,
    ckpt_dir: Path,
    max_seq_len: int,
    embedding_dim: int,
    num_blocks: int,
    num_heads: int,
    dropout: float,
    batch_size: int,
    top_k: int,
    loss_name: str,
    num_negatives: int,
    gbce_alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preds + GT для temporal test.parquet."""
    import lightning as L
    from replay.data.nn import ParquetModule
    from replay.nn.lightning import LightningModule
    from replay.nn.lightning.callback import PandasTopItemsCallback
    from replay.nn.transform.template import make_default_sasrec_transforms
    from replay.preprocessing import LabelEncoder

    loss_file = ckpt_dir / "loss_name.txt"
    if loss_file.exists():
        loss_name = loss_file.read_text().strip() or loss_name

    encoder = LabelEncoder.load(data_dir / "encoder")
    n_items = len(encoder.mapping["item_id"])
    best_path = (ckpt_dir / "best_path.txt").read_text().strip()
    if not best_path:
        ckpts = sorted((ckpt_dir / "checkpoints").glob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"Нет checkpoint в {ckpt_dir}")
        best_path = str(ckpts[-1])

    tensor_schema = _build_schema(n_items, embedding_dim)
    transforms = make_default_sasrec_transforms(tensor_schema)
    sasrec = _make_sasrec(
        tensor_schema,
        embedding_dim=embedding_dim,
        max_seq_len=max_seq_len,
        num_heads=num_heads,
        num_blocks=num_blocks,
        dropout=dropout,
        loss_name=loss_name,
        n_items=n_items,
        num_negatives=num_negatives,
        gbce_alpha=gbce_alpha,
    )
    _enable_mps_under_rosetta()
    model = LightningModule.load_from_checkpoint(best_path, model=sasrec)
    model.eval()

    parquet_module = ParquetModule(
        predict_path=data_dir / "test.parquet",
        batch_size=batch_size,
        metadata={
            "predict": {
                "user_id": {},
                "item_id": {
                    "shape": max_seq_len,
                    "padding": tensor_schema["item_id"].padding_value,
                },
            }
        },
        transforms=transforms,
        config={},
    )
    pred_cb = PandasTopItemsCallback(
        top_k=top_k,
        query_column="user_id",
        item_column="item_id",
        rating_column="score",
    )
    trainer = L.Trainer(callbacks=[pred_cb], logger=False, inference_mode=True, accelerator="auto")
    trainer.predict(model, datamodule=parquet_module, return_predictions=False)
    preds = (
        pred_cb.get_result()
        .sort_values(["user_id", "score"], ascending=[True, False])
        .groupby("user_id", sort=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    test = pd.read_parquet(data_dir / "test.parquet")[["user_id", "ground_truth"]]
    gt = test.explode("ground_truth").rename(columns={"ground_truth": "item_id"})
    gt["item_id"] = gt["item_id"].astype("int64")
    return preds, gt


def recommend(
    data_dir: Path = PROCESSED_DATA_DIR / "sasrec_temporal",
    ckpt_dir: Path = MODELS_DIR / "sasrec_temporal",
    max_seq_len: int = 50,
    embedding_dim: int = 64,
    num_blocks: int = 3,
    num_heads: int = 2,
    dropout: float = 0.3,
    batch_size: int = 256,
    top_k: int = 20,
    loss: str = "ce",
    num_negatives: int = 128,
    gbce_alpha: float = 0.75,
) -> pd.DataFrame:
    preds, _gt = _predict_temporal_topk(
        data_dir=data_dir,
        ckpt_dir=ckpt_dir,
        max_seq_len=max_seq_len,
        embedding_dim=embedding_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        dropout=dropout,
        batch_size=batch_size,
        top_k=top_k,
        loss_name=loss,
        num_negatives=num_negatives,
        gbce_alpha=gbce_alpha,
    )
    return preds
