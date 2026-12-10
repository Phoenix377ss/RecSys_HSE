"""SASRec runtime: build and train helpers."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

from loguru import logger

from res_sys.config import MODELS_DIR, PROCESSED_DATA_DIR

DATA_DIR = PROCESSED_DATA_DIR / "sasrec_temporal"
CKPT_DIR = MODELS_DIR / "sasrec_temporal"


def _apply_resource_limits(threads: int = 2, low_power: bool = False) -> None:
    import torch

    threads = max(1, int(threads))
    if low_power:
        threads = min(threads, 2)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # уже инициализирован
    logger.info(f"resource limits: torch/OMP threads={threads} low_power={low_power}")


def _enable_mps_under_rosetta() -> None:
    import platform

    import torch

    if not torch.backends.mps.is_available():
        return
    if platform.processor() in ("arm", "arm64"):
        return

    def _patch(cls) -> None:
        @staticmethod
        def _is_available() -> bool:
            return bool(torch.backends.mps.is_available())

        old = getattr(cls, "is_available", None)
        if old is not None and hasattr(old, "cache_clear"):
            old.cache_clear()
        cls.is_available = _is_available  # type: ignore[method-assign]

    from lightning.fabric.accelerators.mps import MPSAccelerator as FabricMPS
    from lightning.pytorch.accelerators.mps import MPSAccelerator as PTLMPS

    _patch(FabricMPS)
    _patch(PTLMPS)
    logger.info("MPS enabled under Rosetta (Lightning processor check bypassed)")


def _stabilize_attention_mask(sasrec) -> None:
    """Replace -inf attention masks with finfo.min (NaN-safe under Rosetta/MPS)."""
    import torch

    builder = sasrec.body.attn_mask_builder
    encoder = sasrec.body.encoder
    if getattr(sasrec, "_replay_stable_mask", False):
        return

    min_value = torch.finfo(torch.float32).min

    def builder_forward_stable(feature_tensor, padding_mask):  # type: ignore[no-untyped-def]
        was_training = builder.training
        builder.training = False
        try:
            return builder.__class__.forward(builder, feature_tensor, padding_mask)
        finally:
            builder.training = was_training

    def encoder_forward_stable(  # type: ignore[no-untyped-def]
        feature_tensors,
        input_embeddings,
        padding_mask,
        attention_mask,
    ):
        seqs = input_embeddings
        key_padding_mask = torch.zeros_like(padding_mask, dtype=torch.float32).masked_fill_(
            padding_mask.logical_not(), min_value
        )
        for i in range(encoder.num_blocks):
            query = encoder.attention_layernorms[i](seqs)
            attn_emb, _ = encoder.attention_layers[i](
                query,
                seqs,
                seqs,
                attn_mask=attention_mask,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            seqs = query + attn_emb
            seqs = encoder.forward_layernorms[i](seqs)
            seqs = encoder.forward_layers[i](seqs)
        return seqs

    builder.forward = builder_forward_stable  # type: ignore[method-assign]
    encoder.forward = encoder_forward_stable  # type: ignore[method-assign]
    sasrec._replay_stable_mask = True


LOSS_CHOICES = ("ce", "bce", "bpr", "sampled_softmax", "gbce")
SAMPLED_LOSSES = frozenset({"bpr", "sampled_softmax", "gbce"})


def _build_schema(n_items: int, embedding_dim: int):
    from replay.data import FeatureHint, FeatureType
    from replay.data.nn import TensorFeatureInfo, TensorSchema

    return TensorSchema(
        [
            TensorFeatureInfo(
                name="item_id",
                is_seq=True,
                padding_value=n_items,
                cardinality=n_items,
                embedding_dim=embedding_dim,
                feature_type=FeatureType.CATEGORICAL,
                feature_hint=FeatureHint.ITEM_ID,
            )
        ]
    )


def _build_loss(loss_name: str, n_items: int, num_negatives: int, gbce_alpha: float):
    from replay.nn.loss import BCE, CE, CESampled

    from res_sys.modeling.sasrec.losses import BPRSampled, GBCESampled

    pad = n_items  # padding_value == cardinality в схеме
    if loss_name == "ce":
        return CE(ignore_index=pad)
    if loss_name == "bce":
        return BCE()
    if loss_name == "sampled_softmax":
        return CESampled(ignore_index=pad)
    if loss_name == "bpr":
        return BPRSampled()
    if loss_name == "gbce":
        return GBCESampled(n_items=n_items, num_negatives=num_negatives, alpha=gbce_alpha)
    raise ValueError(f"Unknown loss={loss_name}. Choose from {LOSS_CHOICES}")


def _build_transforms(tensor_schema, loss_name: str, n_items: int, num_negatives: int):
    from replay.nn.transform import UniformNegativeSamplingTransform
    from replay.nn.transform.template import make_default_sasrec_transforms

    transforms = make_default_sasrec_transforms(tensor_schema)
    if loss_name in SAMPLED_LOSSES:
        if num_negatives >= n_items:
            raise ValueError(f"num_negatives ({num_negatives}) must be < n_items ({n_items})")
        transforms["train"] = list(transforms["train"]) + [
            UniformNegativeSamplingTransform(
                cardinality=n_items,
                num_negative_samples=num_negatives,
            )
        ]
    return transforms


def _make_sasrec(
    tensor_schema,
    *,
    embedding_dim: int,
    max_seq_len: int,
    num_heads: int,
    num_blocks: int,
    dropout: float,
    loss_name: str,
    n_items: int,
    num_negatives: int,
    gbce_alpha: float,
):
    from replay.nn.sequential import SasRec

    sasrec = SasRec.from_params(
        schema=tensor_schema,
        embedding_dim=embedding_dim,
        max_sequence_length=max_seq_len,
        num_heads=num_heads,
        num_blocks=num_blocks,
        dropout=dropout,
    )
    loss = _build_loss(loss_name, n_items, num_negatives, gbce_alpha)
    sasrec.loss = loss
    sasrec.loss.logits_callback = sasrec.get_logits
    _stabilize_attention_mask(sasrec)
    return sasrec


def _train_one(
    *,
    data_dir: Path,
    ckpt_dir: Path,
    loss_name: str,
    max_seq_len: int,
    embedding_dim: int,
    num_blocks: int,
    num_heads: int,
    dropout: float,
    batch_size: int,
    max_epochs: int,
    seed: int,
    num_negatives: int,
    gbce_alpha: float,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    threads: int = 2,
    low_power: bool = False,
    accelerator: str = "auto",
    check_val_every_n_epoch: int = 1,
) -> tuple[str, float | None]:
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from replay.data.nn import ParquetModule
    from replay.nn.lightning import LightningModule
    from replay.nn.lightning.callback import ComputeMetricsCallback
    from replay.nn.lightning.optimizer import OptimizerFactory
    from replay.preprocessing import LabelEncoder

    _apply_resource_limits(threads=threads, low_power=low_power)
    if not low_power and accelerator in ("auto", "mps"):
        _enable_mps_under_rosetta()
    L.seed_everything(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    encoder = LabelEncoder.load(data_dir / "encoder")
    n_items = len(encoder.mapping["item_id"])
    logger.info(
        f"train loss={loss_name} items={n_items:,} "
        f"emb={embedding_dim} blocks={num_blocks} heads={num_heads} "
        f"drop={dropout} seq={max_seq_len} lr={lr} wd={weight_decay} "
        f"neg={num_negatives if loss_name in SAMPLED_LOSSES else '-'}"
    )

    tensor_schema = _build_schema(n_items, embedding_dim)
    transforms = _build_transforms(tensor_schema, loss_name, n_items, num_negatives)
    metadata = {
        "train": {
            "item_id": {
                "shape": max_seq_len + 1,
                "padding": tensor_schema["item_id"].padding_value,
            },
        },
        "validate": {
            "item_id": {"shape": max_seq_len, "padding": tensor_schema["item_id"].padding_value},
            "ground_truth": {"shape": 1, "padding": -1},
        },
    }
    parquet_module = ParquetModule(
        train_path=data_dir / "train.parquet",
        validate_path=data_dir / "val.parquet",
        batch_size=batch_size,
        metadata=metadata,
        transforms=transforms,
        config={},
    )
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
    model = LightningModule(
        sasrec,
        optimizer_factory=OptimizerFactory(learning_rate=lr, weight_decay=weight_decay),
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(ckpt_dir / "checkpoints"),
        save_top_k=1,
        verbose=False,
        monitor="recall@20",
        mode="max",
    )
    metrics_callback = ComputeMetricsCallback(
        metrics=["map", "ndcg", "recall"],
        ks=[1, 5, 10, 20],
        item_count=n_items,
        verbose=False,
    )
    csv_logger = CSVLogger(save_dir=str(ckpt_dir / "logs"), name=f"SasRec_{loss_name}")

    # low_power: CPU спокойнее для UI; иначе auto/mps на Apple Silicon
    accel = "cpu" if low_power and accelerator == "auto" else accelerator
    trainer_kwargs: dict = {
        "max_epochs": max_epochs,
        "callbacks": [checkpoint_callback, metrics_callback],
        "logger": csv_logger,
        "enable_progress_bar": True,
        "accelerator": accel,
        "check_val_every_n_epoch": max(1, int(check_val_every_n_epoch)),
    }
    if accel == "mps" or (accel == "auto" and not low_power):
        # devices=1 явно для MPS
        try:
            from lightning.pytorch.accelerators.mps import MPSAccelerator

            if accel == "mps" or MPSAccelerator.is_available():
                trainer_kwargs["accelerator"] = "mps"
                trainer_kwargs["devices"] = 1
        except Exception:  # noqa: BLE001
            pass
    trainer = L.Trainer(**trainer_kwargs)
    logger.info(
        f"Trainer accelerator={trainer_kwargs.get('accelerator')} devices={trainer_kwargs.get('devices', 'auto')}"
    )
    trainer.fit(model, datamodule=parquet_module)
    best = checkpoint_callback.best_model_path
    score = checkpoint_callback.best_model_score
    score_f = float(score) if score is not None else None
    logger.success(f"best checkpoint: {best} val_recall@20={score_f}")
    (ckpt_dir / "best_path.txt").write_text(best or "")
    (ckpt_dir / "loss_name.txt").write_text(loss_name)
    return best or "", score_f
