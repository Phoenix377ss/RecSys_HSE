"""Train SASRec baseline."""

from __future__ import annotations

from pathlib import Path

from res_sys.modeling.sasrec.runtime import (
    CKPT_DIR,
    DATA_DIR,
    LOSS_CHOICES,
    _train_one,
)


def train(
    data_dir: Path = DATA_DIR,
    ckpt_dir: Path = CKPT_DIR,
    max_seq_len: int = 50,
    embedding_dim: int = 64,
    num_blocks: int = 3,
    num_heads: int = 2,
    dropout: float = 0.3,
    batch_size: int = 256,
    max_epochs: int = 8,
    seed: int = 42,
    loss: str = "ce",
    num_negatives: int = 128,
    gbce_alpha: float = 0.75,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    threads: int = 2,
    low_power: bool = False,
    accelerator: str = "auto",
    check_val_every_n_epoch: int = 2,
) -> None:
    """Train SASRec baseline (CE, blocks=3)."""
    if loss not in LOSS_CHOICES:
        raise ValueError(f"loss must be one of {LOSS_CHOICES}")
    _train_one(
        data_dir=data_dir,
        ckpt_dir=ckpt_dir,
        loss_name=loss,
        max_seq_len=max_seq_len,
        embedding_dim=embedding_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        dropout=dropout,
        batch_size=batch_size,
        max_epochs=max_epochs,
        seed=seed,
        num_negatives=num_negatives,
        gbce_alpha=gbce_alpha,
        lr=lr,
        weight_decay=weight_decay,
        threads=threads,
        low_power=low_power,
        accelerator=accelerator,
        check_val_every_n_epoch=check_val_every_n_epoch,
    )
