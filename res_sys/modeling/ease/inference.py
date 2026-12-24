"""Online EASE inference from weights and an encoded interaction history."""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, load_npz


class InvalidHistoryError(ValueError):
    """The supplied history cannot be used for recommendations."""


class UnknownDatasetUserError(LookupError):
    """The supplied user ID is absent from the encoder."""


class UserHistoryUnavailableError(RuntimeError):
    """The user–item matrix is unavailable."""


@dataclass(frozen=True)
class ScoredItem:
    item_id: str
    score: float


@dataclass(frozen=True)
class ScoredHistory:
    """Рекомендации и товары из запроса, не участвовавшие в расчёте."""

    items: list[ScoredItem]
    skipped_item_ids: list[str] = field(default_factory=list)


def read_mapping(encoder_path: Path, field: str) -> dict[str, int]:
    path = encoder_path
    if encoder_path.is_dir():
        path = encoder_path / "rules" / f"LabelEncodingRule_{field}.replay" / "init_args.json"
    with path.open(encoding="utf-8") as file:
        init_args = json.load(file)["init_args"]
    mapping = init_args["mapping"]
    if init_args.get("column", field) != field or not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Invalid {field} mapping in {path}")
    if any(type(index) is not int or index < 0 for index in mapping.values()):
        raise ValueError(f"Invalid indices in {path}")
    return mapping


class EaseInference:
    def __init__(
        self,
        weights_path: Path,
        encoder_path: Path,
        user_items_path: Path | None,
        *,
        user_encoder_path: Path | None = None,
    ) -> None:
        with np.load(weights_path, allow_pickle=False) as archive:
            self.weights: NDArray[np.float32] = archive["B"].astype(np.float32, copy=False)
            encoded_items = archive["item_idx"]
        if (
            encoded_items.ndim != 1
            or encoded_items.size == 0
            or not np.issubdtype(encoded_items.dtype, np.integer)
            or len(set(encoded_items)) != encoded_items.size
            or self.weights.shape != (encoded_items.size, encoded_items.size)
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError("Invalid EASE weights or item indices")

        self.item_mapping = read_mapping(encoder_path, "item_id")
        self.items_by_index = {index: item_id for item_id, index in self.item_mapping.items()}
        self.item_ids = tuple(self.items_by_index[int(index)] for index in encoded_items)
        self.positions = {int(index): position for position, index in enumerate(encoded_items)}

        self.user_items = (
            csr_matrix(load_npz(user_items_path))
            if user_items_path is not None and user_items_path.is_file()
            else None
        )
        self.user_mapping: dict[str, int] = {}
        if self.user_items is not None:
            self.user_mapping = read_mapping(user_encoder_path or encoder_path, "user_id")
            if self.user_items.shape[0] <= max(self.user_mapping.values()) or (
                self.user_items.shape[1] <= max(self.positions)
            ):
                raise ValueError("User histories do not match the EASE encoder")
            self.user_items.eliminate_zeros()

    @property
    def item_count(self) -> int:
        return len(self.item_ids)

    @property
    def supports_user_id(self) -> bool:
        return self.user_items is not None

    def score_history(self, history: list[str], top_k: int) -> ScoredHistory:
        encoded_history = []
        for item_id in history:
            if item_id not in self.item_mapping:
                raise InvalidHistoryError(f"Товар {item_id!r} отсутствует в каталоге модели")
            encoded_history.append(self.item_mapping[item_id])
        return self._score(encoded_history, top_k)

    def score_user(self, user_id: int, top_k: int) -> ScoredHistory:
        if self.user_items is None:
            raise UserHistoryUnavailableError("Истории пользователей датасета недоступны")
        index = self.user_mapping.get(str(user_id))
        if index is None:
            raise UnknownDatasetUserError("Пользователь отсутствует в датасете")
        return self._score(self.user_items.getrow(index).indices.tolist(), top_k)

    def _score(self, encoded_history: list[int], top_k: int) -> ScoredHistory:
        seen_positions: list[int] = []
        skipped_ids: list[str] = []
        for item in encoded_history:
            position = self.positions.get(item)
            if position is None:
                skipped_ids.append(self.items_by_index[item])
            else:
                seen_positions.append(position)
        if not seen_positions:
            raise InvalidHistoryError(
                "В истории нет товаров, для которых EASE может рассчитать рекомендации"
            )

        history_vector = np.zeros(len(self.item_ids), dtype=np.float32)
        history_vector[seen_positions] = 1
        scores = history_vector @ self.weights
        scores[seen_positions] = -np.inf
        ranked = np.argsort(-scores, kind="stable")[:top_k]
        items = [
            ScoredItem(item_id=self.item_ids[index], score=float(scores[index]))
            for index in ranked
            if np.isfinite(scores[index])
        ]
        return ScoredHistory(items=items, skipped_item_ids=list(dict.fromkeys(skipped_ids)))
