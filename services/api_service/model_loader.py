"""Resolve the configured model and load its artifacts on startup."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile

from app.config import SERVICE_DIR
from app.recommender import (
    InvalidHistoryError,
    ModelLoadError,
    Recommender,
    ScoringResult,
    UnknownDatasetUserError,
    UserHistoryUnavailableError,
)
from app.schemas import RecommendationItem

if TYPE_CHECKING:
    from res_sys.modeling.ease import inference


def _api_items(score: Callable[[], inference.ScoredHistory]) -> ScoringResult:
    from res_sys.modeling.ease import inference

    try:
        scored = score()
    except inference.InvalidHistoryError as exc:
        raise InvalidHistoryError(str(exc)) from exc
    except inference.UnknownDatasetUserError as exc:
        raise UnknownDatasetUserError(str(exc)) from exc
    except inference.UserHistoryUnavailableError as exc:
        raise UserHistoryUnavailableError(str(exc)) from exc
    return ScoringResult(
        items=[RecommendationItem(item_id=item.item_id, score=item.score) for item in scored.items],
        skipped_item_ids=scored.skipped_item_ids,
    )


class _EaseRecommender:
    name = "EASE"

    def __init__(self, model: inference.EaseInference, version: str) -> None:
        self._model = model
        self.version = version

    @property
    def item_count(self) -> int:
        return self._model.item_count

    @property
    def supports_user_id(self) -> bool:
        return self._model.supports_user_id

    def score_history(self, history: list[str], top_k: int) -> ScoringResult:
        return _api_items(lambda: self._model.score_history(history, top_k))

    def score_user(self, user_id: int, top_k: int) -> ScoringResult:
        return _api_items(lambda: self._model.score_user(user_id, top_k))


def _load_ease() -> Recommender:
    configured_root = os.getenv("MODEL_ARTIFACTS_ROOT")
    artifacts_root = Path(configured_root) if configured_root else SERVICE_DIR.parent.parent
    weights_path = Path(
        os.getenv("EASE_WEIGHTS_PATH", artifacts_root / "models/ease_temporal/weights.npz")
    )
    encoder_path = Path(
        os.getenv("EASE_ENCODER_PATH", artifacts_root / "models/ease_temporal/item_encoder.json")
    )
    user_encoder_path = (
        encoder_path
        if encoder_path.is_dir()
        else artifacts_root / "data/processed/sasrec_temporal/encoder.replay"
    )
    default_user_items = (
        artifacts_root / "models/als_temporal_weighted/user_items.npz" if configured_root else ""
    )
    user_items = os.getenv("EASE_USER_ITEMS_PATH", default_user_items)
    user_items_path = Path(user_items) if user_items else None
    version = os.getenv("EASE_MODEL_VERSION", "ease_temporal_v1")
    try:
        from res_sys.modeling.ease import inference

        model = inference.EaseInference(
            weights_path, encoder_path, user_items_path, user_encoder_path=user_encoder_path
        )
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        raise ModelLoadError(f"Failed to load {_EaseRecommender.name}") from exc
    return _EaseRecommender(model, version)


_MODELS: dict[str, tuple[str, Callable[[], Recommender]]] = {
    "ease": (_EaseRecommender.name, _load_ease),
}


def configured_model() -> tuple[str, Callable[[], Recommender]]:
    model_key = os.getenv("RECOMMENDER_MODEL", "ease").strip().lower()
    if model_key not in _MODELS:
        supported = ", ".join(sorted(_MODELS))
        raise ValueError(f"Unknown RECOMMENDER_MODEL {model_key!r}. Supported values: {supported}")
    return _MODELS[model_key]
