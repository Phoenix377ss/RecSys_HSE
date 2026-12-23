"""Contract between the HTTP handlers and recommendation models."""

from typing import Protocol

from app.schemas import RecommendationItem


class ModelLoadError(RuntimeError):
    """The configured model could not be loaded."""


class InvalidHistoryError(ValueError):
    """The supplied history cannot be scored."""


class UnknownDatasetUserError(LookupError):
    """The supplied user ID is absent from the dataset."""


class UserHistoryUnavailableError(RuntimeError):
    """The model cannot supply a history for a dataset user."""


class Recommender(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def item_count(self) -> int: ...

    @property
    def supports_user_id(self) -> bool: ...

    def score_history(self, history: list[str], top_k: int) -> list[RecommendationItem]: ...

    def score_user(self, user_id: int, top_k: int) -> list[RecommendationItem]: ...
