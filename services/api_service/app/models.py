"""SQLAlchemy models for the recommendation system API."""

from datetime import UTC, datetime

from sqlalchemy import JSON, BigInteger, DateTime, Float, ForeignKey, Index, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    username: Mapped[str] = mapped_column(String, unique=True)
    password_hash: Mapped[str] = mapped_column(String)


class Item(Base):
    __tablename__ = "items"

    id: Mapped[str] = mapped_column(String(255), primary_key=True, index=True)
    model_name: Mapped[str] = mapped_column(String(100), default="baseline")
    features: Mapped[dict[str, object] | None] = mapped_column(
        JSON().with_variant(JSONB, "postgresql")
    )
    created_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class MLUser(Base):
    __tablename__ = "ml_users"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, index=True)
    model_name: Mapped[str] = mapped_column(String(100), default="baseline")
    features: Mapped[dict[str, object] | None] = mapped_column(
        JSON().with_variant(JSONB, "postgresql")
    )
    created_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    model_name: Mapped[str] = mapped_column(String(100))
    items: Mapped[list[dict[str, str | float]]] = mapped_column(
        JSON().with_variant(JSONB, "postgresql")
    )
    latency_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )

    __table_args__ = (
        Index("ix_prediction_history_owner_created", owner_id, created_at.desc(), id.desc()),
    )
