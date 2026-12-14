"""SQLAlchemy models for the recommendation system API."""

from __future__ import annotations


from sqlalchemy import Column, Integer, String, DateTime, Float, BigInteger, ForeignKey, Index
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase
from datetime import datetime, timezone

class Base(DeclarativeBase):
    pass

# --- 1. Пользователи API (Авторизация) ---
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True) 
    username = Column(String, unique=True, nullable=False)
    password_hash = Column(String, nullable=False)

# --- 2. Айтемы (ML) ---
class Item(Base):
    __tablename__ = "items"

    id = Column(String(255), primary_key=True, index=True)
    
    # Добавили model_name: какая модель сгенерировала эти фичи
    model_name = Column(String(100), nullable=False, default="baseline")
    features = Column(JSONB, nullable=True)
    
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

# --- 3. ML-пользователи (Для инференса) ---
class MLUser(Base):
    __tablename__ = "ml_users"

    id = Column(BigInteger, primary_key=True, index=True)
    
    # Добавили model_name: какая модель сгенерировала фичи юзера
    model_name = Column(String(100), nullable=False, default="baseline")
    features = Column(JSONB, nullable=True)
    
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

# --- 4. История предсказаний ---
class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False) 
    
    # Добавили model_name: какая модель сделала предсказание
    model_name = Column(String(100), nullable=False)
    
    items = Column(JSONB, nullable=False)
    latency_ms = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("ix_prediction_history_owner_created", owner_id, created_at.desc(), id.desc()),
    )