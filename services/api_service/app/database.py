"""Database configuration and session management."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import DATABASE_URL, SQLALCHEMY_ECHO

engine = create_engine(DATABASE_URL, echo=SQLALCHEMY_ECHO)
SessionLocal = sessionmaker(bind=engine)


def get_session() -> Session:
    """Get a database session."""
    return SessionLocal()
