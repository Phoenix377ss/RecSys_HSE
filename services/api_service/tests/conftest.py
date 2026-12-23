"""Isolated API settings for the test process."""

import os

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("SECRET_KEY", "api-service-tests-only-32-character-secret")
os.environ["RECOMMENDER_MODEL"] = "ease"
