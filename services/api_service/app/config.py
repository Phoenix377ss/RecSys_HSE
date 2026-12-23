"""Environment configuration for the API."""

import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

SERVICE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(SERVICE_DIR / ".env")
for env_file in (".env.api", ".env.db", ".env.auth"):
    load_dotenv(SERVICE_DIR / ".envs" / env_file)


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Environment variable {name} is required")
    return value


def postgres_url() -> str:
    user = quote_plus(required_env("POSTGRES_USER"))
    password = quote_plus(required_env("POSTGRES_PASSWORD"))
    host = os.getenv("DB_HOST", "localhost")
    port = int(os.getenv("DB_PORT", "5432"))
    database = os.getenv("POSTGRES_DB", "res_sys_db")
    return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{database}"


API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
DATABASE_URL = os.getenv("DATABASE_URL") or postgres_url()
SQLALCHEMY_ECHO = os.getenv("SQLALCHEMY_ECHO", "false").lower() in ("true", "1")

SECRET_KEY = required_env("SECRET_KEY")
ALGORITHM = os.getenv("ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
