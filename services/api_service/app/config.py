import json
import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
from loguru import logger

SERVICE_DIR = Path(__file__).resolve().parent.parent  # корень api_service
APP_DIR = Path(__file__).resolve().parent              # папка app/

load_dotenv(SERVICE_DIR / ".envs/.env.api")
logger.info(f"PROJ_ROOT path is: {SERVICE_DIR}")

load_dotenv(SERVICE_DIR / ".envs/.env.db")

# --- API Server Settings ---
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# --- Database Configuration ---
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_USER = os.getenv("POSTGRES_USER")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")
DB_NAME = os.getenv("POSTGRES_DB", "res_sys_db")

if not DB_USER or not DB_PASSWORD:
    raise ValueError("Не заданы POSTGRES_USER или POSTGRES_PASSWORD в .env файле!")

DATABASE_URL = (
    f"postgresql+psycopg://{quote_plus(DB_USER)}:{quote_plus(DB_PASSWORD)}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

SQLALCHEMY_ECHO = os.getenv("SQLALCHEMY_ECHO", "false").lower() in ("true", "1")

# --- Model Configuration ---
MODELS_DIR = APP_DIR / "models"
DEFAULT_MODEL_NAME = os.getenv("DEFAULT_MODEL_NAME", "baseline")

# --- Logging Configuration ---
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}"

try:
    from tqdm import tqdm
    logger.remove(0)
    logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
except ModuleNotFoundError:
    pass

# --- Security / JWT Configuration ---
load_dotenv(SERVICE_DIR / ".envs/.env.auth")
users_raw = os.getenv("USERS_DB_JSON", "{}")
USERS_DB: dict = json.loads(users_raw)
if not USERS_DB:
    raise ValueError("USERS_DB_JSON не задан в .env.auth!")
SECRET_KEY = os.getenv("SECRET_KEY")
if not SECRET_KEY:
    raise ValueError("SECRET_KEY не задан! Добавьте его в файл .env.auth")

ALGORITHM = os.getenv("ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

logger.info(f"API service configured: host={API_HOST}, port={API_PORT}")
logger.info(f"Database: {DB_USER}@{DB_HOST}:{DB_PORT}/{DB_NAME}")