FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app


RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libpq-dev curl \
    && rm -rf /var/lib/apt/lists/*


COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt


COPY . .
COPY --from=modeling_source / /app/res_sys/modeling/

# Непривилегированный пользователь (требование PRO/BASE)
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Применяем миграции и запускаем API
CMD ["sh", "-c", "alembic upgrade head && uvicorn main:app --host ${API_HOST:-0.0.0.0} --port ${API_PORT:-8000}"]
