"""FastAPI application for the recommendation system."""

from __future__ import annotations

import secrets

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import create_access_token, get_current_user
from app.config import API_HOST, API_PORT, USERS_DB
from app.database import get_session
from app.models import PredictionHistory

app = FastAPI(title="Recommendation System API")

# --- Pydantic models for request/response ---
class RecommendationRequest(BaseModel):
    user_id: int
    top_k: int | None = 20
class RecommendationResponse(BaseModel):
    user_id: int
    item_id: int
    score: float
class ForwardRequest(BaseModel):
    user_id: int
    item_id: int
# --- Endpoints ---
@app.get("/")
def root():
    return {"message": "Recommendation System API", "version": "1.0"}

@app.post("/login")
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = USERS_DB.get(form_data.username)
    
    if not user or not secrets.compare_digest(form_data.password, user["password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token = create_access_token(data={"sub": user["username"]})
    return {"access_token": access_token, "token_type": "bearer"}


@app.get("/me")
def get_me(current_user: str = Depends(get_current_user)):
    """Информация о текущем авторизованном пользователе."""
    return {"username": current_user}

@app.post("/recommendations/refresh")
def refresh_recommendations(
    request: RecommendationRequest,
    current_user: str = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    """Пересчитать и сохранить рекомендации для пользователя (защищено JWT)."""
    # TODO: реализовать пересчёт и сохранение в БД
    return {"status": "recommendations refreshed", "user_id": request.user_id}


@app.get("/info")
def get_info():
    """Краткое описание назначения сервиса и используемой модели."""
    return {
        "service": "ML Prediction Service",
        "model": "your_model_name",
        "description": "Сервис для получения предсказаний модели"
    }


@app.get("/health")
def health_check():
    """Проверка готовности сервиса."""
    return {"status": "ok"}


@app.post("/forward")
def forward(request: ForwardRequest, session: Session = Depends(get_session)):
    """Получить предсказание модели по входным данным."""
    # TODO: вызвать модель
    return {"prediction": ...}

@app.get("/stats")
def get_stats(session: Session = Depends(get_session)):
    """Базовая статистика вызовов и квантили времени ответа."""
    # Заглушка: возвращаем нули, пока нет реальных вызовов
    # Когда база наполнится, раскомментируй код ниже
    
    # from sqlalchemy import func, select
    # total_calls = session.scalar(select(func.count()).select_from(PredictionHistory))
    # avg_latency = session.scalar(select(func.avg(PredictionHistory.latency_ms)))
    # p95_latency = session.scalar(
    #     select(func.percentile_cont(0.95).within_group(PredictionHistory.latency_ms))
    # )
    return {
        "total_calls": 0,
        "avg_latency_ms": 0.0,
        "p95_latency_ms": 0.0,
        "status": "stub"
    }

@app.get("/history")
def get_history(
    user_id: int | None = None,
    limit: int = 100,
    offset: int = 0,
    session: Session = Depends(get_session),
):
    """История предсказаний с фильтрацией и пагинацией."""
    query = select(PredictionHistory)

    if user_id:
        query = query.where(PredictionHistory.user_id == user_id)

    query = query.offset(offset).limit(limit)
    results = session.execute(query).all()

    return [
        {
            "id": r.id,
            "user_id": r.user_id,
            "item_id": r.item_id,
            "score": r.score,
            "model_name": r.model_name,
            "timestamp": r.timestamp.isoformat(),
        }
        for r in results
    ]


@app.delete("/history")
def delete_history(
    current_user: str = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    """Удалить историю предсказаний (защищено JWT)."""
    session.query(PredictionHistory).delete()
    session.commit()
    return {"status": "history deleted", "deleted_by": current_user}


@app.get("/models")
def get_models():
    """Информация о версиях модели."""
    return {"models": [...]}


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(app, host=API_HOST, port=API_PORT)
