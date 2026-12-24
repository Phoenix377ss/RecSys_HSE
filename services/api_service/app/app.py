"""FastAPI application for online recommendations."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC
from time import perf_counter

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from loguru import logger
from pydantic import AwareDatetime
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth import create_access_token, dummy_password_hash, get_current_user, password_hasher
from app.database import get_session
from app.models import PredictionHistory, User
from app.recommender import (
    InvalidHistoryError,
    ModelLoadError,
    Recommender,
    UnknownDatasetUserError,
    UserHistoryUnavailableError,
)
from app.schemas import (
    DeleteHistoryResponse,
    ForwardRequest,
    ForwardResponse,
    HealthResponse,
    HistoryResponse,
    InfoResponse,
    ModelInfo,
    ModelsResponse,
    RefreshRequest,
    RefreshResponse,
    RegisterRequest,
    RootResponse,
    StatsResponse,
    TokenResponse,
    UserResponse,
)

router = APIRouter()


def create_app(load_model: Callable[[], Recommender], model_name: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.recommender = None
        try:
            application.state.recommender = load_model()
        except ModelLoadError:
            logger.exception("Failed to load recommendation model")
        yield

    application = FastAPI(title="Recommendation System API", lifespan=lifespan)
    application.state.configured_model_name = model_name
    application.add_exception_handler(OperationalError, database_unavailable)
    application.include_router(router)
    return application


def database_unavailable(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "База данных недоступна"},
    )


def get_model(request: Request) -> Recommender:
    model: Recommender | None = getattr(request.app.state, "recommender", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Модель рекомендаций недоступна"
        )
    return model


@router.get("/")
def root() -> RootResponse:
    return RootResponse(message="Recommendation System API", version="1.0")


@router.get("/info")
def get_info(request: Request) -> InfoResponse:
    model: Recommender | None = getattr(request.app.state, "recommender", None)
    return InfoResponse(
        service="Recommendation System API",
        model=model.name if model is not None else request.app.state.configured_model_name,
        description="Персональные рекомендации товаров по истории взаимодействий",
    )


@router.get("/health", responses={503: {"description": "Модель или база данных недоступна"}})
def health_check(
    _model: Recommender = Depends(get_model), session: Session = Depends(get_session)
) -> HealthResponse:
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="База данных недоступна"
        ) from exc
    return HealthResponse()


@router.post(
    "/auth/register",
    status_code=status.HTTP_201_CREATED,
    responses={409: {"description": "Логин занят"}},
)
def register(request: RegisterRequest, session: Session = Depends(get_session)) -> UserResponse:
    user = User(
        username=request.username,
        password_hash=password_hasher.hash(request.password.get_secret_value()),
    )
    session.add(user)
    try:
        session.flush()
        response = UserResponse(id=user.id, username=user.username)
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Пользователь с таким логином уже существует",
        ) from exc
    return response


# Совместимый алиас /auth/login для клиентов с префиксными путями; из OpenAPI
# скрыт, чтобы не дублировать эндпоинт в Swagger.
@router.post("/auth/login", include_in_schema=False)
@router.post("/login", responses={401: {"description": "Неверный логин или пароль"}})
def login(
    form_data: OAuth2PasswordRequestForm = Depends(), session: Session = Depends(get_session)
) -> TokenResponse:
    user = session.scalar(select(User).where(User.username == form_data.username))
    # Фиктивный хеш: pbkdf2 считается и для несуществующего пользователя,
    # чтобы время ответа не раскрывало существование логина.
    password_hash = user.password_hash if user is not None else dummy_password_hash
    if (
        len(form_data.password) > 128
        or not password_hasher.verify(form_data.password, password_hash)
        or user is None
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return TokenResponse(access_token=create_access_token(user.id))


@router.get("/me")
def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    return UserResponse(id=current_user.id, username=current_user.username)


@router.post(
    "/forward",
    responses={
        400: {"description": "История не подходит для расчёта"},
        401: {"description": "Требуется действительный JWT"},
        404: {"description": "Пользователь отсутствует в датасете"},
        503: {"description": "Модель, история датасета или база данных недоступна"},
    },
)
def forward(
    request: ForwardRequest,
    current_user: User = Depends(get_current_user),
    model: Recommender = Depends(get_model),
    session: Session = Depends(get_session),
) -> ForwardResponse:
    started_at = perf_counter()
    try:
        result = (
            model.score_user(request.user_id, request.top_k)
            if request.user_id is not None
            else model.score_history(request.history or [], request.top_k)
        )
    except UnknownDatasetUserError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except UserHistoryUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except InvalidHistoryError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    prediction = PredictionHistory(
        owner_id=current_user.id,
        model_name=model.name,
        items=[{"item_id": item.item_id, "score": item.score} for item in result.items],
        latency_ms=(perf_counter() - started_at) * 1000,
    )
    session.add(prediction)
    session.flush()
    response = ForwardResponse(
        prediction_id=prediction.id,
        model_version=model.version,
        items=result.items,
        skipped_item_ids=result.skipped_item_ids,
    )
    session.commit()
    return response


@router.post("/recommendations/refresh")
def refresh_recommendations(
    request: RefreshRequest,
    current_user: User = Depends(get_current_user),
    model: Recommender = Depends(get_model),
    session: Session = Depends(get_session),
) -> RefreshResponse:
    result = forward(
        ForwardRequest(user_id=request.user_id, top_k=request.top_k), current_user, model, session
    )
    return RefreshResponse(
        user_id=request.user_id,
        prediction_id=result.prediction_id,
        model_version=result.model_version,
        items=result.items,
        skipped_item_ids=result.skipped_item_ids,
    )


@router.get("/history", responses={400: {"description": "Некорректный диапазон дат"}})
def get_history(
    created_from: AwareDatetime | None = None,
    created_to: AwareDatetime | None = None,
    limit: int = Query(default=100, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
) -> list[HistoryResponse]:
    if created_from is not None and created_to is not None and created_from >= created_to:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="created_from должен быть раньше created_to",
        )
    query = select(PredictionHistory).where(PredictionHistory.owner_id == current_user.id)
    if created_from is not None:
        query = query.where(PredictionHistory.created_at >= created_from.astimezone(UTC))
    if created_to is not None:
        query = query.where(PredictionHistory.created_at < created_to.astimezone(UTC))
    query = query.order_by(
        PredictionHistory.created_at.desc().nulls_last(), PredictionHistory.id.desc()
    )
    results = session.scalars(query.offset(offset).limit(limit))
    return [HistoryResponse.model_validate(row, from_attributes=True) for row in results]


@router.delete("/history")
def delete_history(
    current_user: User = Depends(get_current_user), session: Session = Depends(get_session)
) -> DeleteHistoryResponse:
    response = DeleteHistoryResponse(
        deleted_by=current_user.username,
        deleted_count=session.query(PredictionHistory)
        .filter(PredictionHistory.owner_id == current_user.id)
        .delete(synchronize_session=False),
    )
    session.commit()
    return response


@router.get("/stats")
def get_stats(
    current_user: User = Depends(get_current_user), session: Session = Depends(get_session)
) -> StatsResponse:
    """Статистика успешных вызовов /forward текущего пользователя.

    latency_ms в истории предсказаний — время скоринга модели (мс), без записи
    в БД; неудачные вызовы в статистику не попадают.
    """
    latencies = session.scalars(
        select(PredictionHistory.latency_ms).where(PredictionHistory.owner_id == current_user.id)
    ).all()
    if not latencies:
        return StatsResponse(
            total_calls=0,
            avg_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            p99_latency_ms=0.0,
        )
    p50, p95, p99 = np.percentile(latencies, (50, 95, 99)).tolist()
    return StatsResponse(
        total_calls=len(latencies),
        avg_latency_ms=float(np.mean(latencies)),
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
    )


@router.get("/models", responses={503: {"description": "Модель недоступна"}})
def get_models(model: Recommender = Depends(get_model)) -> ModelsResponse:
    return ModelsResponse(
        models=[
            ModelInfo(
                name=model.name,
                version=model.version,
                item_count=model.item_count,
                supports_user_id=model.supports_user_id,
            )
        ]
    )
