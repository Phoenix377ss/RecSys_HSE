import json
from collections.abc import Callable, Generator, Iterator
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.sparse import csr_matrix, save_npz
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import main
from app.app import create_app
from app.database import get_session
from app.models import Base, PredictionHistory
from app.recommender import ScoringResult, UserHistoryUnavailableError
from app.schemas import RecommendationItem
from model_loader import configured_model

PASSWORD = "test-password-123"


@pytest.fixture
def database_sessions() -> Iterator[Callable[[], Generator[Session, None, None]]]:
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)

    def test_session() -> Generator[Session, None, None]:
        with Session(engine) as session:
            yield session

    try:
        yield test_session
    finally:
        engine.dispose()


@pytest.fixture
def client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    database_sessions: Callable[[], Iterator[Session]],
) -> Iterator[TestClient]:
    model_dir = tmp_path / "models/ease_temporal"
    model_dir.mkdir(parents=True)
    (model_dir / "item_encoder.json").write_text(
        json.dumps(
            {
                "init_args": {
                    "column": "item_id",
                    "mapping": {"viewed": 0, "strong": 1, "weak": 2, "outside": 3},
                }
            }
        ),
        encoding="utf-8",
    )
    user_rule = (
        tmp_path
        / "data/processed/sasrec_temporal/encoder.replay/rules/LabelEncodingRule_user_id.replay"
    )
    user_rule.mkdir(parents=True)
    (user_rule / "init_args.json").write_text(
        json.dumps({"init_args": {"column": "user_id", "mapping": {"388": 0}}}), encoding="utf-8"
    )
    np.savez(
        model_dir / "weights.npz",
        B=np.array([[0, 0.75, 0.25], [0.5, 0, 0.25], [0.25, 0.5, 0]], dtype=np.float32),
        item_idx=np.array([0, 1, 2]),
    )
    user_items_path = tmp_path / "models/als_temporal_weighted/user_items.npz"
    user_items_path.parent.mkdir(parents=True)
    save_npz(user_items_path, csr_matrix([[5.0, 0.0, 0.0, 0.0]]))

    monkeypatch.setenv("MODEL_ARTIFACTS_ROOT", str(tmp_path))
    for variable in ("EASE_WEIGHTS_PATH", "EASE_ENCODER_PATH", "EASE_USER_ITEMS_PATH"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("EASE_MODEL_VERSION", "ease_test_v1")
    main.app.dependency_overrides[get_session] = database_sessions
    try:
        with TestClient(main.app) as test_client:
            yield test_client
    finally:
        main.app.dependency_overrides.clear()


def log_in(client: TestClient, username: str) -> dict[str, str]:
    registration = client.post("/auth/register", json={"username": username, "password": PASSWORD})
    assert registration.status_code == 201
    login = client.post("/login", data={"username": username, "password": PASSWORD})
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def test_config_selects_default_or_explicit_ease(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECOMMENDER_MODEL", raising=False)
    default_model = configured_model()
    assert default_model[0] == "EASE"

    monkeypatch.setenv("RECOMMENDER_MODEL", "ease")
    assert configured_model() == default_model


def test_config_rejects_unknown_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECOMMENDER_MODEL", "unknown")
    with pytest.raises(
        ValueError, match="Unknown RECOMMENDER_MODEL 'unknown'. Supported values: ease"
    ):
        configured_model()


def test_info_health_models_and_swagger(client: TestClient) -> None:
    assert client.get("/info").json()["model"] == "EASE"
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/models").json()["models"] == [
        {"name": "EASE", "version": "ease_test_v1", "item_count": 3, "supports_user_id": True}
    ]
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert spec["paths"]["/forward"]["post"]["security"]


def test_login_me_invalid_credentials_and_duplicate_registration(client: TestClient) -> None:
    headers = log_in(client, "alice")
    assert client.get("/me", headers=headers).json()["username"] == "alice"
    invalid = client.post("/login", data={"username": "alice", "password": "wrong-password"})
    assert invalid.status_code == 401
    duplicate = client.post("/auth/register", json={"username": "alice", "password": PASSWORD})
    assert duplicate.status_code == 409
    assert (
        client.get("/me", headers={"Authorization": "Bearer invalid.token.here"}).status_code == 401
    )


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/forward", {"history": ["viewed"]}),
        ("POST", "/recommendations/refresh", {"user_id": 388}),
        ("GET", "/history", None),
        ("DELETE", "/history", None),
        ("GET", "/stats", None),
    ],
)
def test_protected_routes_require_token(
    client: TestClient, method: str, path: str, body: dict[str, object] | None
) -> None:
    response = client.request(method, path, json=body)
    assert response.status_code == 401


def test_forward_scores_and_persists_only_unseen_items(client: TestClient) -> None:
    headers = log_in(client, "alice")
    response = client.post(
        "/forward", headers=headers, json={"history": ["viewed", "viewed"], "top_k": 10}
    )
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["model_version"] == "ease_test_v1"
    assert prediction["items"] == [
        {"item_id": "strong", "score": 0.75},
        {"item_id": "weak", "score": 0.25},
    ]
    assert prediction["skipped_item_ids"] == []
    history = client.get("/history", headers=headers).json()
    assert history[0]["id"] == prediction["prediction_id"]
    assert history[0]["items"] == prediction["items"]
    assert client.get("/stats", headers=headers).json()["total_calls"] == 1


def test_forward_reports_history_items_outside_model_head(client: TestClient) -> None:
    headers = log_in(client, "alice")
    response = client.post(
        "/forward",
        headers=headers,
        json={"history": ["outside", "viewed", "outside"], "top_k": 10},
    )
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["skipped_item_ids"] == ["outside"]
    assert prediction["items"] == [
        {"item_id": "strong", "score": 0.75},
        {"item_id": "weak", "score": 0.25},
    ]
    assert client.get("/history", headers=headers).json()[0]["items"] == prediction["items"]


def test_endpoints_depend_on_the_active_recommender(
    database_sessions: Callable[[], Generator[Session, None, None]],
) -> None:
    class AlternativeRecommender:
        name = "Alternative"
        version = "alternative_v1"
        item_count = 2
        supports_user_id = False

        def score_history(self, history: list[str], top_k: int) -> ScoringResult:
            assert history == ["viewed"]
            assert top_k == 1
            return ScoringResult(items=[RecommendationItem(item_id="alternative-item", score=0.42)])

        def score_user(self, user_id: int, top_k: int) -> ScoringResult:
            raise UserHistoryUnavailableError("Dataset history unavailable")

    application = create_app(AlternativeRecommender, model_name=AlternativeRecommender.name)
    application.dependency_overrides[get_session] = database_sessions
    with TestClient(application) as client:
        headers = log_in(client, "alice")

        assert client.get("/info").json()["model"] == "Alternative"
        assert client.get("/models").json()["models"] == [
            {
                "name": "Alternative",
                "version": "alternative_v1",
                "item_count": 2,
                "supports_user_id": False,
            }
        ]
        response = client.post(
            "/forward", headers=headers, json={"history": ["viewed"], "top_k": 1}
        )
        assert response.status_code == 200
        prediction = response.json()
        assert prediction["model_version"] == "alternative_v1"
        assert prediction["items"] == [{"item_id": "alternative-item", "score": 0.42}]
        assert client.get("/history", headers=headers).json()[0]["items"] == prediction["items"]
        assert client.post("/forward", headers=headers, json={"user_id": 388}).status_code == 503

    with closing(database_sessions()) as sessions:
        row = next(sessions).get(PredictionHistory, prediction["prediction_id"])
        assert row is not None
        assert row.model_name == "Alternative"


def test_dataset_user_and_refresh_use_the_same_scoring(client: TestClient) -> None:
    headers = log_in(client, "alice")
    from_history = client.post(
        "/forward", headers=headers, json={"history": ["viewed"], "top_k": 1}
    )
    from_user = client.post("/forward", headers=headers, json={"user_id": 388, "top_k": 1})
    refreshed = client.post(
        "/recommendations/refresh", headers=headers, json={"user_id": 388, "top_k": 1}
    )
    assert from_history.status_code == from_user.status_code == refreshed.status_code == 200
    assert from_history.json()["items"] == from_user.json()["items"] == refreshed.json()["items"]
    assert len(client.get("/history", headers=headers).json()) == 3


@pytest.mark.parametrize(
    ("payload", "status_code"),
    [
        ({}, 422),
        ({"history": [], "top_k": 1}, 422),
        ({"history": ["viewed"], "user_id": 388}, 422),
        ({"history": ["viewed"], "top_k": 101}, 422),
        ({"history": [101]}, 422),
        ({"history": ["not-in-dataset"]}, 400),
        ({"history": ["outside"]}, 400),
        ({"user_id": 999}, 404),
    ],
)
def test_forward_errors_do_not_write_history(
    client: TestClient, payload: dict[str, object], status_code: int
) -> None:
    headers = log_in(client, "alice")
    response = client.post("/forward", headers=headers, json=payload)
    assert response.status_code == status_code
    assert "detail" in response.json()
    assert client.get("/history", headers=headers).json() == []


def test_history_pagination_filters_and_deletion_are_owner_scoped(client: TestClient) -> None:
    alice = log_in(client, "alice")
    bob = log_in(client, "bob")
    payload = {"history": ["viewed"], "top_k": 1}
    alice_first = client.post("/forward", headers=alice, json=payload).json()["prediction_id"]
    alice_second = client.post("/forward", headers=alice, json=payload).json()["prediction_id"]
    bob_first = client.post("/forward", headers=bob, json=payload).json()["prediction_id"]

    history = client.get("/history", headers=alice, params={"limit": 1, "offset": 1}).json()
    assert [record["id"] for record in history] == [alice_first]
    history = client.get(
        "/history", headers=alice, params={"created_from": "2000-01-01T00:00:00Z"}
    ).json()
    assert [record["id"] for record in history] == [alice_second, alice_first]
    assert (
        client.get("/history", headers=alice, params={"created_to": "2000-01-01T00:00:00Z"}).json()
        == []
    )
    assert (
        client.get(
            "/history",
            headers=alice,
            params={"created_from": "2001-01-01T00:00:00Z", "created_to": "2000-01-01T00:00:00Z"},
        ).status_code
        == 400
    )

    assert client.delete("/history", headers=alice).json()["deleted_count"] == 2
    assert client.get("/stats", headers=alice).json()["total_calls"] == 0
    assert client.get("/stats", headers=bob).json()["total_calls"] == 1
    assert [row["id"] for row in client.get("/history", headers=bob).json()] == [bob_first]


def test_unavailable_model_or_dataset_has_503(client: TestClient, tmp_path: Path) -> None:
    headers = log_in(client, "alice")
    original_recommender = main.app.state.recommender
    (tmp_path / "models/als_temporal_weighted/user_items.npz").unlink()
    try:
        main.app.state.recommender = main.load_model()
        assert client.post("/forward", headers=headers, json={"user_id": 388}).status_code == 503
        assert (
            client.post("/forward", headers=headers, json={"history": ["viewed"]}).status_code
            == 200
        )

        main.app.state.recommender = None
        assert client.get("/info").json()["model"] == "EASE"
        assert client.get("/health").status_code == 503
        assert client.get("/models").status_code == 503
        assert (
            client.post("/forward", headers=headers, json={"history": ["viewed"]}).status_code
            == 503
        )
    finally:
        main.app.state.recommender = original_recommender


def test_health_reports_unavailable_database(client: TestClient) -> None:
    session = Mock()
    session.execute.side_effect = OperationalError("SELECT 1", {}, Exception("connection down"))
    main.app.dependency_overrides[get_session] = lambda: session
    response = client.get("/health")
    assert response.status_code == 503
    assert "detail" in response.json()
