from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.app import app
from app.auth import create_access_token
from app.database import get_session

client = TestClient(app)


# --- 1. GET /info ---
def test_get_info():
    response = client.get("/info")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "model" in data


# --- 2. GET /health ---
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# --- 3. Ошибка валидации 422 ---
def test_forward_validation_error():
    # Отправляем строку вместо int в user_id
    response = client.post("/forward", json={"user_id": "not_an_int", "item_id": 1})
    
    # Ожидаем 422 (ошибка валидации)
    assert response.status_code == 422
    # Убеждаемся, что ошибка именно по полю user_id
    assert "user_id" in response.text


# --- 4. Защита JWT: нет токена -> 401 ---
def test_protected_route_without_token():
    response = client.get("/me")
    assert response.status_code == 401


# --- 5. Защита JWT: поддельный токен -> 401 ---
def test_protected_route_invalid_token():
    response = client.get(
        "/me",
        headers={"Authorization": "Bearer invalid.token.here"}
    )
    assert response.status_code == 401


# --- 6. Основной сценарий: логин + /me ---
def test_login_and_get_me():
    # Логин (используем данные из вашего .env.auth)
    login_response = client.post(
        "/login",
        data={"username": "admin", "password": "admin_secret_123"},
    )
    assert login_response.status_code == 200
    token = login_response.json()["access_token"]
    assert token is not None

    # /me с полученным токеном
    me_response = client.get(
        "/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert me_response.status_code == 200
    assert me_response.json()["username"] == "admin"


# --- 7. Защищённая ручка DELETE /history ---
def test_delete_history_with_token():
    token = create_access_token({"sub": "admin"})
    
    # Создаём фейковую сессию (Mock)
    mock_session = MagicMock()
    # Настраиваем цепочку вызовов: session.query().delete() возвращает None
    mock_session.query.return_value.delete.return_value = None
    
    # Функция-заглушка, которая отдаёт фейковую сессию
    def override_get_session():
        yield mock_session
        
    # Принудительно подменяем зависимость перед запросом
    app.dependency_overrides[get_session] = override_get_session
    
    try:
        response = client.delete(
            "/history",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert "deleted" in response.text.lower()
    finally:
        # Обязательно чистим за собой, чтобы не сломать другие тесты
        app.dependency_overrides.clear()
# --- 8. Логин с неверным паролем -> 401 ---
def test_login_wrong_password():
    response = client.post(
        "/login",
        data={"username": "admin", "password": "wrong_password"},
    )
    assert response.status_code == 401