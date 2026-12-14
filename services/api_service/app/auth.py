from datetime import UTC, datetime, timedelta
from typing import cast
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.config import ACCESS_TOKEN_EXPIRE_MINUTES, ALGORITHM, SECRET_KEY

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")

def create_access_token(data: dict) -> str:
    """Создает JWT токен со сроком жизни."""
    to_encode = data.copy()
    expire = datetime.now(UTC) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(
        to_encode,
        cast(str, SECRET_KEY),
        algorithm=cast(str, ALGORITHM)
        )

def get_current_user(token: str = Depends(oauth2_scheme)) -> str:
    """Проверяет токен. Если он поддельный или просрочен — выдает ошибку 401."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Неверный или просроченный токен",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token,
            cast(str, SECRET_KEY),
            algorithms=[cast(str, ALGORITHM)]
        )
        username = payload.get("sub")
        if not isinstance(username, str):
            raise credentials_exception
        return username
    except jwt.PyJWTError as err:
        raise credentials_exception from err
