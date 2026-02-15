"""Bearer token authentication dependency."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_bearer_scheme = HTTPBearer(auto_error=False)


async def require_auth(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> str | None:
    """Validate bearer token against configured API key.

    If no API key is configured (dev mode), auth is disabled and all
    requests pass through.
    """
    config_manager = request.app.state.config_manager
    api_key = config_manager.get_api_key()

    # No key configured → auth disabled (dev mode)
    if not api_key:
        return None

    if not credentials or credentials.credentials != api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials
