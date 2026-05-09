"""
Shared FastAPI dependencies (Depends() callables).

These are injected into route handlers to provide:
  - DB session
  - Current authenticated user (from JWT)
  - Current org (from JWT or API key, via middleware)
"""
import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from jose import JWTError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_access_token
from app.db.session import get_db
from app.models import APIKey, Org, User

DBSession = Annotated[AsyncSession, Depends(get_db)]

async def get_current_user(
    request: Request,
    db: DBSession,
) -> User:
    """
    Returns the authenticated User ORM object.
    Supports both JWT and API key auth:
      - JWT: reads from Authorization: Bearer <token> header
      - API key: reads user_id from request.state (set by middleware)

    Raises 401 on any auth failure.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    user_id = getattr(request.state, "user_id", None)

    if not user_id:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            raise credentials_exception

        token = auth_header.removeprefix("Bearer ").strip()
        try:
            payload = decode_access_token(token)
            user_id = payload.get("sub")
            if not user_id:
                raise credentials_exception
        except JWTError:
            raise credentials_exception

    result = await db.execute(
        select(User).where(User.id == uuid.UUID(user_id), User.is_active == True)  # noqa: E712
    )
    user = result.scalar_one_or_none()
    if user is None:
        raise credentials_exception
    return user

async def get_current_admin_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Require the current user to have 'admin' role."""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required.",
        )
    return current_user

async def get_current_org(request: Request, db: DBSession) -> Org:
    """
    Returns the Org resolved by AuthMiddleware.

    AuthMiddleware sets request.state.org_id for both:
      - Bearer JWT tokens
      - x-api-key header

    This dependency just does a DB lookup to return the full Org object.
    """
    org_id: str | None = getattr(request.state, "org_id", None)
    if not org_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    result = await db.execute(select(Org).where(Org.id == uuid.UUID(org_id)))
    org = result.scalar_one_or_none()
    if org is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Organisation not found.",
        )
    return org

CurrentUser = Annotated[User, Depends(get_current_user)]
CurrentAdminUser = Annotated[User, Depends(get_current_admin_user)]
CurrentOrg = Annotated[Org, Depends(get_current_org)]