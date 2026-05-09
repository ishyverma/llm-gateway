"""
Auth Middleware.

Runs on every request before route handlers.
Resolves the caller's org_id from either:
  1. Authorization: Bearer <JWT>
  2. x-api-key: sk-gw-...

Sets request.state.org_id and request.state.role so downstream
dependencies (get_current_org, get_current_user) can read them.

BYPASS: /api/v1/auth/*, /api/v1/health, /api/v1/ready, /docs, /openapi.json
"""
import logging
from datetime import datetime, timezone
from typing import AsyncGenerator

from fastapi import Request
from jose import JWTError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.core.security import decode_access_token, verify_api_key
from app.db.session import get_db
from app.models import APIKey, User

logger = logging.getLogger(__name__)

BYPASS_PATHS = {
    "/api/v1/auth/register",
    "/api/v1/auth/token",
    "/api/v1/auth/refresh",
    "/api/v1/health",
    "/api/v1/ready",
    "/docs",
    "/openapi.json",
    "/redoc",
}

class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)

        if request.url.path in BYPASS_PATHS:
            return await call_next(request)

        # ── Try API key first (x-api-key header) ─────────────────────────
        api_key_header = request.headers.get("x-api-key")
        if api_key_header:
            result = await self._resolve_api_key(api_key_header)
            if result is None:
                return _unauthorized("Invalid or revoked API key.")
            org_id, role, user_id = result
            request.state.org_id = org_id
            request.state.role = role
            request.state.user_id = user_id
            request.state.auth_method = "api_key"
            return await call_next(request)

        # ── Try JWT Bearer token ──────────────────────────────────────────
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header.removeprefix("Bearer ").strip()
            result = await self._resolve_jwt(token)
            if result is None:
                return _unauthorized("Invalid or expired token.")
            org_id, role = result
            request.state.org_id = org_id
            request.state.role = role
            request.state.auth_method = "jwt"
            return await call_next(request)

        # ── No auth provided ──────────────────────────────────────────────
        return _unauthorized("Authentication required. Provide x-api-key or Bearer token.")

    async def _resolve_api_key(self, raw_key: str) -> tuple[str, str, str] | None:
        """
        Validate API key:
          1. Scan active keys for the org (filtered by key_prefix for efficiency)
          2. bcrypt.verify the raw key against each stored hash
          3. Look up an admin user for the org
          4. Return (org_id, role, user_id)

        Performance note: bcrypt is intentionally slow (~100ms).
        For high-throughput, cache validated keys in Redis for 60s.
        (Implemented in Phase 2.)
        """
        if not raw_key.startswith("sk-gw-"):
            return None

        prefix = raw_key[:10]
        async for db in get_db():
            result = await db.execute(
                select(APIKey).where(
                    APIKey.key_prefix == prefix,
                    APIKey.is_active == True,  # noqa: E712
                )
            )
            candidates = result.scalars().all()

            for key_obj in candidates:
                if verify_api_key(raw_key, key_obj.key_hash):
                    org_id = str(key_obj.org_id)

                    user_result = await db.execute(
                        select(User).where(
                            User.org_id == key_obj.org_id,
                            User.role == "admin",
                            User.is_active == True,  # noqa: E712
                        ).limit(1)
                    )
                    admin_user = user_result.scalar_one_or_none()
                    if admin_user is None:
                        return None
                    return org_id, "admin", str(admin_user.id)

        return None

    async def _resolve_jwt(self, token: str) -> tuple[str, str] | None:
        """Decode JWT and return (org_id, role) or None."""
        try:
            payload = decode_access_token(token)
            org_id = payload.get("org_id")
            role = payload.get("role", "member")
            if not org_id:
                return None
            return org_id, role
        except JWTError:
            return None


def _unauthorized(detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={"detail": detail},
        headers={"WWW-Authenticate": "Bearer"},
    )