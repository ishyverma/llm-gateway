
"""
Security utilities.

Two auth mechanisms:
1. JWT (Bearer token) — for browser / human sessions
2. API key             — for programmatic access (SDK, curl)

API key format:  sk-gw-<32 random hex chars>
JWT algorithm:   HS256
"""
import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
from jose import JWTError, jwt

from app.config import settings

ALGORITHM = "HS256"
API_KEY_PREFIX = "sk-gw-"

def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))

def generate_api_key() -> str:
    """
    Generate a cryptographically secure API key.
    Format: sk-gw-<32 random hex chars>
    Example: sk-gw-a3f8c12d9b6e4f7a1c2d3e4f5a6b7c8d
    """
    return API_KEY_PREFIX + secrets.token_hex(16)

def hash_api_key(raw_key: str) -> str:
    """bcrypt-hash an API key for storage. Same as password hashing."""
    return bcrypt.hashpw(raw_key.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def verify_api_key(raw_key: str, stored_hash: str) -> bool:
    """Verify incoming raw key against stored bcrypt hash."""
    return bcrypt.checkpw(raw_key.encode("utf-8"), stored_hash.encode("utf-8"))

def get_key_prefix(raw_key: str) -> str:
    """Return first 10 chars for display (e.g. 'sk-gw-a3f8')."""
    return raw_key[:10]

def create_access_token(user_id: str, org_id: str, role: str) -> tuple[str, int]:
    """
    Create a short-lived JWT access token.
    Returns (token_string, expires_in_seconds).
    """
    expire = datetime.now(timezone.utc) + timedelta(
        minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES
    )
    payload = {
        "sub": user_id,
        "org_id": org_id,
        "role": role,
        "type": "access",
        "exp": expire,
        "iat": datetime.now(timezone.utc),
    }
    token = jwt.encode(payload, settings.SECRET_KEY, algorithm=ALGORITHM)
    return token, settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60

def create_refresh_token(user_id: str) -> str:
    """
    Create a long-lived JWT refresh token.
    Only contains user_id — org/role resolved fresh on refresh.
    """
    expire = datetime.now(timezone.utc) + timedelta(
        days=settings.REFRESH_TOKEN_EXPIRE_DAYS
    )
    payload = {
        "sub": user_id,
        "type": "refresh",
        "exp": expire,
        "iat": datetime.now(timezone.utc),
    }
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=ALGORITHM)

def decode_access_token(token: str) -> dict:
    """
    Decode and validate a JWT access token.
    Raises jose.JWTError on invalid/expired token.
    """
    payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[ALGORITHM])
    if payload.get("type") != "access":
        raise JWTError("Not an access token.")
    return payload

def decode_refresh_token(token: str) -> dict:
    """
    Decode and validate a JWT refresh token.
    Raises jose.JWTError on invalid/expired token.
    """
    payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[ALGORITHM])
    if payload.get("type") != "refresh":
        raise JWTError("Not a refresh token.")
    return payload