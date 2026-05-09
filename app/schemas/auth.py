"""
Auth Pydantic schemas.
These are the shapes of request bodies and response payloads —
completely separate from SQLAlchemy models.
"""
import uuid
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field, field_validator

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    org_name: str = Field(min_length=1, max_length=255)

    @field_validator("password")
    @classmethod
    def password_strength(cls, v: str) -> str:
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit.")
        return v


class RegisterResponse(BaseModel):
    org_id: uuid.UUID
    user_id: uuid.UUID
    email: str
    org_name: str
    api_key: str
    message: str = (
        "Registration successful. Save your API key — it will not be shown again."
    )

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int 

class RefreshRequest(BaseModel):
    refresh_token: str

class CreateAPIKeyRequest(BaseModel):
    name: str | None = Field(default=None, max_length=255)


class CreateAPIKeyResponse(BaseModel):
    id: uuid.UUID
    key_prefix: str
    name: str | None
    api_key: str
    created_at: datetime
    message: str = "Save your API key — it will not be shown again."

    model_config = {"from_attributes": True}

class APIKeyOut(BaseModel):
    """Safe representation of a key — never exposes hash or raw value."""
    id: uuid.UUID
    key_prefix: str
    name: str | None
    is_active: bool
    created_at: datetime
    last_used_at: datetime | None

    model_config = {"from_attributes": True}

class AccessTokenPayload(BaseModel):
    """Claims stored inside the JWT access token."""
    sub: str      
    org_id: str      
    role: str
    type: str = "access"


class RefreshTokenPayload(BaseModel):
    """Claims stored inside the JWT refresh token."""
    sub: str
    type: str = "refresh"