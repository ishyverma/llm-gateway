"""
Auth endpoints.

POST /api/v1/auth/register     → Create org + user + first API key
POST /api/v1/auth/token        → Login with email+password → JWT pair
POST /api/v1/auth/refresh      → Exchange refresh token → new access token
POST /api/v1/auth/api-keys     → Create a new API key for the org
GET  /api/v1/auth/api-keys     → List org's active API keys
DELETE /api/v1/auth/api-keys/{key_id} → Revoke a key
"""
import uuid

from fastapi import APIRouter, HTTPException, status
from jose import JWTError
from sqlalchemy import select

from app.api.deps import CurrentAdminUser, DBSession
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    generate_api_key,
    get_key_prefix,
    hash_api_key,
    hash_password,
    verify_password,
)
from app.models import APIKey, Org, User
from app.schemas.auth import (
    APIKeyOut,
    CreateAPIKeyRequest,
    CreateAPIKeyResponse,
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    RegisterResponse,
    TokenResponse,
)

router = APIRouter(prefix="/auth", tags=["auth"])

@router.post(
    "/register",
    response_model=RegisterResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new organisation and admin user",
)
async def register(body: RegisterRequest, db: DBSession) -> RegisterResponse:
    """
    Creates:
      1. A new Org
      2. An admin User belonging to that org
      3. A first API key for the org

    The raw API key is returned once — it is not stored anywhere.
    """
    existing = await db.execute(select(User).where(User.email == body.email))
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A user with email '{body.email}' already exists.",
        )

    org = Org(name=body.org_name)
    db.add(org)
    await db.flush()  

    user = User(
        email=body.email,
        hashed_password=hash_password(body.password),
        org_id=org.id,
        role="admin",
    )
    db.add(user)

    raw_key = generate_api_key()
    api_key = APIKey(
        key_hash=hash_api_key(raw_key),
        key_prefix=get_key_prefix(raw_key),
        org_id=org.id,
        name="Default",
    )
    db.add(api_key)
    await db.commit()

    return RegisterResponse(
        org_id=org.id,
        user_id=user.id,
        email=user.email,
        org_name=org.name,
        api_key=raw_key,
    )

@router.post(
    "/token",
    response_model=TokenResponse,
    summary="Login with email + password, get JWT pair",
)
async def login(body: LoginRequest, db: DBSession) -> TokenResponse:
    invalid_err = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid email or password.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    result = await db.execute(
        select(User).where(User.email == body.email, User.is_active == True) 
    )
    user = result.scalar_one_or_none()

    if user is None or not verify_password(body.password, user.hashed_password):
        raise invalid_err

    access_token, expires_in = create_access_token(
        user_id=str(user.id),
        org_id=str(user.org_id),
        role=user.role,
    )
    refresh_token = create_refresh_token(user_id=str(user.id))

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=expires_in,
    )

@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Exchange a refresh token for a new access token",
)
async def refresh_token(body: RefreshRequest, db: DBSession) -> TokenResponse:
    try:
        payload = decode_refresh_token(body.refresh_token)
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token.",
        )

    user_id = payload.get("sub")
    result = await db.execute(
        select(User).where(User.id == uuid.UUID(user_id), User.is_active == True)
    )
    user = result.scalar_one_or_none()
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found.")

    access_token, expires_in = create_access_token(
        user_id=str(user.id),
        org_id=str(user.org_id),
        role=user.role,
    )
    new_refresh = create_refresh_token(user_id=str(user.id))

    return TokenResponse(
        access_token=access_token,
        refresh_token=new_refresh,
        expires_in=expires_in,
    )

@router.post(
    "/api-keys",
    response_model=CreateAPIKeyResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new API key for the authenticated user's org",
)
async def create_api_key(
    body: CreateAPIKeyRequest,
    current_user: CurrentAdminUser,
    db: DBSession,
) -> CreateAPIKeyResponse:
    """
    Generates a new API key for the caller's org.
    Admin role required.
    Raw key returned once — not stored.
    """
    raw_key = generate_api_key()
    api_key = APIKey(
        key_hash=hash_api_key(raw_key),
        key_prefix=get_key_prefix(raw_key),
        org_id=current_user.org_id,
        name=body.name,
    )
    db.add(api_key)
    await db.commit()
    await db.refresh(api_key)

    return CreateAPIKeyResponse(
        id=api_key.id,
        key_prefix=api_key.key_prefix,
        name=api_key.name,
        api_key=raw_key,
        created_at=api_key.created_at,
    )


@router.get(
    "/api-keys",
    response_model=list[APIKeyOut],
    summary="List all active API keys for the org",
)
async def list_api_keys(
    current_user: CurrentAdminUser,
    db: DBSession,
) -> list[APIKey]:
    result = await db.execute(
        select(APIKey).where(
            APIKey.org_id == current_user.org_id,
            APIKey.is_active == True, 
        ).order_by(APIKey.created_at.desc())
    )
    return list(result.scalars().all())


@router.delete(
    "/api-keys/{key_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke an API key",
)
async def revoke_api_key(
    key_id: uuid.UUID,
    current_user: CurrentAdminUser,
    db: DBSession,
) -> None:
    result = await db.execute(
        select(APIKey).where(
            APIKey.id == key_id,
            APIKey.org_id == current_user.org_id,  
        )
    )
    api_key = result.scalar_one_or_none()
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found.",
        )
    api_key.is_active = False
    await db.commit()