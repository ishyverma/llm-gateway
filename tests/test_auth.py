import uuid

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_register(client: AsyncClient) -> None:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": f"register-{uuid.uuid4().hex[:6]}@example.com",
            "password": "password123",
            "org_name": "Register Test Org",
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert "api_key" in data
    assert data["email"].endswith("@example.com")


@pytest.mark.asyncio
async def test_login(client: AsyncClient) -> None:
    email = f"login-{uuid.uuid4().hex[:6]}@example.com"
    await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "password123", "org_name": "Login Test Org"},
    )
    resp = await client.post(
        "/api/v1/auth/token",
        json={"email": email, "password": "password123"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


@pytest.mark.asyncio
async def test_api_key_auth(client: AsyncClient, api_key: str) -> None:
    resp = await client.get(
        "/api/v1/auth/api-keys",
        headers={"x-api-key": api_key},
    )
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_invalid_api_key_returns_401(client: AsyncClient) -> None:
    resp = await client.get(
        "/api/v1/auth/api-keys",
        headers={"x-api-key": "invalid-key-12345"},
    )
    assert resp.status_code == 401
