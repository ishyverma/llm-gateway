import uuid
from typing import AsyncGenerator, Annotated

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine, AsyncEngine

from app.db import session as db_session
from app.db.session import Base
from app.models import APIKey, Org, User

TEST_DATABASE_URL = (
    "postgresql+asyncpg://postgres:mysecretpassword@localhost:5432/llm_gateway_test"
)


@pytest_asyncio.fixture(scope="function")
async def test_engine() -> AsyncGenerator[AsyncEngine, None]:
    engine = create_async_engine(TEST_DATABASE_URL, echo=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

    await engine.dispose()


@pytest_asyncio.fixture
async def client(test_engine: AsyncEngine) -> AsyncGenerator[AsyncClient, None]:
    from app.main import app

    TestSessionLocal = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    original_get_db = db_session.get_db
    original_session_local = db_session.AsyncSessionLocal

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with TestSessionLocal() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    db_session.get_db = override_get_db
    db_session.AsyncSessionLocal = TestSessionLocal
    app.dependency_overrides[original_get_db] = override_get_db

    async with AsyncClient(
        transport=ASGITransport(app=app),  # type: ignore[arg-type]
        base_url="http://testserver",
    ) as c:
        yield c

    app.dependency_overrides.clear()
    db_session.get_db = original_get_db
    db_session.AsyncSessionLocal = original_session_local


@pytest_asyncio.fixture
async def api_key(client: Annotated[AsyncClient, pytest.fixture]) -> str:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": f"test-{uuid.uuid4().hex[:6]}@example.com",
            "password": "password123",
            "org_name": "Test Org",
        },
    )
    assert resp.status_code == 201, resp.text
    data: dict[str, object] = resp.json()
    return str(data["api_key"])


@pytest_asyncio.fixture
async def auth_headers(api_key: str) -> dict[str, str]:
    return {"x-api-key": api_key}


@pytest_asyncio.fixture
async def jwt_headers(client: Annotated[AsyncClient, pytest.fixture]) -> dict[str, str]:
    email = f"jwt-{uuid.uuid4().hex[:6]}@example.com"
    password = "password123"

    await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "org_name": "JWT Org"},
    )
    resp = await client.post(
        "/api/v1/auth/token",
        json={"email": email, "password": password},
    )
    assert resp.status_code == 200, resp.text
    token: str = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
