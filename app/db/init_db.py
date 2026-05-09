import logging

from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.session import Base

from app.models import user

logger = logging.getLogger(__name__)

async def init_db(engine: AsyncEngine) -> None:
    """
    Create all tables that don't exist yet.
    This is idempotent — safe to call on every startup.

    In production you should use Alembic migrations instead.
    This is kept as a safety net for the first boot.
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables verified / created.")