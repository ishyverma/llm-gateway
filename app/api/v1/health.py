"""
Health endpoints.

GET /api/v1/health  → Liveness probe (always 200 if process is alive)
GET /api/v1/ready   → Readiness probe (checks DB connectivity)
"""
from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text

from app.api.deps import DBSession

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness probe")
async def health() -> dict:
    """Always returns 200. If this fails, the process is dead."""
    return {"status": "ok"}


@router.get("/ready", summary="Readiness probe — checks DB connection")
async def ready(db: DBSession) -> dict:
    """
    Returns 200 only when all critical dependencies are reachable.
    Kubernetes uses this to decide if the pod should receive traffic.
    """
    try:
        await db.execute(text("SELECT 1"))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database not reachable: {e}",
        )
    return {"status": "ready", "database": "ok"}