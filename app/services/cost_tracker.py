from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models.request_log import RequestLog

logger = logging.getLogger(__name__)

PRICING: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 5.0, "output": 15.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4-turbo": {"input": 10.0, "output": 30.0},
    "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},
    "claude-3-5-sonnet-20250514": {"input": 3.0, "output": 15.0},
    "claude-3-5-haiku-20250514": {"input": 0.8, "output": 4.0},
    "claude-3-opus-20240229": {"input": 15.0, "output": 75.0},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-1.5-pro": {"input": 1.25, "output": 5.0},
    "gemini-2.0-flash-exp": {"input": 0.0, "output": 0.0},
    "gemini-2.5-flash-lite": {"input": 0.0375, "output": 0.15},
    "gemini-2.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-2.5-pro": {"input": 1.25, "output": 5.0},
    "command-r-08-2024": {"input": 0.5, "output": 1.5},
    "command-r-plus-08-2024": {"input": 3.0, "output": 15.0},
    "command-a-03-2025": {"input": 3.0, "output": 15.0},
}


def compute_cost(model: str, usage: dict[str, Any]) -> float:
    prices = PRICING.get(model, {"input": 0.0, "output": 0.0})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    input_cost = (prompt_tokens / 1_000_000) * prices["input"]
    output_cost = (completion_tokens / 1_000_000) * prices["output"]
    return round(input_cost + output_cost, 6)


class CostTracker:
    async def log(
        self,
        session: AsyncSession,
        org_id: str,
        user_id: str | None,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_cost: float,
        cached: bool = False,
        latency_ms: int = 0,
    ) -> None:
        log_entry = {
            "org_id": org_id,
            "user_id": user_id,
            "model": model,
            "provider": provider,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_cost_usd": total_cost,
            "cached": cached,
            "latency_ms": latency_ms,
            "created_at": datetime.utcnow(),
        }
        try:
            await session.execute(
                insert(RequestLog).values(**log_entry)
            )
            await session.commit()
        except Exception as e:
            logger.error("Failed to log cost: %s", e)


cost_tracker = CostTracker()