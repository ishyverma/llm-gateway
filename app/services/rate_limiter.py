from __future__ import annotations

import logging
from typing import TypedDict

import redis.asyncio as redis

from app.config import settings

logger = logging.getLogger(__name__)

RATE_LIMIT_MINUTE_SCRIPT = """
local key = KEYS[1]
local limit = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local current = redis.call('GET', key)
if current and tonumber(current) >= limit then
    return {0, redis.call('TTL', key)}
end
local count = redis.call('INCR', key)
if count == 1 then
    redis.call('EXPIRE', key, window)
end
return {1, redis.call('TTL', key)}
"""


class RateLimitResult(TypedDict):
    allowed: bool
    remaining: int
    limit: int
    retry_after: int | None


class RateLimiter:
    def __init__(self, redis_url: str | None = None) -> None:
        self._redis_url = redis_url or settings.REDIS_URL
        self._redis: redis.Redis | None = None

    async def connect(self) -> None:
        if self._redis is None:
            self._redis = redis.from_url(self._redis_url, decode_responses=True)
            await self._redis.script_load(RATE_LIMIT_MINUTE_SCRIPT)

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()
            self._redis = None

    async def check(
        self,
        org_id: str,
        rpm_limit: int | None = None,
        tpd_limit: int | None = None,
    ) -> RateLimitResult:
        if not self._redis:
            await self.connect()

        minute_key = f"rate_limit:{org_id}:minute"
        day_key = f"rate_limit:{org_id}:day"

        rpm = rpm_limit or settings.DEFAULT_RATE_LIMIT_RPM
        tpd = tpd_limit or settings.DEFAULT_RATE_LIMIT_TPD

        minute_result = await self._redis.eval(
            RATE_LIMIT_MINUTE_SCRIPT,
            1,
            minute_key,
            str(rpm),
            "60",
        )

        allowed, ttl = minute_result[0], minute_result[1]

        if allowed == 0:
            return RateLimitResult(
                allowed=False,
                remaining=0,
                limit=rpm,
                retry_after=int(ttl),
            )

        day_count = await self._redis.get(day_key)
        day_used = int(day_count or 0)

        if day_used >= tpd:
            day_ttl = await self._redis.ttl(day_key)
            return RateLimitResult(
                allowed=False,
                remaining=0,
                limit=tpd,
                retry_after=int(day_ttl or 86400),
            )

        await self._redis.incr(day_key)
        if day_used == 0:
            await self._redis.expire(day_key, 86400)

        return RateLimitResult(
            allowed=True,
            remaining=rpm - int(minute_result[1] or 1),
            limit=rpm,
            retry_after=None,
        )


rate_limiter = RateLimiter()