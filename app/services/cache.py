from __future__ import annotations

import logging
import json
import struct
from typing import Any

import numpy as np
import redis.asyncio as redis
import tiktoken
from openai import AsyncOpenAI

from app.config import settings

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a = np.array(a)
    b = np.array(b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def vec_to_hex(vec: list[float]) -> str:
    return vec.hex()


def hex_to_vec(hex_str: str) -> list[float]:
    return list(bytes.fromhex(hex_str))


class SemanticCache:
    def __init__(
        self,
        redis_url: str | None = None,
        embedding_model: str = EMBEDDING_MODEL,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 86400,
    ) -> None:
        self._redis_url = redis_url or settings.REDIS_URL
        self._redis: redis.Redis | None = None
        self._embedding_model = embedding_model
        self._similarity_threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._openai: AsyncOpenAI | None = None

    async def connect(self) -> None:
        if self._redis is None:
            self._redis = redis.from_url(self._redis_url, decode_responses=True)
        if self._openai is None:
            self._openai = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()
            self._redis = None

    async def _embed(self, text: str) -> list[float]:
        if not self._openai:
            await self.connect()
        response = await self._openai.embeddings.create(
            model=self._embedding_model,
            input=text,
        )
        return response.data[0].embedding

    def _cache_key(self, org_id: str, model: str) -> str:
        return f"sem_cache:{org_id}:{model}"

    async def get(
        self,
        org_id: str,
        model: str,
        prompt: str,
        top_n: int = 50,
    ) -> dict[str, Any] | None:
        if not self._redis:
            await self.connect()

        hex_emb = vec_to_hex(await self._embed(prompt))
        cache_key = self._cache_key(org_id, model)

        candidates_raw = await self._redis.hgetall(cache_key)
        if not candidates_raw:
            return None

        prompt_vec = hex_to_vec(hex_emb)
        best_key: str | None = None
        best_score = 0.0

        for key, val in candidates_raw.items():
            try:
                cached_vec = hex_to_vec(key)
                score = cosine_similarity(prompt_vec, cached_vec)
                if score > best_score:
                    best_score = score
                    best_key = key
            except Exception:
                continue

            if len(candidates_raw) > top_n:
                break

        if best_score >= self._similarity_threshold and best_key:
            cached = await self._redis.hget(cache_key, best_key)
            if cached:
                return json.loads(cached)

        return None

    async def set(
        self,
        org_id: str,
        model: str,
        prompt: str,
        response: dict[str, Any],
    ) -> None:
        if not self._redis:
            await self.connect()

        hex_emb = vec_to_hex(await self._embed(prompt))
        cache_key = self._cache_key(org_id, model)

        await self._redis.hset(cache_key, hex_emb, json.dumps(response))
        await self._redis.expire(cache_key, self._ttl_seconds)


cache = SemanticCache()