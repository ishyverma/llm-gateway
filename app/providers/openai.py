from __future__ import annotations

import logging
import time
from typing import Any, AsyncIterator

import openai
from openai import AsyncOpenAI, RateLimitError, BadRequestError

from app.config import settings
from app.providers.base import BaseProvider, ChatRequest, ChatResponse, Message

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseProvider):
    name = "openai"

    def __init__(self, api_key: str | None = None) -> None:
        self.client = AsyncOpenAI(
            api_key=api_key or settings.OPENAI_API_KEY,
        )

    async def complete(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> ChatResponse:
        try:
            response = await self.client.chat.completions.create(
                model=model,
                messages=[msg.model_dump() for msg in messages],
                stream=False,
                **kwargs,
            )
            return self._to_chat_response(response)
        except RateLimitError as e:
            logger.warning("OpenAI rate limit hit: %s", e)
            raise
        except BadRequestError as e:
            logger.error("OpenAI bad request: %s", e)
            raise

    async def stream(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        try:
            async with self.client.chat.completions.create(
                model=model,
                messages=[msg.model_dump() for msg in messages],
                stream=True,
                **kwargs,
            ) as stream:
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        yield f"data: {chunk.model_dump_json()}\n\n"
                    if chunk.choices[0].finish_reason:
                        yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error("OpenAI stream error: %s", e)
            raise

    async def health_check(self) -> bool:
        try:
            await self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
            return True
        except Exception as e:
            logger.warning("OpenAI health check failed: %s", e)
            return False

    def _to_chat_response(self, response: Any) -> ChatResponse:
        return ChatResponse(
            model=response.model,
            id=response.id,
            created=response.created,
            choices=[c.model_dump() for c in response.choices],
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
            },
            provider=self.name,
        )