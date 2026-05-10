from __future__ import annotations

import logging
from typing import Any, AsyncIterator

import anthropic
from anthropic import AsyncAnthropic, RateLimitError, BadRequestError

from app.config import settings
from app.providers.base import BaseProvider, ChatResponse, Message

logger = logging.getLogger(__name__)


def _to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    result = []
    for msg in messages:
        if msg.role == "system":
            result.append({"role": "user", "content": f"[System] {msg.content}"})
        else:
            result.append({"role": msg.role, "content": msg.content})
    return result


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def __init__(self, api_key: str | None = None) -> None:
        self.client = AsyncAnthropic(
            api_key=api_key or settings.ANTHROPIC_API_KEY,
        )

    async def complete(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> ChatResponse:
        try:
            anthropic_messages = _to_anthropic_messages(messages)
            system = None
            if anthropic_messages and anthropic_messages[0]["role"] == "user" and "[System]" in anthropic_messages[0]["content"]:
                first = anthropic_messages.pop(0)
                system = first["content"].replace("[System] ", "")
            response = await self.client.messages.create(
                model=model,
                messages=anthropic_messages,
                system=system,
                stream=False,
                **kwargs,
            )
            return self._to_chat_response(response, model)
        except RateLimitError as e:
            logger.warning("Anthropic rate limit hit: %s", e)
            raise
        except BadRequestError as e:
            logger.error("Anthropic bad request: %s", e)
            raise

    async def stream(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        try:
            anthropic_messages = _to_anthropic_messages(messages)
            system = None
            if anthropic_messages and anthropic_messages[0]["role"] == "user" and "[System]" in anthropic_messages[0]["content"]:
                first = anthropic_messages.pop(0)
                system = first["content"].replace("[System] ", "")
            async with self.client.messages.stream(
                model=model,
                messages=anthropic_messages,
                system=system,
                **kwargs,
            ) as stream:
                async for text_event in stream:
                    if text_event.type == "content_block_delta":
                        chunk = {
                            "id": f"chatcmpl-{stream.get_id()}",
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": text_event.delta.text},
                                "finish_reason": None,
                            }],
                        }
                        yield f"data: {__import__('json').dumps(chunk)}\n\n"
                done_chunk = {
                    "id": f"chatcmpl-{stream.get_id()}",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {__import__('json').dumps(done_chunk)}\n\n"
                yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error("Anthropic stream error: %s", e)
            raise

    async def health_check(self) -> bool:
        try:
            await self.client.messages.create(
                model="claude-3-5-haiku-20250514",
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
            return True
        except Exception as e:
            logger.warning("Anthropic health check failed: %s", e)
            return False

    def _to_chat_response(self, response: Any, model: str) -> ChatResponse:
        return ChatResponse(
            model=model,
            id=f"chatcmpl-{response.id}",
            created=0,
            choices=[{
                "index": 0,
                "message": {"role": "assistant", "content": response.content[0].text},
                "finish_reason": response.stop_reason,
            }],
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            },
            provider=self.name,
        )