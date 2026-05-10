from __future__ import annotations

import logging
from typing import Any, AsyncIterator

import cohere
from cohere import TooManyRequestsError, BadRequestError

from app.config import settings
from app.providers.base import BaseProvider, ChatResponse, Message

logger = logging.getLogger(__name__)


class CohereProvider(BaseProvider):
    name = "cohere"

    def __init__(self, api_key: str | None = None) -> None:
        self.client = cohere.AsyncClient(api_key=api_key or settings.COHERE_API_KEY)

    async def complete(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> ChatResponse:
        try:
            chat_history = []
            system = None
            for msg in messages:
                if msg.role == "system":
                    system = msg.content
                elif msg.role == "user":
                    chat_history.append({"role": "User", "message": msg.content})
                else:
                    chat_history.append({"role": "Chatbot", "message": msg.content})
            last_message = chat_history.pop()["message"] if chat_history else ""
            response = await self.client.chat(
                model=model,
                message=last_message,
                chat_history=chat_history,
                preamble=system,
                temperature=kwargs.pop("temperature", 0.7),
                max_tokens=kwargs.pop("max_tokens", 4096),
                **kwargs,
            )
            return self._to_chat_response(response, model)
        except TooManyRequestsError as e:
            logger.warning("Cohere rate limit hit: %s", e)
            raise
        except BadRequestError as e:
            logger.error("Cohere bad request: %s", e)
            raise

    async def stream(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        try:
            chat_history = []
            system = None
            for msg in messages:
                if msg.role == "system":
                    system = msg.content
                elif msg.role == "user":
                    chat_history.append({"role": "User", "message": msg.content})
                else:
                    chat_history.append({"role": "Chatbot", "message": msg.content})
            last_message = chat_history.pop()["message"] if chat_history else ""
            response = self.client.chat_stream(
                model=model,
                message=last_message,
                chat_history=chat_history,
                preamble=system,
                temperature=kwargs.pop("temperature", 0.7),
                max_tokens=kwargs.pop("max_tokens", 4096),
                **kwargs,
            )
            async for event in response:
                if hasattr(event, 'text') and event.text:
                    chunk = {
                        "id": f"chatcmpl-cohere-{id(event)}",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": event.text},
                            "finish_reason": None,
                        }],
                    }
                    yield f"data: {__import__('json').dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error("Cohere stream error: %s", e)
            raise

    async def health_check(self) -> bool:
        try:
            await self.client.chat(
                model="command-r-08-2024",
                message="ping",
                max_tokens=1,
            )
            return True
        except Exception as e:
            logger.warning("Cohere health check failed: %s", e)
            return False

    def _to_chat_response(self, response: Any, model: str) -> ChatResponse:
        return ChatResponse(
            model=model,
            id=f"chatcmpl-cohere-{response.response_id}",
            created=0,
            choices=[{
                "index": 0,
                "message": {"role": "assistant", "content": response.text},
                "finish_reason": "stop",
            }],
            usage={
                "prompt_tokens": response.meta.tokens.input_tokens if hasattr(response.meta, "tokens") else 0,
                "completion_tokens": response.meta.tokens.output_tokens if hasattr(response.meta, "tokens") else 0,
                "total_tokens": 0,
            },
            provider=self.name,
        )