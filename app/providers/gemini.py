from __future__ import annotations

import logging
from typing import Any, AsyncIterator

import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted, BadRequest

from app.config import settings
from app.providers.base import BaseProvider, ChatResponse, Message

logger = logging.getLogger(__name__)


def _convert_role(role: str) -> str:
    if role == "assistant":
        return "model"
    return role


class GeminiProvider(BaseProvider):
    name = "gemini"

    def __init__(self, api_key: str | None = None) -> None:
        genai.configure(api_key=api_key or settings.GOOGLE_API_KEY)
        self.client = genai

    async def complete(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> ChatResponse:
        try:
            contents = []
            system_instruction = None
            for msg in messages:
                if msg.role == "system":
                    system_instruction = msg.content
                else:
                    contents.append({
                        "role": _convert_role(msg.role),
                        "parts": [{"text": msg.content}],
                    })
            generation_config = {
                "temperature": kwargs.pop("temperature", 0.7),
            }
            if "max_tokens" in kwargs:
                generation_config["max_output_tokens"] = kwargs.pop("max_tokens")
            if "stop" in kwargs:
                generation_config["stop_sequences"] = kwargs.pop("stop")
            generation_config.update(kwargs)
            gemini_model = self.client.GenerativeModel(
                model,
                system_instruction=system_instruction,
            )
            response = await gemini_model.generate_content_async(
                contents=contents,
                generation_config=generation_config,
            )
            return self._to_chat_response(response, model)
        except ResourceExhausted as e:
            logger.warning("Gemini rate limit hit: %s", e)
            raise
        except BadRequest as e:
            logger.error("Gemini bad request: %s", e)
            raise

    async def stream(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        try:
            contents = []
            system_instruction = None
            for msg in messages:
                if msg.role == "system":
                    system_instruction = msg.content
                else:
                    contents.append({
                        "role": _convert_role(msg.role),
                        "parts": [{"text": msg.content}],
                    })
            generation_config = {
                "temperature": kwargs.pop("temperature", 0.7),
            }
            if "max_tokens" in kwargs:
                generation_config["max_output_tokens"] = kwargs.pop("max_tokens")
            generation_config.update(kwargs)
            gemini_model = self.client.GenerativeModel(
                model,
                system_instruction=system_instruction,
            )
            stream_response = await gemini_model.generate_content_async(
                contents=contents,
                generation_config=generation_config,
                stream=True,
            )
            async for chunk in stream_response:
                for part in chunk.candidates[0].content.parts:
                    if part.text:
                        openai_chunk = {
                            "id": f"chatcmpl-gemini-{id(chunk)}",
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": part.text},
                                "finish_reason": None,
                            }],
                        }
                        yield f"data: {__import__('json').dumps(openai_chunk)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error("Gemini stream error: %s", e)
            raise

    async def health_check(self) -> bool:
        try:
            model = self.client.GenerativeModel("gemini-2.5-flash-lite")
            await model.generate_content_async(
                contents=[{"role": "user", "parts": [{"text": "ping"}]}],
                generation_config={"max_output_tokens": 1},
            )
            return True
        except Exception as e:
            logger.warning("Gemini health check failed: %s", e)
            return False

    def _to_chat_response(self, response: Any, model: str) -> ChatResponse:
        text = ""
        for part in response.candidates[0].content.parts:
            text += part.text or ""
        usage_metadata = getattr(response, "usage_metadata", None)
        return ChatResponse(
            model=model,
            id=f"chatcmpl-gemini-{id(response)}",
            created=0,
            choices=[{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": response.candidates[0].finish_reason.name.lower(),
            }],
            usage={
                "prompt_tokens": getattr(usage_metadata, "prompt_token_count", 0),
                "completion_tokens": getattr(usage_metadata, "candidates_token_count", 0),
                "total_tokens": getattr(usage_metadata, "total_token_count", 0),
            } if usage_metadata else {},
            provider=self.name,
        )