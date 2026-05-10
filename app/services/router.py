from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import redis.asyncio as redis

from app.config import settings
from app.providers.base import BaseProvider, ChatResponse, Message
from app.providers.openai import OpenAIProvider
from app.providers.anthropic import AnthropicProvider
from app.providers.gemini import GeminiProvider
from app.providers.cohere import CohereProvider

logger = logging.getLogger(__name__)

MODEL_PROVIDER_MAP: dict[str, str] = {
    "gpt-4o": "openai",
    "gpt-4o-mini": "openai",
    "gpt-4-turbo": "openai",
    "gpt-3.5-turbo": "openai",
    "claude-3-5-sonnet-20250514": "anthropic",
    "claude-3-5-haiku-20250514": "anthropic",
    "claude-3-opus-20240229": "anthropic",
    "gemini-1.5-flash": "gemini",
    "gemini-1.5-pro": "gemini",
    "gemini-2.0-flash-exp": "gemini",
    "gemini-2.5-flash-lite": "gemini",
    "gemini-2.5-flash": "gemini",
    "gemini-2.5-pro": "gemini",
    "command-r-08-2024": "cohere",
    "command-r-plus-08-2024": "cohere",
    "command-a-03-2025": "cohere",
}

FALLBACK_CHAIN: dict[str, list[str]] = {
    "openai": ["anthropic", "gemini"],
    "anthropic": ["openai", "gemini"],
    "gemini": ["openai", "anthropic"],
    "cohere": ["openai", "anthropic"],
}

CIRCUIT_BREAKER_FAILURE_THRESHOLD = 3
CIRCUIT_BREAKER_WINDOW_SECONDS = 60
CIRCUIT_BREAKER_RECOVERY_SECONDS = 300


@dataclass
class CircuitState:
    failures: int = 0
    first_failure_time: float = 0.0
    unhealthy_until: float = 0.0

    def record_failure(self) -> bool:
        now = time.time()
        if now - self.first_failure_time > CIRCUIT_BREAKER_WINDOW_SECONDS:
            self.failures = 0
            self.first_failure_time = now
        self.failures += 1
        if self.failures >= CIRCUIT_BREAKER_FAILURE_THRESHOLD:
            self.unhealthy_until = now + CIRCUIT_BREAKER_RECOVERY_SECONDS
            return True
        return False

    def record_success(self) -> None:
        self.failures = 0
        self.first_failure_time = 0.0

    def is_unhealthy(self) -> bool:
        return time.time() < self.unhealthy_until


class ProviderRouter:
    def __init__(self) -> None:
        self._providers: dict[str, BaseProvider] = {}
        self._circuit_states: dict[str, CircuitState] = {}
        self._redis: redis.Redis | None = None

    def _get_provider_class(self, provider_name: str) -> type[BaseProvider]:
        return {
            "openai": OpenAIProvider,
            "anthropic": AnthropicProvider,
            "gemini": GeminiProvider,
            "cohere": CohereProvider,
        }[provider_name]

    async def get_provider(self, provider_name: str) -> BaseProvider:
        if provider_name not in self._providers:
            provider_class = self._get_provider_class(provider_name)
            self._providers[provider_name] = provider_class()
        return self._providers[provider_name]

    def _get_provider_name(self, model: str) -> str | None:
        return MODEL_PROVIDER_MAP.get(model)

    async def _call_provider(
        self,
        provider: BaseProvider,
        messages: list[Message],
        model: str,
        stream: bool = False,
        **kwargs: Any,
    ) -> ChatResponse | Any:
        if stream:
            return provider.stream(messages, model, **kwargs)
        return await provider.complete(messages, model, **kwargs)

    async def route(
        self,
        messages: list[Message],
        model: str,
        stream: bool = False,
        **kwargs: Any,
    ) -> ChatResponse | Any:
        primary_provider = self._get_provider_name(model)
        if not primary_provider:
            raise ValueError(f"No provider mapped for model: {model}")

        chain = [primary_provider] + FALLBACK_CHAIN.get(primary_provider, [])
        last_error: Exception | None = None

        for provider_name in chain:
            circuit = self._circuit_states.setdefault(provider_name, CircuitState())
            if circuit.is_unhealthy():
                logger.info("Provider %s circuit open, skipping", provider_name)
                continue

            provider = await self.get_provider(provider_name)
            try:
                result = await self._call_provider(provider, messages, model, stream, **kwargs)
                circuit.record_success()
                return result
            except Exception as e:
                last_error = e
                should_open = circuit.record_failure()
                logger.warning(
                    "Provider %s failed, circuit opened=%s: %s",
                    provider_name,
                    should_open,
                    e,
                )
                continue

        raise last_error or RuntimeError("All providers failed")

    async def health_check_all(self) -> dict[str, bool]:
        results = {}
        for provider_name in MODEL_PROVIDER_MAP.values():
            circuit = self._circuit_states.get(provider_name)
            if circuit and circuit.is_unhealthy():
                results[provider_name] = False
                continue
            provider = await self.get_provider(provider_name)
            results[provider_name] = await provider.health_check()
        return results


router = ProviderRouter()