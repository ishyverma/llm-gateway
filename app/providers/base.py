from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str
    content: str
    name: str | None = None


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float = 0.7
    max_tokens: int | None = None
    stream: bool = False
    top_p: float | None = None
    stop: str | list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    user: str | None = None

    class Config:
        extra = "allow"


class ChatResponse(BaseModel):
    model: str
    id: str
    object: str = "chat.completion"
    created: int
    choices: list[dict[str, Any]]
    usage: dict[str, Any] = Field(default_factory=dict)
    provider: str | None = None

    class Config:
        extra = "allow"


@dataclass
class StreamChunk:
    index: int
    delta: str
    finish_reason: str | None = None


class BaseProvider(ABC):
    """Abstract base for LLM providers."""

    name: str = ""

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> ChatResponse:
        """Non-streaming completion."""
        ...

    @abstractmethod
    async def stream(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Streaming completion yielding SSE chunks."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if provider is healthy."""
        ...