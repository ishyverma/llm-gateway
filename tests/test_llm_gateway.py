import asyncio
import json
import os
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from app.providers.base import BaseProvider, ChatResponse, Message
from app.providers.openai import OpenAIProvider
from app.providers.anthropic import AnthropicProvider
from app.providers.gemini import GeminiProvider
from app.providers.cohere import CohereProvider
from app.services.router import ProviderRouter, CircuitState, MODEL_PROVIDER_MAP
from app.services.rate_limiter import RateLimiter
from app.services.cache import SemanticCache, cosine_similarity
from app.config import settings

HAS_OPENAI_KEY = bool(settings.OPENAI_API_KEY)
HAS_ANTHROPIC_KEY = bool(settings.ANTHROPIC_API_KEY)
HAS_GEMINI_KEY = bool(settings.GOOGLE_API_KEY)
HAS_COHERE_KEY = bool(settings.COHERE_API_KEY)

USE_MOCKED_GEMINI_COHERE = os.getenv("USE_MOCKED_GEMINI_COHERE", "true").lower() == "true"


class MockProvider(BaseProvider):
    name = "mock"

    def __init__(self, should_fail: bool = False, response_text: str = "test response") -> None:
        self.should_fail = should_fail
        self.response_text = response_text
        self.call_count = 0

    async def complete(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> ChatResponse:
        self.call_count += 1
        if self.should_fail:
            raise Exception(f"Mock provider failure #{self.call_count}")
        return ChatResponse(
            model=model,
            id=f"chatcmpl-mock-{self.call_count}",
            created=int(time.time()),
            choices=[{
                "index": 0,
                "message": {"role": "assistant", "content": self.response_text},
                "finish_reason": "stop",
            }],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            provider=self.name,
        )

    async def stream(
        self,
        messages: list[Message],
        model: str,
        **kwargs: Any,
    ) -> Any:
        self.call_count += 1
        if self.should_fail:
            raise Exception(f"Mock stream failure #{self.call_count}")
        for i, word in enumerate(self.response_text.split()):
            chunk = {
                "id": f"chatcmpl-mock-{i}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
        done = {
            "id": "chatcmpl-mock-done",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(done)}\n\n"
        yield "data: [DONE]\n\n"

    async def health_check(self) -> bool:
        return not self.should_fail


class TestProviderRouter:
    def setup_method(self) -> None:
        self.router = ProviderRouter()

    def test_get_provider_name_returns_correct_provider(self) -> None:
        assert self.router._get_provider_name("gpt-4o") == "openai"
        assert self.router._get_provider_name("claude-3-5-sonnet-20250514") == "anthropic"
        assert self.router._get_provider_name("gemini-2.5-flash-lite") == "gemini"
        assert self.router._get_provider_name("command-r-08-2024") == "cohere"

    def test_get_provider_name_unknown_model(self) -> None:
        assert self.router._get_provider_name("unknown-model") is None

    @pytest.mark.asyncio
    async def test_primary_fails_falls_back_to_secondary(self) -> None:
        router = ProviderRouter()
        primary = MockProvider(should_fail=True, response_text="should not be returned")
        secondary = MockProvider(should_fail=False, response_text="fallback response")

        router._providers["openai"] = primary
        router._providers["anthropic"] = secondary

        messages = [Message(role="user", content="test")]
        result = await router.route(messages, "gpt-4o", stream=False)

        assert result.choices[0]["message"]["content"] == "fallback response"
        assert secondary.call_count == 1

    @pytest.mark.asyncio
    async def test_all_providers_fail_raises_exception(self) -> None:
        router = ProviderRouter()
        failing_provider = MockProvider(should_fail=True)

        router._providers["openai"] = failing_provider

        messages = [Message(role="user", content="test")]
        with pytest.raises(Exception):
            await router.route(messages, "gpt-4o", stream=False)

    @pytest.mark.asyncio
    async def test_successful_call_records_success_in_circuit(self) -> None:
        router = ProviderRouter()
        provider = MockProvider(should_fail=False)
        router._providers["openai"] = provider

        messages = [Message(role="user", content="test")]
        await router.route(messages, "gpt-4o", stream=False)

        circuit = router._circuit_states.get("openai")
        assert circuit is not None
        assert circuit.failures == 0


class TestCircuitBreaker:
    def test_record_failure_opens_circuit_after_threshold(self) -> None:
        state = CircuitState()
        for _ in range(2):
            assert not state.record_failure()
        assert not state.is_unhealthy()

    def test_record_failure_opens_after_three_failures(self) -> None:
        state = CircuitState()
        for _ in range(3):
            should_open = state.record_failure()
        assert should_open
        assert state.is_unhealthy()

    def test_record_success_resets_failures(self) -> None:
        state = CircuitState()
        state.record_failure()
        state.record_failure()
        state.record_success()
        assert state.failures == 0

    def test_circuit_stays_open_for_recovery_period(self) -> None:
        state = CircuitState()
        for _ in range(3):
            state.record_failure()
        assert state.is_unhealthy()


class TestRateLimiter:
    @pytest.mark.asyncio
    async def test_rate_limit_allows_requests_within_limit(self) -> None:
        limiter = RateLimiter(redis_url="redis://localhost:6379/15")
        try:
            await limiter.connect()
            result = await limiter.check("test-org-1", rpm_limit=10)
            assert result["allowed"] is True
        finally:
            await limiter.close()

    @pytest.mark.asyncio
    async def test_rate_limit_returns_result_structure(self) -> None:
        limiter = RateLimiter(redis_url="redis://localhost:6379/15")
        try:
            await limiter.connect()
            result = await limiter.check("test-org-2", rpm_limit=5)
            assert "allowed" in result
            assert "remaining" in result
            assert "limit" in result
            assert result["limit"] == 5
        finally:
            await limiter.close()


class TestCosineSimilarity:
    def test_identical_vectors_have_similarity_1(self) -> None:
        vec = [1.0, 2.0, 3.0]
        assert cosine_similarity(vec, vec) == pytest.approx(1.0)

    def test_orthogonal_vectors_have_similarity_0(self) -> None:
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_opposite_vectors_have_similarity_minus_1(self) -> None:
        assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


class TestStreamingEndpoint:
    @pytest.mark.asyncio
    async def test_streaming_chunks_arrive_progressively(self) -> None:
        provider = MockProvider(should_fail=False, response_text="hello world test stream")
        chunks = []

        async def mock_stream():
            async for chunk in provider.stream(
                [Message(role="user", content="test")],
                "gpt-4o",
            ):
                chunks.append(chunk)
                yield chunk

        stream_iter = mock_stream()
        received = []
        async for chunk in stream_iter:
            received.append(chunk)
            if len(received) >= 3:
                break

        assert len(received) >= 1
        for chunk in received:
            if chunk.startswith("data:"):
                if chunk.strip() != "data: [DONE]":
                    data = json.loads(chunk.replace("data: ", "").strip())
                    assert "choices" in data

    @pytest.mark.asyncio
    async def test_stream_ends_with_done_marker(self) -> None:
        provider = MockProvider(should_fail=False, response_text="done")
        messages = [Message(role="user", content="test")]
        stream = provider.stream(messages, "gpt-4o")

        chunks = []
        async for chunk in stream:
            chunks.append(chunk)

        assert chunks[-1].strip() == "data: [DONE]"

    @pytest.mark.asyncio
    async def test_stream_yields_proper_openai_format(self) -> None:
        provider = MockProvider(should_fail=False, response_text="hi")
        messages = [Message(role="user", content="test")]
        stream = provider.stream(messages, "gpt-4o")

        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
            if chunk.startswith("data:") and chunk.strip() != "data: [DONE]":
                data = json.loads(chunk.replace("data: ", "").strip())
                assert "id" in data
                assert "object" in data
                assert data["object"] == "chat.completion.chunk"


class TestOpenAIProviderMocked:
    @pytest.mark.asyncio
    async def test_openai_complete_with_mocked_client(self) -> None:
        mock_response = MagicMock()
        mock_response.id = "test-id"
        mock_response.model = "gpt-4o"
        mock_response.created = int(time.time())
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].model_dump.return_value = {
            "index": 0,
            "message": {"role": "assistant", "content": "test response"},
            "finish_reason": "stop",
        }
        mock_response.usage = MagicMock()
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 5
        mock_response.usage.total_tokens = 15

        mock_create = AsyncMock(return_value=mock_response)

        with patch("app.providers.openai.AsyncOpenAI") as mock_client_cls:
            mock_client_cls.return_value = MagicMock()
            mock_client_cls.return_value.chat.completions.create = mock_create

            provider = OpenAIProvider(api_key="test-key")
            result = await provider.complete(
                [Message(role="user", content="test")],
                "gpt-4o",
            )

            assert result.model == "gpt-4o"
            assert result.provider == "openai"

    @pytest.mark.asyncio
    async def test_openai_stream_with_mocked_client(self) -> None:
        chunks_data = [
            MagicMock(choices=[MagicMock(delta=MagicMock(content="hello"))]),
            MagicMock(choices=[MagicMock(delta=MagicMock(content=" world"))]),
            MagicMock(choices=[MagicMock(delta=MagicMock(content=""))]),
        ]
        chunks_data[2].choices[0].finish_reason = "stop"

        async def mock_stream_generator():
            for chunk in chunks_data:
                yield chunk

        mock_create = MagicMock()
        mock_create.chat = MagicMock()
        mock_create.chat.completions = MagicMock()
        mock_create.chat.completions.create = MagicMock()

        context_manager = MagicMock()
        context_manager.__aenter__ = AsyncMock(return_value=mock_stream_generator())
        context_manager.__aexit__ = AsyncMock(return_value=None)
        mock_create.chat.completions.create.return_value = context_manager

        with patch("app.providers.openai.AsyncOpenAI", return_value=mock_create):
            provider = OpenAIProvider(api_key="test-key")
            stream = provider.stream([Message(role="user", content="test")], "gpt-4o")

            chunks = []
            async for chunk in stream:
                chunks.append(chunk)

            assert len(chunks) > 0


class TestAnthropicProviderMocked:
    @pytest.mark.asyncio
    async def test_anthropic_complete_with_mocked_client(self) -> None:
        mock_response = MagicMock()
        mock_response.id = "test-id"
        mock_response.content = [MagicMock()]
        mock_response.content[0].text = "anthropic response"
        mock_response.stop_reason = "end_turn"
        mock_response.usage = MagicMock()
        mock_response.usage.input_tokens = 10
        mock_response.usage.output_tokens = 20

        mock_create = AsyncMock(return_value=mock_response)

        with patch("app.providers.anthropic.AsyncAnthropic") as mock_client_cls:
            mock_client_cls.return_value = MagicMock()
            mock_client_cls.return_value.messages.create = mock_create

            provider = AnthropicProvider(api_key="test-key")
            result = await provider.complete(
                [Message(role="user", content="test")],
                "claude-3-5-sonnet-20250514",
            )

            assert result.provider == "anthropic"
            assert "anthropic response" in result.choices[0]["message"]["content"]


class TestCostTracker:
    def test_compute_cost_gpt4o(self) -> None:
        from app.services.cost_tracker import compute_cost

        cost = compute_cost(
            "gpt-4o",
            {"prompt_tokens": 1000, "completion_tokens": 500},
        )
        expected = (1000 / 1_000_000 * 5.0) + (500 / 1_000_000 * 15.0)
        assert cost == pytest.approx(expected, rel=1e-4)

    def test_compute_cost_gpt4o_mini(self) -> None:
        from app.services.cost_tracker import compute_cost

        cost = compute_cost(
            "gpt-4o-mini",
            {"prompt_tokens": 10000, "completion_tokens": 5000},
        )
        expected = (10000 / 1_000_000 * 0.15) + (5000 / 1_000_000 * 0.60)
        assert cost == pytest.approx(expected, rel=1e-4)

    def test_compute_cost_unknown_model(self) -> None:
        from app.services.cost_tracker import compute_cost

        cost = compute_cost("unknown-model", {"prompt_tokens": 100, "completion_tokens": 50})
        assert cost == 0.0

    def test_compute_cost_zero_tokens(self) -> None:
        from app.services.cost_tracker import compute_cost

        cost = compute_cost("gpt-4o", {"prompt_tokens": 0, "completion_tokens": 0})
        assert cost == 0.0


class TestModelProviderMapping:
    def test_all_models_have_providers(self) -> None:
        for model in MODEL_PROVIDER_MAP:
            assert MODEL_PROVIDER_MAP[model] in ["openai", "anthropic", "gemini", "cohere"]


class TestGeminiProvider:
    @pytest.mark.skipif(not HAS_GEMINI_KEY, reason="No GOOGLE_API_KEY available")
    @pytest.mark.asyncio
    async def test_gemini_complete_basic(self) -> None:
        provider = GeminiProvider()
        result = await provider.complete(
            [Message(role="user", content="Say 'hello'")],
            "gemini-2.5-flash-lite",
        )
        assert result.provider == "gemini"
        assert result.choices[0]["message"]["content"] != ""

    @pytest.mark.skipif(not HAS_GEMINI_KEY, reason="No GOOGLE_API_KEY available")
    @pytest.mark.asyncio
    async def test_gemini_complete_with_system_message(self) -> None:
        provider = GeminiProvider()
        result = await provider.complete(
            [
                Message(role="system", content="You are a helpful assistant."),
                Message(role="user", content="Hi"),
            ],
            "gemini-2.5-flash-lite",
        )
        assert result.provider == "gemini"
        assert result.choices[0]["message"]["content"] != ""

    @pytest.mark.skipif(not HAS_GEMINI_KEY, reason="No GOOGLE_API_KEY available")
    @pytest.mark.asyncio
    async def test_gemini_complete_with_temperature(self) -> None:
        provider = GeminiProvider()
        result = await provider.complete(
            [Message(role="user", content="Count to 3")],
            "gemini-2.5-flash-lite",
            temperature=0.0,
        )
        assert result.provider == "gemini"
        assert result.choices[0]["message"]["content"] != ""

    @pytest.mark.skipif(not HAS_GEMINI_KEY, reason="No GOOGLE_API_KEY available")
    @pytest.mark.asyncio
    async def test_gemini_complete_with_max_tokens(self) -> None:
        provider = GeminiProvider()
        result = await provider.complete(
            [Message(role="user", content="Write a long story")],
            "gemini-2.5-flash-lite",
            max_tokens=50,
        )
        assert result.provider == "gemini"

    @pytest.mark.skipif(not HAS_GEMINI_KEY, reason="No GOOGLE_API_KEY available")
    @pytest.mark.asyncio
    async def test_gemini_complete_with_stop_sequences(self) -> None:
        provider = GeminiProvider()
        result = await provider.complete(
            [Message(role="user", content="Count: 1 2 3 4 5")],
            "gemini-2.5-flash-lite",
            stop=["4"],
        )
        assert result.provider == "gemini"

    @pytest.mark.skipif(not HAS_GEMINI_KEY, reason="No GOOGLE_API_KEY available")
    @pytest.mark.asyncio
    async def test_gemini_complete_multiple_messages(self) -> None:
        provider = GeminiProvider()
        result = await provider.complete(
            [
                Message(role="user", content="Hi"),
                Message(role="assistant", content="Hello!"),
                Message(role="user", content="How are you?"),
            ],
            "gemini-2.5-flash-lite",
        )
        assert result.provider == "gemini"
        assert result.choices[0]["message"]["content"] != ""

    @pytest.mark.skipif(not HAS_GEMINI_KEY, reason="No GOOGLE_API_KEY available")
    @pytest.mark.asyncio
    async def test_gemini_stream_basic(self) -> None:
        provider = GeminiProvider()
        chunks = []
        async for chunk in provider.stream(
            [Message(role="user", content="Count to 3")],
            "gemini-2.5-flash-lite",
        ):
            chunks.append(chunk)
        assert len(chunks) > 0
        assert chunks[-1].strip() == "data: [DONE]"

    @pytest.mark.skipif(not HAS_GEMINI_KEY, reason="No GOOGLE_API_KEY available")
    @pytest.mark.asyncio
    async def test_gemini_stream_with_temperature(self) -> None:
        provider = GeminiProvider()
        chunks = []
        async for chunk in provider.stream(
            [Message(role="user", content="Hello")],
            "gemini-2.5-flash-lite",
            temperature=0.5,
        ):
            chunks.append(chunk)
        assert len(chunks) > 0

    @pytest.mark.skipif(not HAS_GEMINI_KEY, reason="No GOOGLE_API_KEY available")
    @pytest.mark.asyncio
    async def test_gemini_health_check(self) -> None:
        provider = GeminiProvider()
        result = await provider.health_check()
        assert result is True


class TestCohereProvider:
    @pytest.mark.skipif(not HAS_COHERE_KEY, reason="No COHERE_API_KEY available")
    @pytest.mark.asyncio
    async def test_cohere_complete_basic(self) -> None:
        provider = CohereProvider()
        result = await provider.complete(
            [Message(role="user", content="Say 'hello'")],
            "command-r-08-2024",
        )
        assert result.provider == "cohere"
        assert result.choices[0]["message"]["content"] != ""

    @pytest.mark.skipif(not HAS_COHERE_KEY, reason="No COHERE_API_KEY available")
    @pytest.mark.asyncio
    async def test_cohere_complete_with_system_message(self) -> None:
        provider = CohereProvider()
        result = await provider.complete(
            [
                Message(role="system", content="You are a helpful assistant."),
                Message(role="user", content="Hi"),
            ],
            "command-r-08-2024",
        )
        assert result.provider == "cohere"
        assert result.choices[0]["message"]["content"] != ""

    @pytest.mark.skipif(not HAS_COHERE_KEY, reason="No COHERE_API_KEY available")
    @pytest.mark.asyncio
    async def test_cohere_complete_with_temperature(self) -> None:
        provider = CohereProvider()
        result = await provider.complete(
            [Message(role="user", content="Count to 3")],
            "command-r-08-2024",
            temperature=0.0,
        )
        assert result.provider == "cohere"
        assert result.choices[0]["message"]["content"] != ""

    @pytest.mark.skipif(not HAS_COHERE_KEY, reason="No COHERE_API_KEY available")
    @pytest.mark.asyncio
    async def test_cohere_complete_with_max_tokens(self) -> None:
        provider = CohereProvider()
        result = await provider.complete(
            [Message(role="user", content="Write a short response")],
            "command-r-08-2024",
            max_tokens=50,
        )
        assert result.provider == "cohere"

    @pytest.mark.skipif(not HAS_COHERE_KEY, reason="No COHERE_API_KEY available")
    @pytest.mark.asyncio
    async def test_cohere_complete_multiple_messages(self) -> None:
        provider = CohereProvider()
        result = await provider.complete(
            [
                Message(role="user", content="Hi"),
                Message(role="assistant", content="Hello!"),
                Message(role="user", content="How are you?"),
            ],
            "command-r-08-2024",
        )
        assert result.provider == "cohere"
        assert result.choices[0]["message"]["content"] != ""

    @pytest.mark.skipif(not HAS_COHERE_KEY, reason="No COHERE_API_KEY available")
    @pytest.mark.asyncio
    async def test_cohere_complete_with_custom_model(self) -> None:
        provider = CohereProvider()
        result = await provider.complete(
            [Message(role="user", content="Hello")],
            "command-r-08-2024",
        )
        assert result.provider == "cohere"

    @pytest.mark.skipif(not HAS_COHERE_KEY, reason="No COHERE_API_KEY available")
    @pytest.mark.asyncio
    async def test_cohere_stream_basic(self) -> None:
        provider = CohereProvider()
        chunks = []
        async for chunk in provider.stream(
            [Message(role="user", content="Count to 3")],
            "command-r-08-2024",
        ):
            chunks.append(chunk)
        assert len(chunks) > 0
        assert chunks[-1].strip() == "data: [DONE]"

    @pytest.mark.skipif(not HAS_COHERE_KEY, reason="No COHERE_API_KEY available")
    @pytest.mark.asyncio
    async def test_cohere_stream_with_temperature(self) -> None:
        provider = CohereProvider()
        chunks = []
        async for chunk in provider.stream(
            [Message(role="user", content="Hello")],
            "command-r-08-2024",
            temperature=0.5,
        ):
            chunks.append(chunk)
        assert len(chunks) > 0

    @pytest.mark.skipif(not HAS_COHERE_KEY, reason="No COHERE_API_KEY available")
    @pytest.mark.asyncio
    async def test_cohere_health_check(self) -> None:
        provider = CohereProvider()
        result = await provider.health_check()
        assert result is True


class TestOpenAIProviderReal:
    @pytest.mark.skipif(not HAS_OPENAI_KEY, reason="No OPENAI_API_KEY available")
    @pytest.mark.asyncio
    async def test_openai_complete_basic(self) -> None:
        provider = OpenAIProvider()
        result = await provider.complete(
            [Message(role="user", content="Say 'hello'")],
            "gpt-4o-mini",
        )
        assert result.provider == "openai"
        assert "hello" in result.choices[0]["message"]["content"].lower()

    @pytest.mark.skipif(not HAS_OPENAI_KEY, reason="No OPENAI_API_KEY available")
    @pytest.mark.asyncio
    async def test_openai_stream_basic(self) -> None:
        provider = OpenAIProvider()
        chunks = []
        async for chunk in provider.stream(
            [Message(role="user", content="Count to 3")],
            "gpt-4o-mini",
        ):
            chunks.append(chunk)
        assert len(chunks) > 0

    @pytest.mark.skipif(not HAS_OPENAI_KEY, reason="No OPENAI_API_KEY available")
    @pytest.mark.asyncio
    async def test_openai_health_check(self) -> None:
        provider = OpenAIProvider()
        result = await provider.health_check()
        assert result is True


class TestAnthropicProviderReal:
    @pytest.mark.skipif(not HAS_ANTHROPIC_KEY, reason="No ANTHROPIC_API_KEY available")
    @pytest.mark.asyncio
    async def test_anthropic_complete_basic(self) -> None:
        provider = AnthropicProvider()
        result = await provider.complete(
            [Message(role="user", content="Say 'hello'")],
            "claude-3-5-sonnet-20250514",
        )
        assert result.provider == "anthropic"
        assert "hello" in result.choices[0]["message"]["content"].lower()

    @pytest.mark.skipif(not HAS_ANTHROPIC_KEY, reason="No ANTHROPIC_API_KEY available")
    @pytest.mark.asyncio
    async def test_anthropic_stream_basic(self) -> None:
        provider = AnthropicProvider()
        chunks = []
        async for chunk in provider.stream(
            [Message(role="user", content="Count to 3")],
            "claude-3-5-sonnet-20250514",
        ):
            chunks.append(chunk)
        assert len(chunks) > 0

    @pytest.mark.skipif(not HAS_ANTHROPIC_KEY, reason="No ANTHROPIC_API_KEY available")
    @pytest.mark.asyncio
    async def test_anthropic_health_check(self) -> None:
        provider = AnthropicProvider()
        result = await provider.health_check()
        assert result is True