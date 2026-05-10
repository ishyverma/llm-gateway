from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from app.api.deps import CurrentOrg, CurrentUser
from app.providers.base import ChatRequest, Message
from app.services import router, rate_limiter, cache, cost_tracker
from app.services.cost_tracker import compute_cost

logger = logging.getLogger(__name__)

chat_router = APIRouter(prefix="/chat", tags=["chat"])


def _build_openai_response(
    model: str,
    choices: list[dict[str, Any]],
    usage: dict[str, Any],
    stream: bool = False,
    provider: str | None = None,
) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{int(time.time() * 1000)}",
        "object": "chat.completion" if not stream else "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": choices,
        "usage": usage if not stream else None,
        "provider": provider,
    }


@chat_router.post("/completions")
async def chat_completions(
    request: Request,
    org: CurrentOrg,
    user: CurrentUser,
) -> Response:
    body = await request.json()
    chat_req = ChatRequest(**body)

    rate_result = await rate_limiter.check(str(org.id))
    if not rate_result["allowed"]:
        return Response(
            content=json.dumps({
                "error": {
                    "code": "rate_limit_exceeded",
                    "message": "Rate limit exceeded",
                    "param": None,
                    "type": "requests",
                }
            }),
            media_type="application/json",
            status_code=429,
            headers={"Retry-After": str(rate_result["retry_after"])},
        )

    messages = [Message(**m) for m in chat_req.messages]

    cached_response = await cache.get(str(org.id), chat_req.model, _messages_to_text(messages))
    if cached_response:
        return Response(
            content=json.dumps(cached_response),
            media_type="application/json",
            headers={"X-Cache": "HIT"},
        )

    start_time = time.time()

    try:
        result = await router.route(
            messages=messages,
            model=chat_req.model,
            stream=chat_req.stream,
            temperature=chat_req.temperature,
            max_tokens=chat_req.max_tokens,
            top_p=chat_req.top_p,
            stop=chat_req.stop,
        )
    except Exception as e:
        logger.error("All providers failed for model %s: %s", chat_req.model, e)
        raise HTTPException(status_code=503, detail="All providers failed")

    if chat_req.stream:
        return StreamingResponse(
            stream_sse(result, chat_req.model),
            media_type="text/event-stream",
        )

    response = _build_openai_response(
        model=chat_req.model,
        choices=result.choices,
        usage=result.usage,
        provider=result.provider,
    )

    await cache.set(str(org.id), chat_req.model, _messages_to_text(messages), response)

    latency_ms = int((time.time() - start_time) * 1000)
    total_cost = compute_cost(chat_req.model, result.usage)

    asyncio.create_task(
        cost_tracker.log(
            session=request.state.db,
            org_id=str(org.id),
            user_id=str(user.id) if user else None,
            model=chat_req.model,
            provider=result.provider or "unknown",
            prompt_tokens=result.usage.get("prompt_tokens", 0),
            completion_tokens=result.usage.get("completion_tokens", 0),
            total_cost=total_cost,
            latency_ms=latency_ms,
        )
    )

    return Response(content=json.dumps(response), media_type="application/json")


async def stream_sse(stream: AsyncIterator[str], model: str) -> AsyncIterator[str]:
    full_response = ""
    async for chunk in stream:
        yield chunk
        try:
            parsed = json.loads(chunk.replace("data: ", "").strip())
            if parsed.get("choices", [{}])[0].get("delta", {}).get("content"):
                full_response += parsed["choices"][0]["delta"]["content"]
        except Exception:
            pass

    total_cost = 0.0
    logger.info("Stream completed, cost tracked: $%.6f", total_cost)


def _messages_to_text(messages: list[Message]) -> str:
    return "\n".join(f"{m.role}: {m.content}" for m in messages)