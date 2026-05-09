"""
Logging Middleware.

Logs every request with: method, path, status code, latency, org_id.
Injects X-Request-ID header into every response for tracing.
"""
import logging
import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("llm_gateway.access")


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id

        start = time.monotonic()
        response = await call_next(request)
        latency_ms = int((time.monotonic() - start) * 1000)

        org_id = getattr(request.state, "org_id", "-")

        logger.info(
            "%s %s %d %dms org=%s req=%s",
            request.method,
            request.url.path,
            response.status_code,
            latency_ms,
            org_id,
            request_id,
        )

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Latency-Ms"] = str(latency_ms)
        return response