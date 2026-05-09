"""
LLM Gateway — FastAPI application entry point.

Startup order:
  1. Lifespan: connect DB / verify tables exist
  2. Middleware stack (applied bottom-up):
       LoggingMiddleware  → outermost (sees final status code)
       AuthMiddleware     → resolves org before route handlers
       CORSMiddleware     → innermost (sets CORS headers)
  3. Routers mounted at /api/v1
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.config import settings
from app.db.init_db import init_db
from app.db.session import engine
from app.middleware.auth_middleware import AuthMiddleware
from app.middleware.logging_middleware import LoggingMiddleware

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting LLM Gateway (env=%s)", settings.APP_ENV)
    await init_db(engine)
    yield
    logger.info("Shutting down LLM Gateway...")
    await engine.dispose()


app = FastAPI(
    title="LLM Gateway",
    version="1.0.0",
    description="Production-grade LLM Gateway with RAG pipeline. OpenAI-compatible API.",
    lifespan=lifespan,
    docs_url="/docs" if settings.is_development else None,
    redoc_url="/redoc" if settings.is_development else None,
    openapi_url="/openapi.json" if settings.is_development else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.is_development else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(AuthMiddleware)
app.add_middleware(LoggingMiddleware)

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_server_error",
                "message": "An unexpected error occurred.",
                "request_id": getattr(request.state, "request_id", None),
            }
        },
    )


app.include_router(api_router, prefix="/api/v1")