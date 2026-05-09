from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.health import router as health_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting App")
    yield
    print("Shutting Down App")

app = FastAPI(
    title='llm_gateway',
    lifespan=lifespan
)

app.include_router(
    health_router,
    prefix="/api/v1"
)