from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_ENV: str

    DATABASE_URL: str
    REDIS_URL: str
    QDRANT_URL: str

    class Config:
        env_file = ".env"

settings = Settings()