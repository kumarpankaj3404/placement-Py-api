import json
from functools import lru_cache
from typing import List, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Base application settings
    PROJECT_NAME: str = "PlacePrep Secure AI Service"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    API_V1_STR: str = "/api/v1"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    VERSION: str = "2.0.0"

    # Security & CORS
    CORS_ORIGINS: Union[List[str], str] = ["http://localhost:3000", "http://localhost:5173", "http://localhost:8000"]
    ALLOWED_HOSTS: Union[List[str], str] = ["*"]
    INTERNAL_API_KEY: str = ""

    # Groq & LangChain Configuration
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_FALLBACK_MODEL: str = "llama-3.1-8b-instant"
    GROQ_TEMPERATURE: float = 0.2
    GROQ_MAX_RETRIES: int = 3
    LLM_REQUEST_TIMEOUT_SECONDS: int = 45
    AI_CACHE_TTL_SECONDS: int = 3600
    AI_MAX_QUESTIONS_PER_BATCH: int = 10

    # Redis / Upstash Cloud Redis Configuration (supports rediss:// TLS)
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_SSL: bool = False
    REDIS_MAX_CONNECTIONS: int = 10
    REDIS_TIMEOUT_SECONDS: int = 10
    REDIS_REQUIRED: bool = False

    # Optional Upstash REST API credentials
    UPSTASH_REDIS_REST_URL: str = ""
    UPSTASH_REDIS_REST_TOKEN: str = ""

    # Upstash QStash Webhook Verification
    QSTASH_CURRENT_SIGNING_KEY: str = ""
    QSTASH_NEXT_SIGNING_KEY: str = ""
    QSTASH_VERIFY_SIGNATURE: bool = True
    QSTASH_EXPECTED_URL: str = ""
    QSTASH_URL: str = "https://qstash.upstash.io"
    QSTASH_TOKEN: str = ""

    # Celery Worker Configuration (defaults to Upstash REDIS_URL)
    CELERY_BROKER_URL: str = ""
    CELERY_RESULT_BACKEND: str = ""
    CELERY_TASK_ALWAYS_EAGER: bool = False
    CELERY_TASK_MAX_RETRIES: int = 3
    CELERY_RETRY_BACKOFF_BASE_SECONDS: int = 5
    CELERY_RESULT_EXPIRES_SECONDS: int = 3600
    CELERY_VISIBILITY_TIMEOUT_SECONDS: int = 3600

    # Idempotency & Dead Letter Queue (DLQ)
    IDEMPOTENCY_TTL_SECONDS: int = 86400
    DLQ_REDIS_KEY: str = "placeprep:dlq:submissions"
    DLQ_MAX_ENTRIES: int = 500

    # MongoDB Atlas (Execution Run Logs - Optional in Phase 2)
    MONGODB_URI: str = ""
    MONGODB_DB_NAME: str = "placeprep_secure"
    MONGODB_EXECUTION_LOGS_COLLECTION: str = "execution_run_logs"

    # Node.js Core Platform Callback (Optional)
    NODE_CALLBACK_URL: str = ""
    NODE_CALLBACK_TIMEOUT_SECONDS: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

    @property
    def is_production_like(self) -> bool:
        return self.ENVIRONMENT.strip().lower() in {"production", "staging"}

    @property
    def effective_celery_broker_url(self) -> str:
        return self.CELERY_BROKER_URL.strip() or self.REDIS_URL

    @property
    def effective_celery_result_backend(self) -> str:
        return self.CELERY_RESULT_BACKEND.strip() or self.REDIS_URL

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            if v.startswith("[") and v.endswith("]"):
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [i.strip() for i in v.split(",") if i.strip()]
        return v

    @field_validator("ALLOWED_HOSTS", mode="before")
    @classmethod
    def assemble_allowed_hosts(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            if v.startswith("[") and v.endswith("]"):
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [i.strip() for i in v.split(",") if i.strip()]
        return v


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
