from typing import Dict, Optional
from pydantic import BaseModel, Field, field_validator

from app.schemas.common import StrictBaseModel


class SystemInfoResponse(BaseModel):
    project_name: str
    version: str
    environment: str
    debug: bool
    python_version: str
    api_prefix: str
    groq_models: Dict[str, str]
    redis_configured: bool
    celery_configured: bool = True


class RedisTestRequest(StrictBaseModel):
    key: str = Field(
        default="test:ping",
        min_length=1,
        max_length=128,
        description="Key to write in Redis",
    )
    value: str = Field(
        default="pong",
        min_length=1,
        max_length=4096,
        description="Value to store in Redis",
    )
    ttl_seconds: Optional[int] = Field(
        default=60,
        ge=1,
        le=86400,
        description="Expiration time in seconds (1 to 86400)",
    )

    @field_validator("key")
    @classmethod
    def validate_key_no_whitespace(cls, value: str) -> str:
        if any(ch.isspace() for ch in value):
            raise ValueError("Redis key must not contain whitespace characters.")
        return value


class RedisTestResponse(BaseModel):
    success: bool
    key: str
    written_value: str
    retrieved_value: Optional[str] = None
    message: str


class GroqTestRequest(StrictBaseModel):
    prompt: str = Field(
        default="State in one short sentence what PlacePrep Secure is.",
        min_length=2,
        max_length=2000,
        description="Prompt to send to Groq for testing",
    )


class GroqTestResponse(BaseModel):
    success: bool
    configured: bool
    latency_ms: Optional[float] = None
    model: Optional[str] = None
    response: Optional[str] = None
    message: str
