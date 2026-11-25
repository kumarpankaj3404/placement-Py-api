from typing import Optional
from pydantic import BaseModel, Field


class RedisHealth(BaseModel):
    status: str = Field(..., description="healthy, unhealthy, or disconnected")
    configured: bool
    url: str
    latency_ms: Optional[float] = None
    error: Optional[str] = None


class GroqHealth(BaseModel):
    configured: bool
    primary_model: str
    fallback_model: str
    temperature: float
    max_retries: int


class CeleryHealth(BaseModel):
    broker_configured: bool
    broker_scheme: str
    always_eager: bool
    queues: list[str]


class HealthResponse(BaseModel):
    status: str = Field(..., description="Overall service status: healthy, degraded, or unhealthy")
    project_name: str
    environment: str
    version: str
    uptime_seconds: float
    redis: RedisHealth
    groq: GroqHealth
    celery: Optional[CeleryHealth] = None
