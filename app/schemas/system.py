from typing import Optional, Dict, Any
from pydantic import BaseModel, Field


class SystemInfoResponse(BaseModel):
    project_name: str
    version: str
    environment: str
    debug: bool
    python_version: str
    api_prefix: str
    groq_models: Dict[str, str]
    redis_configured: bool


class RedisTestRequest(BaseModel):
    key: str = Field(default="test:ping", description="Key to write in Redis")
    value: str = Field(default="pong", description="Value to store in Redis")
    ttl_seconds: Optional[int] = Field(default=60, description="Expiration time in seconds")


class RedisTestResponse(BaseModel):
    success: bool
    key: str
    written_value: str
    retrieved_value: Optional[str] = None
    message: str


class GroqTestRequest(BaseModel):
    prompt: str = Field(
        default="State in one short sentence what PlacePrep Secure is.",
        description="Prompt to send to Groq for testing"
    )


class GroqTestResponse(BaseModel):
    success: bool
    configured: bool
    latency_ms: Optional[float] = None
    model: Optional[str] = None
    response: Optional[str] = None
    message: str
