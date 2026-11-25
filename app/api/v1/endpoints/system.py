import sys
from fastapi import APIRouter, HTTPException, status
from app.core.config import settings
from app.services.redis_service import redis_service
from app.services.llm_service import llm_service
from app.schemas.system import (
    SystemInfoResponse,
    RedisTestRequest,
    RedisTestResponse,
    GroqTestRequest,
    GroqTestResponse,
)

router = APIRouter(prefix="/system", tags=["System & Infrastructure"])


@router.get(
    "/info",
    response_model=SystemInfoResponse,
    summary="System and Environment Information",
    description="Returns metadata about the running Python service, environment, and AI models.",
)
async def get_system_info() -> SystemInfoResponse:
    return SystemInfoResponse(
        project_name=settings.PROJECT_NAME,
        version=settings.VERSION,
        environment=settings.ENVIRONMENT,
        debug=settings.DEBUG,
        python_version=sys.version.split()[0],
        api_prefix=settings.API_V1_STR,
        groq_models={
            "primary": settings.GROQ_MODEL,
            "fallback": settings.GROQ_FALLBACK_MODEL,
        },
        redis_configured=bool(settings.REDIS_URL),
        celery_configured=bool(settings.effective_celery_broker_url),
    )


@router.post(
    "/test-redis",
    response_model=RedisTestResponse,
    summary="Test Redis / Upstash Cache",
    description="Writes a test key to Redis, reads it back, and validates round-trip caching.",
)
async def test_redis(payload: RedisTestRequest) -> RedisTestResponse:
    if not redis_service.is_connected:
        connected = await redis_service.connect()
        if not connected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Redis connection is unavailable. Ensure Redis / Upstash is reachable.",
            )

    # Set key
    set_success = await redis_service.set(
        key=payload.key,
        value=payload.value,
        expire_seconds=payload.ttl_seconds,
    )

    if not set_success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to set key '{payload.key}' in Redis.",
        )

    # Read back key
    retrieved = await redis_service.get(payload.key)

    return RedisTestResponse(
        success=True,
        key=payload.key,
        written_value=payload.value,
        retrieved_value=retrieved,
        message="Redis round-trip write and read succeeded.",
    )


@router.post(
    "/test-llm",
    response_model=GroqTestResponse,
    summary="Test Groq LLM Connectivity",
    description="Sends a verification prompt to the Groq API via LangChain ChatGroq wrapper.",
)
async def test_llm(payload: GroqTestRequest) -> GroqTestResponse:
    result = await llm_service.test_connection(prompt=payload.prompt)
    return GroqTestResponse(**result)
