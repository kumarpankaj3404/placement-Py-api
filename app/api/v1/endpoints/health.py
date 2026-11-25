import time
from urllib.parse import urlparse
from fastapi import APIRouter, status
from app.core.config import settings
from app.services.redis_service import redis_service
from app.services.llm_service import llm_service
from app.schemas.health import CeleryHealth, GroqHealth, HealthResponse, RedisHealth

router = APIRouter()

_start_time = time.time()


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Service Health Probe",
    description="Returns service liveness, readiness, Redis connection status, Groq configuration, and Celery worker metadata.",
)
async def check_health() -> HealthResponse:
    uptime = time.time() - _start_time
    redis_info = await redis_service.get_health()
    groq_info = llm_service.get_status()
    broker_url = settings.effective_celery_broker_url
    broker_scheme = urlparse(broker_url).scheme or "unknown"

    # Determine status
    is_redis_ok = redis_info["status"] == "healthy"
    is_groq_ok = groq_info["configured"]

    if is_redis_ok and is_groq_ok:
        service_status = "healthy"
    elif is_redis_ok or is_groq_ok:
        service_status = "degraded"
    else:
        service_status = "degraded" if not settings.REDIS_REQUIRED else "unhealthy"

    return HealthResponse(
        status=service_status,
        project_name=settings.PROJECT_NAME,
        environment=settings.ENVIRONMENT,
        version=settings.VERSION,
        uptime_seconds=round(uptime, 2),
        redis=RedisHealth(**redis_info),
        groq=GroqHealth(**groq_info),
        celery=CeleryHealth(
            broker_configured=bool(broker_url),
            broker_scheme=broker_scheme,
            always_eager=settings.CELERY_TASK_ALWAYS_EAGER,
            queues=["default", "submissions", "ai_generation"],
        ),
    )
