import pytest
from app.core.config import get_settings
from app.services.llm_service import GroqLLMService
from app.services.redis_service import RedisService


def test_settings_cors_parsing():
    settings = get_settings()
    assert isinstance(settings.CORS_ORIGINS, list)
    assert len(settings.CORS_ORIGINS) > 0


def test_groq_service_initialization():
    settings = get_settings()
    service = GroqLLMService()
    status = service.get_status()
    assert "primary_model" in status
    assert "fallback_model" in status
    assert status["primary_model"] == settings.GROQ_MODEL
    assert status["fallback_model"] == settings.GROQ_FALLBACK_MODEL


@pytest.mark.asyncio
async def test_redis_service_offline_health():
    # In test mode without Redis running, health check should return disconnected without crashing
    redis = RedisService()
    health = await redis.get_health()
    assert "status" in health
    assert health["status"] in ["disconnected", "unhealthy", "healthy"]
