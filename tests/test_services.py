import pytest
from langchain_core.runnables import RunnableLambda

from app.core.config import get_settings, settings
from app.core.exceptions import LLMGenerationError
from app.prompts import MCQ_PROMPT, MCQBatchEnvelope
from app.services.llm_service import GroqLLMService
from app.services.redis_service import RedisService


def test_settings_cors_parsing():
    cfg = get_settings()
    assert isinstance(cfg.CORS_ORIGINS, list)
    assert len(cfg.CORS_ORIGINS) > 0


def test_groq_service_initialization():
    cfg = get_settings()
    service = GroqLLMService()
    status = service.get_status()
    assert "primary_model" in status
    assert "fallback_model" in status
    assert status["primary_model"] == cfg.GROQ_MODEL
    assert status["fallback_model"] == cfg.GROQ_FALLBACK_MODEL


@pytest.mark.asyncio
async def test_groq_structured_primary_to_fallback_failover(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_valid_test_key_123456")
    service = GroqLLMService()

    valid_payload = MCQBatchEnvelope.model_validate(
        {
            "questions": [
                {
                    "format": "MCQ",
                    "title": "Binary Search Time Complexity",
                    "question_text": "What is the worst-case time complexity of binary search?",
                    "options": [
                        {"id": "A", "text": "O(1)"},
                        {"id": "B", "text": "O(log n)"},
                        {"id": "C", "text": "O(n)"},
                        {"id": "D", "text": "O(n log n)"},
                    ],
                    "correct_option_ids": ["B"],
                    "explanation": "Binary search halves the search space on each iteration.",
                    "difficulty": "EASY",
                    "topic_tag": {"subject": "DSA", "topic": "Searching", "subtopic": "Binary Search"},
                }
            ]
        }
    )

    def fake_chain(*, prompt, output_schema, model_name, temperature):
        if model_name == settings.GROQ_MODEL:
            return RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("Primary rate limited")))
        return RunnableLambda(lambda _: valid_payload)

    monkeypatch.setattr(service, "_build_structured_chain", fake_chain)

    result, used_model = await service.ainvoke_structured(
        prompt=MCQ_PROMPT,
        prompt_vars={
            "subject": "DSA",
            "topic": "Binary Search",
            "difficulty": "EASY",
            "count": 1,
            "allow_multiple_correct": "false",
            "include_code_snippet": "false",
            "company_guidance": "Standard",
        },
        output_schema=MCQBatchEnvelope,
    )
    assert used_model == settings.GROQ_FALLBACK_MODEL
    assert len(result.questions) == 1

    # Both primary and fallback failing raises LLMGenerationError
    monkeypatch.setattr(
        service,
        "_build_structured_chain",
        lambda **kwargs: RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("Down"))),
    )
    with pytest.raises(LLMGenerationError):
        await service.ainvoke_structured(
            prompt=MCQ_PROMPT,
            prompt_vars={
                "subject": "DSA",
                "topic": "Binary Search",
                "difficulty": "EASY",
                "count": 1,
                "allow_multiple_correct": "false",
                "include_code_snippet": "false",
                "company_guidance": "Standard",
            },
            output_schema=MCQBatchEnvelope,
        )


@pytest.mark.asyncio
async def test_redis_service_offline_health():
    # In test mode without Redis running, health check should return disconnected without crashing
    redis = RedisService()
    health = await redis.get_health()
    assert "status" in health
    assert health["status"] in ["disconnected", "unhealthy", "healthy"]
