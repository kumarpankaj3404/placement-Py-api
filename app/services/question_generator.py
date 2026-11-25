import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple, Type

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from app.core.config import settings
from app.core.exceptions import LLMGenerationError
from app.core.logging import get_correlation_id, logger
from app.prompts import (
    MCQ_PROMPT,
    MCQBatchEnvelope,
    SIMULATION_PROMPT,
    SimulationBatchEnvelope,
    SQL_TASK_PROMPT,
    SQLTaskBatchEnvelope,
    UI_TASK_PROMPT,
    UITaskBatchEnvelope,
)
from app.prompts.base import build_base_prompt_vars
from app.schemas.common import GeneratableAssessmentType
from app.schemas.generation import (
    BatchGenerationItem,
    BatchGenerationRequest,
    BatchGenerationResponse,
    GeneratedQuestionUnion,
    GenerationMetadata,
    MCQGenerationRequest,
    SimulationGenerationRequest,
    SQLTaskGenerationRequest,
    UITaskGenerationRequest,
)
from app.services.llm_service import llm_service
from app.services.redis_service import redis_service, sync_redis_service


@dataclass(frozen=True)
class _FormatSpec:
    prompt: ChatPromptTemplate
    envelope_schema: Type[BaseModel]
    build_vars: Callable[[Any], Dict[str, Any]]


def _build_mcq_vars(req: Any) -> Dict[str, Any]:
    vars_dict = build_base_prompt_vars(
        subject=req.subject,
        topic=req.topic,
        difficulty=req.difficulty.value,
        count=req.count,
        company_pattern=req.company_pattern,
    )
    vars_dict.update(
        {
            "allow_multiple_correct": str(getattr(req, "allow_multiple_correct", False)).lower(),
            "include_code_snippet": str(getattr(req, "include_code_snippet", False)).lower(),
        }
    )
    return vars_dict


def _build_simulation_vars(req: Any) -> Dict[str, Any]:
    vars_dict = build_base_prompt_vars(
        subject=req.subject,
        topic=req.topic,
        difficulty=req.difficulty.value,
        count=req.count,
        company_pattern=req.company_pattern,
    )
    vars_dict.update(
        {
            "language": req.language.value,
            "min_test_cases": getattr(req, "min_test_cases", 3),
        }
    )
    return vars_dict


def _build_ui_vars(req: Any) -> Dict[str, Any]:
    vars_dict = build_base_prompt_vars(
        subject=req.subject,
        topic=req.topic,
        difficulty=req.difficulty.value,
        count=req.count,
        company_pattern=req.company_pattern,
    )
    vars_dict.update({"framework": getattr(req, "framework", "react_tailwind")})
    return vars_dict


def _build_sql_vars(req: Any) -> Dict[str, Any]:
    vars_dict = build_base_prompt_vars(
        subject=req.subject,
        topic=req.topic,
        difficulty=req.difficulty.value,
        count=req.count,
        company_pattern=req.company_pattern,
    )
    vars_dict.update(
        {
            "dialect": req.dialect.value,
            "min_tables": getattr(req, "min_tables", 2),
        }
    )
    return vars_dict


_FORMAT_SPECS: Dict[GeneratableAssessmentType, _FormatSpec] = {
    GeneratableAssessmentType.MCQ: _FormatSpec(
        prompt=MCQ_PROMPT,
        envelope_schema=MCQBatchEnvelope,
        build_vars=_build_mcq_vars,
    ),
    GeneratableAssessmentType.SIMULATION: _FormatSpec(
        prompt=SIMULATION_PROMPT,
        envelope_schema=SimulationBatchEnvelope,
        build_vars=_build_simulation_vars,
    ),
    GeneratableAssessmentType.UI_TASK: _FormatSpec(
        prompt=UI_TASK_PROMPT,
        envelope_schema=UITaskBatchEnvelope,
        build_vars=_build_ui_vars,
    ),
    GeneratableAssessmentType.SQL_TASK: _FormatSpec(
        prompt=SQL_TASK_PROMPT,
        envelope_schema=SQLTaskBatchEnvelope,
        build_vars=_build_sql_vars,
    ),
}


class QuestionGeneratorService:
    """
    Orchestrates multi-format AI question generation using LangChain + Groq
    with deterministic Pydantic schema parsing and Redis response caching.
    """

    @staticmethod
    def _build_cache_key(format_type: GeneratableAssessmentType, prompt_vars: Dict[str, Any]) -> str:
        canonical = json.dumps(
            {
                "format": format_type.value,
                "model": settings.GROQ_MODEL,
                "vars": prompt_vars,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
        return f"placeprep:ai_gen:{format_type.value.lower()}:{digest}"

    @staticmethod
    def _extract_questions(envelope: BaseModel, expected_count: int) -> List[Any]:
        questions = list(getattr(envelope, "questions", []))
        if not questions:
            raise LLMGenerationError("LLM returned an empty questions list.")
        return questions[:expected_count]

    async def generate(
        self,
        *,
        format_type: GeneratableAssessmentType,
        request: BaseModel,
        use_cache: bool = True,
    ) -> Tuple[List[Any], GenerationMetadata]:
        """Generates questions asynchronously for FastAPI routes."""
        spec = _FORMAT_SPECS[format_type]
        prompt_vars = spec.build_vars(request)
        cache_key = self._build_cache_key(format_type, prompt_vars)
        start = time.perf_counter()

        if use_cache:
            cached = await redis_service.get_json(cache_key)
            if cached and isinstance(cached, dict) and "questions" in cached:
                try:
                    envelope = spec.envelope_schema.model_validate({"questions": cached["questions"]})
                    questions = self._extract_questions(envelope, getattr(request, "count", 1))
                    latency_ms = round((time.perf_counter() - start) * 1000, 2)
                    logger.info(f"AI cache hit for {format_type.value} ({len(questions)} item(s))")
                    return questions, GenerationMetadata(
                        model_used=cached.get("model_used", settings.GROQ_MODEL),
                        cache_hit=True,
                        latency_ms=latency_ms,
                        correlation_id=get_correlation_id(),
                    )
                except Exception as exc:
                    logger.warning(f"Ignoring invalid cached AI payload at '{cache_key}': {exc}")

        envelope, model_used = await llm_service.ainvoke_structured(
            prompt=spec.prompt,
            prompt_vars=prompt_vars,
            output_schema=spec.envelope_schema,
        )
        questions = self._extract_questions(envelope, getattr(request, "count", 1))
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        if use_cache:
            await redis_service.set_json(
                cache_key,
                {
                    "model_used": model_used,
                    "questions": [q.model_dump(mode="json") for q in questions],
                },
                expire_seconds=settings.AI_CACHE_TTL_SECONDS,
            )

        return questions, GenerationMetadata(
            model_used=model_used,
            cache_hit=False,
            latency_ms=latency_ms,
            correlation_id=get_correlation_id(),
        )

    def generate_sync(
        self,
        *,
        format_type: GeneratableAssessmentType,
        request: BaseModel,
        use_cache: bool = True,
    ) -> Tuple[List[Any], GenerationMetadata]:
        """Synchronous generation path for Celery worker tasks."""
        spec = _FORMAT_SPECS[format_type]
        prompt_vars = spec.build_vars(request)
        cache_key = self._build_cache_key(format_type, prompt_vars)
        start = time.perf_counter()

        if use_cache:
            cached = sync_redis_service.get_json(cache_key)
            if cached and isinstance(cached, dict) and "questions" in cached:
                try:
                    envelope = spec.envelope_schema.model_validate({"questions": cached["questions"]})
                    questions = self._extract_questions(envelope, getattr(request, "count", 1))
                    latency_ms = round((time.perf_counter() - start) * 1000, 2)
                    return questions, GenerationMetadata(
                        model_used=cached.get("model_used", settings.GROQ_MODEL),
                        cache_hit=True,
                        latency_ms=latency_ms,
                        correlation_id=get_correlation_id(),
                    )
                except Exception as exc:
                    logger.warning(f"Ignoring invalid sync cached AI payload at '{cache_key}': {exc}")

        envelope, model_used = llm_service.invoke_structured(
            prompt=spec.prompt,
            prompt_vars=prompt_vars,
            output_schema=spec.envelope_schema,
        )
        questions = self._extract_questions(envelope, getattr(request, "count", 1))
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        if use_cache:
            sync_redis_service.set_json(
                cache_key,
                {
                    "model_used": model_used,
                    "questions": [q.model_dump(mode="json") for q in questions],
                },
                expire_seconds=settings.AI_CACHE_TTL_SECONDS,
            )

        return questions, GenerationMetadata(
            model_used=model_used,
            cache_hit=False,
            latency_ms=latency_ms,
            correlation_id=get_correlation_id(),
        )

    async def generate_batch(self, request: BatchGenerationRequest) -> BatchGenerationResponse:
        """Generates a multi-format question batch concurrently using asyncio.gather."""
        start = time.perf_counter()
        tasks = [
            self.generate(format_type=item.format, request=item, use_cache=request.use_cache)
            for item in request.items
        ]
        results = await asyncio.gather(*tasks)

        all_questions: List[GeneratedQuestionUnion] = []
        models_used: List[str] = []
        all_cache_hits = True

        for questions, meta in results:
            all_questions.extend(questions)
            models_used.append(meta.model_used)
            if not meta.cache_hit:
                all_cache_hits = False

        unique_models = ", ".join(dict.fromkeys(models_used))
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return BatchGenerationResponse(
            total_generated=len(all_questions),
            questions=all_questions,
            metadata=GenerationMetadata(
                model_used=unique_models or settings.GROQ_MODEL,
                cache_hit=all_cache_hits,
                latency_ms=latency_ms,
                correlation_id=get_correlation_id(),
            ),
        )

    def generate_batch_sync(self, request: BatchGenerationRequest) -> BatchGenerationResponse:
        """Synchronous multi-format batch generation for Celery worker execution."""
        start = time.perf_counter()
        all_questions: List[GeneratedQuestionUnion] = []
        models_used: List[str] = []
        all_cache_hits = True

        for item in request.items:
            questions, meta = self.generate_sync(
                format_type=item.format,
                request=item,
                use_cache=request.use_cache,
            )
            all_questions.extend(questions)
            models_used.append(meta.model_used)
            if not meta.cache_hit:
                all_cache_hits = False

        unique_models = ", ".join(dict.fromkeys(models_used))
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return BatchGenerationResponse(
            total_generated=len(all_questions),
            questions=all_questions,
            metadata=GenerationMetadata(
                model_used=unique_models or settings.GROQ_MODEL,
                cache_hit=all_cache_hits,
                latency_ms=latency_ms,
                correlation_id=get_correlation_id(),
            ),
        )


question_generator = QuestionGeneratorService()
