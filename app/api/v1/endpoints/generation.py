from typing import Any, Type

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel

from app.core.logging import get_correlation_id
from app.core.security import verify_internal_service
from app.schemas.common import ApiErrorResponse, GeneratableAssessmentType
from app.schemas.generation import (
    AsyncGenerationJobResponse,
    BatchGenerationRequest,
    BatchGenerationResponse,
    MCQGenerationRequest,
    MCQGenerationResponse,
    SimulationGenerationRequest,
    SimulationGenerationResponse,
    SQLTaskGenerationRequest,
    SQLTaskGenerationResponse,
    UITaskGenerationRequest,
    UITaskGenerationResponse,
)
from app.services.question_generator import question_generator
from app.worker.tasks.generation_tasks import generate_questions_task

router = APIRouter(
    prefix="/generate",
    tags=["AI Question Generation"],
    dependencies=[Depends(verify_internal_service)],
    responses={
        401: {"model": ApiErrorResponse, "description": "Unauthorized internal service request"},
        422: {"model": ApiErrorResponse, "description": "Pydantic validation error"},
        502: {"model": ApiErrorResponse, "description": "Groq LLM generation failure"},
    },
)


async def _generate_and_wrap(
    *,
    format_type: GeneratableAssessmentType,
    payload: BaseModel,
    response_cls: Type[BaseModel],
) -> Any:
    questions, metadata = await question_generator.generate(
        format_type=format_type,
        request=payload,
        use_cache=getattr(payload, "use_cache", True),
    )
    return response_cls(questions=questions, metadata=metadata)


@router.post(
    "/mcq",
    response_model=MCQGenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Multi-Choice Questions (MCQs)",
    description="Generates placement-calibrated MCQs matching MNC patterns using LangChain + Groq.",
)
async def generate_mcq(payload: MCQGenerationRequest) -> MCQGenerationResponse:
    return await _generate_and_wrap(
        format_type=GeneratableAssessmentType.MCQ,
        payload=payload,
        response_cls=MCQGenerationResponse,
    )


@router.post(
    "/simulation",
    response_model=SimulationGenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Story-Based Simulation Coding Problems",
    description="Generates narrative simulation coding problems with starter code and hidden test cases.",
)
async def generate_simulation(payload: SimulationGenerationRequest) -> SimulationGenerationResponse:
    return await _generate_and_wrap(
        format_type=GeneratableAssessmentType.SIMULATION,
        payload=payload,
        response_cls=SimulationGenerationResponse,
    )


@router.post(
    "/ui-task",
    response_model=UITaskGenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate UI Modification Tasks",
    description="Generates HTML/CSS/React UI modification tasks with acceptance criteria.",
)
async def generate_ui_task(payload: UITaskGenerationRequest) -> UITaskGenerationResponse:
    return await _generate_and_wrap(
        format_type=GeneratableAssessmentType.UI_TASK,
        payload=payload,
        response_cls=UITaskGenerationResponse,
    )


@router.post(
    "/sql-task",
    response_model=SQLTaskGenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate SQL Query Tasks",
    description="Generates multi-table SQL tasks with DDL schemas, reference queries, and edge cases.",
)
async def generate_sql_task(payload: SQLTaskGenerationRequest) -> SQLTaskGenerationResponse:
    return await _generate_and_wrap(
        format_type=GeneratableAssessmentType.SQL_TASK,
        payload=payload,
        response_cls=SQLTaskGenerationResponse,
    )


@router.post(
    "/batch",
    response_model=BatchGenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Mixed Multi-Format Question Batch",
    description="Generates MCQ, Simulation, UI, and SQL questions concurrently in a single call.",
)
async def generate_batch(payload: BatchGenerationRequest) -> BatchGenerationResponse:
    return await question_generator.generate_batch(payload)


@router.post(
    "/async",
    response_model=AsyncGenerationJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Enqueue Asynchronous Multi-Format Generation Job",
    description="Dispatches a multi-format AI generation batch to the Celery `ai_generation` worker queue.",
)
async def enqueue_async_generation(payload: BatchGenerationRequest) -> AsyncGenerationJobResponse:
    cid = get_correlation_id()
    async_result = generate_questions_task.apply_async(
        args=[payload.model_dump(mode="json")],
        queue="ai_generation",
        headers={"correlation_id": cid},
    )
    return AsyncGenerationJobResponse(
        task_id=str(async_result.id),
        status="QUEUED",
        queue="ai_generation",
        correlation_id=cid,
        message="Multi-format AI generation job enqueued to Celery worker.",
    )
