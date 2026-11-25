from datetime import datetime, timezone
from typing import Optional

from celery.result import AsyncResult
from fastapi import APIRouter, Depends, Query, status

from app.core.config import settings
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_correlation_id, logger
from app.core.security import (
    QStashVerificationContext,
    verify_internal_service,
    verify_qstash_request,
)
from app.schemas.common import ApiErrorResponse, SubmissionStatus
from app.schemas.submission import (
    DLQEntry,
    DLQListResponse,
    EnqueueSubmissionResponse,
    JobStatusResponse,
    QStashDLQPayload,
    SubmissionJobPayload,
)
from app.services.redis_service import redis_service
from app.worker.celery_app import celery_app
from app.worker.tasks.submission_tasks import process_submission_task

router = APIRouter(
    prefix="/workers",
    tags=["Async Workers & QStash Bridge"],
    responses={
        401: {"model": ApiErrorResponse, "description": "Invalid QStash signature or internal secret"},
        422: {"model": ApiErrorResponse, "description": "Invalid submission job payload"},
        503: {"model": ApiErrorResponse, "description": "Queue or Redis dependency unavailable"},
    },
)


async def _dispatch_submission_job(
    *,
    payload: SubmissionJobPayload,
    qstash_message_id: Optional[str] = None,
) -> EnqueueSubmissionResponse:
    """
    Shared ingress pipeline:
    1. Atomically claims Redis idempotency key for event_id.
    2. Dispatches Celery task onto `submissions` queue.
    3. Rolls back ingress claim if Celery dispatch fails so QStash can retry safely.
    """
    cid = get_correlation_id()
    ingress_key = f"placeprep:ingress:event:{payload.event_id}"

    claimed = await redis_service.claim_idempotency_key(
        key=ingress_key,
        value=payload.submission_id,
        expire_seconds=settings.IDEMPOTENCY_TTL_SECONDS,
    )
    if not claimed:
        logger.info(
            f"Duplicate submission webhook ignored (event_id={payload.event_id}, submission_id={payload.submission_id})"
        )
        return EnqueueSubmissionResponse(
            accepted=True,
            duplicate=True,
            event_id=payload.event_id,
            submission_id=payload.submission_id,
            task_id=None,
            status=SubmissionStatus.DUPLICATE_SKIPPED,
            qstash_message_id=qstash_message_id,
            correlation_id=cid,
            message="Duplicate event_id detected; skipped redundant enqueue.",
        )

    try:
        async_result = process_submission_task.apply_async(
            args=[payload.model_dump(mode="json")],
            queue="submissions",
            headers={"correlation_id": cid},
        )
    except Exception as exc:
        logger.error(f"Failed enqueueing submission={payload.submission_id} to Celery: {exc}")
        await redis_service.delete(ingress_key)
        raise ExternalServiceError(
            "Unable to enqueue submission task to Celery broker.",
            details=str(exc),
        ) from exc

    logger.info(
        f"Enqueued submission={payload.submission_id} type={payload.type.value} "
        f"task_id={async_result.id} qstash_msg={qstash_message_id}"
    )
    return EnqueueSubmissionResponse(
        accepted=True,
        duplicate=False,
        event_id=payload.event_id,
        submission_id=payload.submission_id,
        task_id=str(async_result.id),
        status=SubmissionStatus.QUEUED,
        qstash_message_id=qstash_message_id,
        correlation_id=cid,
        message="Submission accepted and dispatched to Celery worker.",
    )


@router.post(
    "/qstash/submissions",
    response_model=EnqueueSubmissionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upstash QStash Submission Webhook",
    description="Receives QStash-delivered student submissions, verifies Upstash-Signature JWT, enforces Redis idempotency, and enqueues Celery evaluation.",
)
async def ingest_qstash_submission(
    payload: SubmissionJobPayload,
    qstash_ctx: QStashVerificationContext = Depends(verify_qstash_request),
) -> EnqueueSubmissionResponse:
    return await _dispatch_submission_job(
        payload=payload,
        qstash_message_id=qstash_ctx.message_id,
    )


@router.post(
    "/submissions/enqueue",
    response_model=EnqueueSubmissionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_internal_service)],
    summary="Direct Internal Submission Enqueue",
    description="Internal service endpoint for enqueueing validated submissions directly onto the Celery queue.",
)
async def enqueue_submission_direct(payload: SubmissionJobPayload) -> EnqueueSubmissionResponse:
    return await _dispatch_submission_job(payload=payload, qstash_message_id=None)


@router.post(
    "/qstash/dlq",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upstash QStash Dead Letter Queue Receiver",
    description="Receives failed QStash deliveries routed to the Dead Letter Queue and persists audit metadata in Redis.",
)
async def ingest_qstash_dlq(
    payload: QStashDLQPayload,
    qstash_ctx: QStashVerificationContext = Depends(verify_qstash_request),
) -> dict:
    cid = get_correlation_id()
    body_dict = payload.body if isinstance(payload.body, dict) else {"raw_body": payload.body}
    event_id = str(body_dict.get("event_id") or payload.sourceMessageId or payload.messageId or "unknown")
    entry = DLQEntry(
        event_id=event_id,
        submission_id=body_dict.get("submission_id"),
        source="upstash_qstash_dlq",
        reason=f"QStash delivery exhausted retries (http_status={payload.status}, retried={payload.retried})",
        payload=payload.model_dump(mode="json"),
        failed_at=datetime.now(timezone.utc),
        correlation_id=cid,
    )
    await redis_service.push_dlq_entry(entry.model_dump(mode="json"))
    logger.error(f"Recorded QStash DLQ notification for event_id={event_id} msg_id={qstash_ctx.message_id}")
    return {"recorded": True, "event_id": event_id, "correlation_id": cid}


@router.get(
    "/jobs/{task_id}",
    response_model=JobStatusResponse,
    dependencies=[Depends(verify_internal_service)],
    summary="Get Celery Task Status",
    description="Queries Celery result backend for task execution status and output.",
)
async def get_job_status(task_id: str) -> JobStatusResponse:
    res = AsyncResult(task_id, app=celery_app)
    try:
        state = res.state
        ready = res.ready()
        successful = res.successful() if ready else None
        result_data = res.result if ready and successful else None
        error_msg = str(res.result) if ready and not successful else None
    except Exception as exc:
        raise ExternalServiceError(
            "Unable to query Celery result backend.",
            details=str(exc),
        ) from exc

    return JobStatusResponse(
        task_id=task_id,
        celery_state=state,
        ready=ready,
        successful=successful,
        result=result_data,
        error=error_msg,
    )


@router.get(
    "/dlq",
    response_model=DLQListResponse,
    dependencies=[Depends(verify_internal_service)],
    summary="List Dead Letter Queue Entries",
    description="Returns recent dead-lettered submission tasks captured by Celery or QStash DLQ.",
)
async def list_dlq_entries(limit: int = Query(default=25, ge=1, le=100)) -> DLQListResponse:
    raw_entries = await redis_service.list_dlq_entries(limit=limit)
    parsed_entries = [DLQEntry.model_validate(item) for item in raw_entries]
    return DLQListResponse(count=len(parsed_entries), entries=parsed_entries)
