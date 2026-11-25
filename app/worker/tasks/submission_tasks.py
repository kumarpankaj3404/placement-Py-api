from datetime import datetime, timezone
from typing import Any, Dict

from celery import Task
from celery.exceptions import MaxRetriesExceededError, Retry

from app.core.config import settings
from app.core.logging import get_correlation_id, logger
from app.schemas.common import SubmissionStatus
from app.schemas.submission import DLQEntry, SubmissionJobPayload
from app.services.callback_service import callback_service
from app.services.execution_log_service import execution_log_service
from app.services.redis_service import sync_redis_service
from app.services.submission_processor import submission_processor
from app.worker.celery_app import celery_app


def _push_to_dlq(payload_dict: Dict[str, Any], reason: str) -> None:
    entry = DLQEntry(
        event_id=str(payload_dict.get("event_id", "unknown")),
        submission_id=payload_dict.get("submission_id"),
        source="celery_worker",
        reason=reason,
        payload=payload_dict,
        failed_at=datetime.now(timezone.utc),
        correlation_id=get_correlation_id(),
    )
    sync_redis_service.push_dlq_entry(entry.model_dump(mode="json"))


@celery_app.task(
    bind=True,
    name="app.worker.tasks.submission_tasks.process_submission_task",
    max_retries=settings.CELERY_TASK_MAX_RETRIES,
    acks_late=True,
)
def process_submission_task(self: Task, payload_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Celery task that validates, checks worker-level idempotency, evaluates a student
    submission against authoritative deadlines, logs evidence to MongoDB Atlas,
    and posts callbacks to Node.js. Retries with exponential backoff and routes
    exhausted failures to the Dead Letter Queue.
    """
    payload = SubmissionJobPayload.model_validate(payload_dict)
    result_cache_key = f"placeprep:worker:result:{payload.event_id}"

    # Worker-level idempotency check (safe against redelivery after prior completion)
    existing = sync_redis_service.get_json(result_cache_key)
    if existing is not None:
        logger.info(
            f"Worker skipping duplicate already-completed submission event_id={payload.event_id}"
        )
        return {
            **existing,
            "status": SubmissionStatus.DUPLICATE_SKIPPED.value,
            "duplicate": True,
        }

    try:
        result = submission_processor.process(payload)
        execution_log_service.write_run_log(
            result=result,
            task_id=getattr(self.request, "id", None),
            retry_count=getattr(self.request, "retries", 0),
        )
        callback_service.send_submission_result(result)

        serialized = result.model_dump(mode="json")
        sync_redis_service.set_json(
            result_cache_key,
            serialized,
            expire_seconds=settings.IDEMPOTENCY_TTL_SECONDS,
        )
        logger.info(
            f"Completed submission={payload.submission_id} type={payload.type.value} "
            f"status={result.status.value} score={result.score}"
        )
        return serialized

    except Retry:
        raise
    except MaxRetriesExceededError as exc:
        logger.error(
            f"Submission={payload.submission_id} exceeded max retries; moving to DLQ. Error: {exc}"
        )
        _push_to_dlq(payload_dict, reason=str(exc))
        raise
    except Exception as exc:
        retries = getattr(self.request, "retries", 0)
        max_retries = getattr(self, "max_retries", settings.CELERY_TASK_MAX_RETRIES)

        if retries < max_retries:
            countdown = settings.CELERY_RETRY_BACKOFF_BASE_SECONDS * (2 ** retries)
            logger.warning(
                f"Retrying submission={payload.submission_id} (attempt {retries + 1}/{max_retries}) "
                f"in {countdown}s due to error: {exc}"
            )
            raise self.retry(exc=exc, countdown=countdown)

        logger.error(
            f"Submission={payload.submission_id} exhausted {max_retries} retries; moving to DLQ. Error: {exc}"
        )
        _push_to_dlq(payload_dict, reason=str(exc))
        raise
