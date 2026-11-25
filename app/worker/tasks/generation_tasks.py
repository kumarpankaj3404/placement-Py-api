from typing import Any, Dict

from celery import Task
from celery.exceptions import Retry

from app.core.config import settings
from app.core.logging import logger
from app.schemas.generation import BatchGenerationRequest
from app.services.question_generator import question_generator
from app.worker.celery_app import celery_app


@celery_app.task(
    bind=True,
    name="app.worker.tasks.generation_tasks.generate_questions_task",
    max_retries=2,
    acks_late=True,
)
def generate_questions_task(self: Task, request_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Celery background task for generating large multi-format AI question batches
    using LangChain + Groq without blocking FastAPI HTTP request workers.
    """
    batch_request = BatchGenerationRequest.model_validate(request_dict)
    try:
        response = question_generator.generate_batch_sync(batch_request)
        logger.info(f"Async AI batch generated {response.total_generated} question(s).")
        return response.model_dump(mode="json")
    except Retry:
        raise
    except Exception as exc:
        retries = getattr(self.request, "retries", 0)
        max_retries = getattr(self, "max_retries", 2)
        if retries < max_retries:
            countdown = settings.CELERY_RETRY_BACKOFF_BASE_SECONDS * (2 ** retries)
            logger.warning(f"Retrying AI batch generation ({retries + 1}/{max_retries}) in {countdown}s: {exc}")
            raise self.retry(exc=exc, countdown=countdown)
        logger.error(f"Async AI batch generation failed permanently: {exc}")
        raise
