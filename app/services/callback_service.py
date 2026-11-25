from typing import Dict

import httpx

from app.core.config import settings
from app.core.logging import get_correlation_id, logger
from app.schemas.submission import EvaluationResult


class CallbackService:
    """
    Delivers processed submission evaluation results back to the Node.js Core Platform
    when NODE_CALLBACK_URL is configured.
    """

    @property
    def is_configured(self) -> bool:
        return bool(settings.NODE_CALLBACK_URL.strip())

    def send_submission_result(self, result: EvaluationResult) -> bool:
        """
        Synchronously posts evaluation result JSON to Node.js inside Celery worker context.
        Returns True if delivered (2xx), False if skipped or delivery failed.
        """
        callback_url = settings.NODE_CALLBACK_URL.strip()
        if not callback_url:
            logger.debug(
                f"NODE_CALLBACK_URL not configured; skipping HTTP callback for submission={result.submission_id}"
            )
            return False

        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "X-Correlation-ID": result.correlation_id or get_correlation_id(),
        }
        if settings.INTERNAL_API_KEY.strip():
            headers["X-Internal-Secret"] = settings.INTERNAL_API_KEY.strip()

        try:
            with httpx.Client(timeout=settings.NODE_CALLBACK_TIMEOUT_SECONDS) as client:
                response = client.post(
                    callback_url,
                    json=result.model_dump(mode="json"),
                    headers=headers,
                )
                response.raise_for_status()
            logger.info(
                f"Delivered evaluation callback to Node.js for submission={result.submission_id} "
                f"(status={response.status_code})"
            )
            return True
        except httpx.HTTPError as exc:
            logger.warning(
                f"Node.js callback delivery failed for submission={result.submission_id}: {exc}"
            )
            return False


callback_service = CallbackService()
