import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import certifi
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from app.core.config import settings
from app.core.logging import logger
from app.schemas.submission import EvaluationResult


class ExecutionLogService:
    """
    Persists execution run logs and worker audit trails to MongoDB Atlas (M0 Cloud).
    Gracefully becomes a structured-log no-op when MONGODB_URI is not configured.
    """

    def __init__(self) -> None:
        self._client: Optional[MongoClient] = None
        self._lock = threading.Lock()

    @property
    def is_configured(self) -> bool:
        uri = settings.MONGODB_URI.strip()
        return bool(uri) and not uri.startswith("mock-")

    def _get_collection(self):
        if not self.is_configured:
            return None
        if self._client is None:
            with self._lock:
                if self._client is None:
                    kwargs: Dict[str, Any] = {
                        "serverSelectionTimeoutMS": 5000,
                        "connectTimeoutMS": 5000,
                    }
                    if settings.MONGODB_URI.startswith("mongodb+srv://") or "tls=true" in settings.MONGODB_URI.lower():
                        kwargs["tlsCAFile"] = certifi.where()
                    self._client = MongoClient(settings.MONGODB_URI, **kwargs)
        db = self._client[settings.MONGODB_DB_NAME]
        return db[settings.MONGODB_EXECUTION_LOGS_COLLECTION]

    def write_run_log(
        self,
        *,
        result: EvaluationResult,
        task_id: Optional[str] = None,
        retry_count: int = 0,
    ) -> bool:
        """
        Writes an idempotent execution run-log document to MongoDB Atlas.
        Uses `event_id` as an upsert key so worker retries never duplicate log documents.
        """
        collection = self._get_collection()
        if collection is None:
            logger.debug(
                f"MONGODB_URI not configured; skipping Atlas run log write for submission={result.submission_id}"
            )
            return False

        document = {
            "event_id": result.event_id,
            "submission_id": result.submission_id,
            "attempt_id": result.attempt_id,
            "assessment_id": result.assessment_id,
            "question_id": result.question_id,
            "student_id": result.student_id,
            "tenant_id": result.tenant_id,
            "type": result.type.value,
            "status": result.status.value,
            "is_late": result.is_late,
            "passed": result.passed,
            "feedback": result.feedback,
            "execution_details": result.execution_details,
            "task_id": task_id,
            "retry_count": retry_count,
            "correlation_id": result.correlation_id,
            "processed_at": result.processed_at,
            "logged_at": datetime.now(timezone.utc),
        }

        try:
            collection.update_one(
                {"event_id": result.event_id},
                {"$set": document},
                upsert=True,
            )
            logger.info(f"Persisted execution run log in MongoDB Atlas for event_id={result.event_id}")
            return True
        except PyMongoError as exc:
            logger.warning(f"Failed writing execution run log to MongoDB Atlas: {exc}")
            return False


execution_log_service = ExecutionLogService()
