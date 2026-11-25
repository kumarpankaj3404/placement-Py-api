from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from app.schemas.common import (
    AssessmentType,
    ProgrammingLanguage,
    SqlDialect,
    StrictBaseModel,
    SubmissionStatus,
    ensure_timezone_aware,
)


class SubmissionTestCase(StrictBaseModel):
    input: str = Field(default="", max_length=4000)
    expected_output: str = Field(..., min_length=1, max_length=4000)
    is_hidden: bool = False


class SubmissionJobPayload(StrictBaseModel):
    """
    Canonical submission job pushed by Node.js via Upstash QStash (or internal enqueue API).
    Enforces strict Pydantic validation and server-side deadline fields.
    """

    event_id: str = Field(..., min_length=6, max_length=128, description="Unique idempotency event identifier")
    submission_id: str = Field(..., min_length=1, max_length=128)
    attempt_id: str = Field(..., min_length=1, max_length=128)
    assessment_id: str = Field(..., min_length=1, max_length=128)
    question_id: str = Field(..., min_length=1, max_length=128)
    student_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    type: AssessmentType

    # Authoritative Server-Side Timer fields
    submitted_at: datetime
    deadline_at: datetime
    grace_period_seconds: int = Field(default=0, ge=0, le=300)

    # Format-specific submission fields
    selected_option_ids: Optional[List[str]] = Field(default=None, max_length=10)
    correct_option_ids: Optional[List[str]] = Field(default=None, max_length=10)

    language: Optional[ProgrammingLanguage] = None
    source_code: Optional[str] = Field(default=None, max_length=100_000)
    code_blob_url: Optional[HttpUrl] = None
    test_cases: List[SubmissionTestCase] = Field(default_factory=list, max_length=50)

    html_code: Optional[str] = Field(default=None, max_length=100_000)
    css_code: Optional[str] = Field(default=None, max_length=100_000)
    jsx_code: Optional[str] = Field(default=None, max_length=100_000)
    acceptance_criteria: List[str] = Field(default_factory=list, max_length=25)

    sql_query: Optional[str] = Field(default=None, max_length=50_000)
    dialect: SqlDialect = Field(default=SqlDialect.POSTGRESQL)
    schema_ddl: Optional[str] = Field(default=None, max_length=50_000)
    expected_keywords: List[str] = Field(default_factory=list, max_length=30)

    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("event_id", "submission_id", "attempt_id", "assessment_id", "question_id", "student_id", "tenant_id")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if any(ch.isspace() for ch in value):
            raise ValueError("Identifier fields must not contain whitespace.")
        return value

    @field_validator("submitted_at", "deadline_at")
    @classmethod
    def validate_utc_datetimes(cls, value: datetime, info) -> datetime:
        return ensure_timezone_aware(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_payload_for_type(self) -> "SubmissionJobPayload":
        if self.type == AssessmentType.GAMIFIED:
            raise ValueError(
                "GAMIFIED submissions are handled by the Game Score Validation API (Phase 3), "
                "not the Phase 2 assessment execution worker."
            )

        if self.type == AssessmentType.MCQ:
            if not self.selected_option_ids:
                raise ValueError("MCQ submission requires non-empty 'selected_option_ids'.")

        elif self.type == AssessmentType.SIMULATION:
            if self.language is None:
                raise ValueError("SIMULATION submission requires 'language'.")
            if not self.source_code and not self.code_blob_url:
                raise ValueError("SIMULATION submission requires either 'source_code' or 'code_blob_url'.")

        elif self.type == AssessmentType.UI_TASK:
            if not any([self.html_code, self.css_code, self.jsx_code, self.code_blob_url]):
                raise ValueError(
                    "UI_TASK submission requires at least one of 'html_code', 'css_code', 'jsx_code', or 'code_blob_url'."
                )

        elif self.type == AssessmentType.SQL_TASK:
            if not self.sql_query and not self.code_blob_url:
                raise ValueError("SQL_TASK submission requires either 'sql_query' or 'code_blob_url'.")

        return self


class EvaluationResult(BaseModel):
    event_id: str
    submission_id: str
    attempt_id: str
    assessment_id: str
    question_id: str
    student_id: str
    tenant_id: str
    type: AssessmentType
    status: SubmissionStatus
    is_late: bool
    score: float = Field(..., ge=0.0, le=100.0)
    max_score: float = Field(default=100.0, gt=0.0)
    passed: bool
    feedback: str
    execution_details: Dict[str, Any] = Field(default_factory=dict)
    processed_at: datetime
    correlation_id: str


class EnqueueSubmissionResponse(BaseModel):
    accepted: bool
    duplicate: bool = False
    event_id: str
    submission_id: str
    task_id: Optional[str] = None
    status: SubmissionStatus
    qstash_message_id: Optional[str] = None
    correlation_id: str
    message: str


class JobStatusResponse(BaseModel):
    task_id: str
    celery_state: str
    ready: bool
    successful: Optional[bool] = None
    result: Optional[Any] = None
    error: Optional[str] = None


class QStashDLQPayload(BaseModel):
    """Flexible schema for Upstash QStash Dead Letter Queue notifications."""

    model_config = ConfigDict(extra="allow")

    dlqId: Optional[str] = None
    messageId: Optional[str] = None
    url: Optional[str] = None
    status: Optional[int] = None
    body: Optional[Any] = None
    sourceMessageId: Optional[str] = None
    retried: Optional[int] = None


class DLQEntry(BaseModel):
    event_id: str
    submission_id: Optional[str] = None
    source: str
    reason: str
    payload: Dict[str, Any]
    failed_at: datetime
    correlation_id: str


class DLQListResponse(BaseModel):
    count: int
    entries: List[DLQEntry]
