from datetime import datetime
from enum import Enum
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class StrictBaseModel(BaseModel):
    """Base schema for API inputs enforcing strict field boundaries and trimmed strings."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        use_enum_values=False,
    )


class AssessmentType(str, Enum):
    """Canonical assessment types matching the Node.js Prisma schema enum."""

    MCQ = "MCQ"
    SIMULATION = "SIMULATION"
    UI_TASK = "UI_TASK"
    SQL_TASK = "SQL_TASK"
    GAMIFIED = "GAMIFIED"


class GeneratableAssessmentType(str, Enum):
    """Assessment formats supported by Phase 2 AI question generation."""

    MCQ = "MCQ"
    SIMULATION = "SIMULATION"
    UI_TASK = "UI_TASK"
    SQL_TASK = "SQL_TASK"


class DifficultyLevel(str, Enum):
    EASY = "EASY"
    MEDIUM = "MEDIUM"
    HARD = "HARD"


class ProgrammingLanguage(str, Enum):
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JAVA = "java"
    CPP = "cpp"


class SqlDialect(str, Enum):
    POSTGRESQL = "postgresql"
    MYSQL = "mysql"
    SQLITE = "sqlite"


class SubmissionStatus(str, Enum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    LATE_REJECTED = "LATE_REJECTED"
    FAILED = "FAILED"
    DUPLICATE_SKIPPED = "DUPLICATE_SKIPPED"
    DEAD_LETTERED = "DEAD_LETTERED"


class TopicTag(BaseModel):
    """Granular curriculum metadata attached to generated questions."""

    model_config = ConfigDict(str_strip_whitespace=True)

    subject: str = Field(..., min_length=2, max_length=80, examples=["DSA"])
    topic: str = Field(..., min_length=2, max_length=100, examples=["Graphs"])
    subtopic: Optional[str] = Field(default=None, max_length=100, examples=["BFS Shortest Path"])


class ErrorDetail(BaseModel):
    loc: List[str]
    msg: str
    type: str


class ApiErrorResponse(BaseModel):
    error: str
    code: str
    detail: Any
    correlation_id: str
    path: str


def ensure_timezone_aware(value: datetime, field_name: str = "datetime") -> datetime:
    """Validates that a datetime includes explicit timezone info (e.g. Z or +00:00)."""
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError(f"'{field_name}' must be timezone-aware (ISO-8601 with UTC offset or 'Z').")
    return value
