from typing import List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.common import (
    DifficultyLevel,
    GeneratableAssessmentType,
    ProgrammingLanguage,
    SqlDialect,
    StrictBaseModel,
    TopicTag,
)


# ---------------------------------------------------------------------------
# Request Schemas (Strict Input Validation)
# ---------------------------------------------------------------------------


class BaseGenerationRequest(StrictBaseModel):
    subject: str = Field(default="Computer Science", min_length=2, max_length=80)
    topic: str = Field(..., min_length=2, max_length=120)
    difficulty: DifficultyLevel = Field(default=DifficultyLevel.MEDIUM)
    company_pattern: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=60,
        description="Optional MNC hiring pattern (e.g., 'TCS NQT', 'Accenture', 'Capgemini')",
    )
    count: int = Field(default=1, ge=1, le=5)
    use_cache: bool = Field(default=True, description="Reuse cached generation output in Redis if available")


class MCQGenerationRequest(BaseGenerationRequest):
    allow_multiple_correct: bool = Field(default=False)
    include_code_snippet: bool = Field(default=False)


class SimulationGenerationRequest(BaseGenerationRequest):
    language: ProgrammingLanguage = Field(default=ProgrammingLanguage.PYTHON)
    min_test_cases: int = Field(default=3, ge=2, le=8)


class UITaskGenerationRequest(BaseGenerationRequest):
    framework: Literal["html_css_js", "react_tailwind"] = Field(default="react_tailwind")


class SQLTaskGenerationRequest(BaseGenerationRequest):
    dialect: SqlDialect = Field(default=SqlDialect.POSTGRESQL)
    min_tables: int = Field(default=2, ge=1, le=5)


class BatchGenerationItem(StrictBaseModel):
    format: GeneratableAssessmentType
    subject: str = Field(default="Computer Science", min_length=2, max_length=80)
    topic: str = Field(..., min_length=2, max_length=120)
    difficulty: DifficultyLevel = Field(default=DifficultyLevel.MEDIUM)
    company_pattern: Optional[str] = Field(default=None, min_length=2, max_length=60)
    count: int = Field(default=1, ge=1, le=5)
    language: ProgrammingLanguage = Field(default=ProgrammingLanguage.PYTHON)
    framework: Literal["html_css_js", "react_tailwind"] = Field(default="react_tailwind")
    dialect: SqlDialect = Field(default=SqlDialect.POSTGRESQL)
    allow_multiple_correct: bool = Field(default=False)
    include_code_snippet: bool = Field(default=False)


class BatchGenerationRequest(StrictBaseModel):
    items: List[BatchGenerationItem] = Field(..., min_length=1, max_length=4)
    use_cache: bool = Field(default=True)

    @model_validator(mode="after")
    def validate_total_question_budget(self) -> "BatchGenerationRequest":
        total = sum(item.count for item in self.items)
        if total > 10:
            raise ValueError(f"Total batch question count ({total}) exceeds maximum allowed limit of 10.")
        return self


# ---------------------------------------------------------------------------
# Structured Output & Response Schemas
# ---------------------------------------------------------------------------


class MCQOption(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(..., min_length=1, max_length=10, examples=["A"])
    text: str = Field(..., min_length=1, max_length=1000)


class GeneratedMCQQuestion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    format: Literal[GeneratableAssessmentType.MCQ] = GeneratableAssessmentType.MCQ
    title: str = Field(..., min_length=5, max_length=200)
    question_text: str = Field(..., min_length=10, max_length=3000)
    code_snippet: Optional[str] = Field(default=None, max_length=3000)
    options: List[MCQOption] = Field(..., min_length=4, max_length=6)
    correct_option_ids: List[str] = Field(..., min_length=1, max_length=4)
    explanation: str = Field(..., min_length=10, max_length=2000)
    difficulty: DifficultyLevel
    topic_tag: TopicTag
    estimated_time_minutes: int = Field(default=2, ge=1, le=30)

    @model_validator(mode="after")
    def validate_options_and_answers(self) -> "GeneratedMCQQuestion":
        option_ids = [opt.id for opt in self.options]
        if len(set(option_ids)) != len(option_ids):
            raise ValueError("MCQ option IDs must be unique.")
        missing = [ans for ans in self.correct_option_ids if ans not in option_ids]
        if missing:
            raise ValueError(f"correct_option_ids references unknown option IDs: {missing}")
        return self


class TestCaseSpec(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    input: str = Field(..., max_length=2000)
    expected_output: str = Field(..., min_length=1, max_length=2000)
    is_hidden: bool = False
    explanation: Optional[str] = Field(default=None, max_length=500)


class GeneratedSimulationQuestion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    format: Literal[GeneratableAssessmentType.SIMULATION] = GeneratableAssessmentType.SIMULATION
    title: str = Field(..., min_length=5, max_length=200)
    story_context: str = Field(..., min_length=30, max_length=4000)
    problem_statement: str = Field(..., min_length=20, max_length=4000)
    input_format: str = Field(..., min_length=5, max_length=1500)
    output_format: str = Field(..., min_length=5, max_length=1500)
    constraints: List[str] = Field(..., min_length=1, max_length=10)
    language: ProgrammingLanguage
    starter_code: str = Field(..., min_length=5, max_length=5000)
    reference_solution_outline: str = Field(..., min_length=10, max_length=3000)
    test_cases: List[TestCaseSpec] = Field(..., min_length=2, max_length=10)
    time_limit_ms: int = Field(default=2000, ge=500, le=10000)
    memory_limit_mb: int = Field(default=256, ge=64, le=1024)
    difficulty: DifficultyLevel
    topic_tag: TopicTag
    estimated_time_minutes: int = Field(default=25, ge=5, le=120)


class UIAcceptanceCriterion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    criterion_id: str = Field(..., min_length=1, max_length=32)
    description: str = Field(..., min_length=5, max_length=500)
    selector_or_rule: str = Field(..., min_length=2, max_length=300)
    weight: int = Field(default=25, ge=1, le=100)


class GeneratedUITaskQuestion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    format: Literal[GeneratableAssessmentType.UI_TASK] = GeneratableAssessmentType.UI_TASK
    title: str = Field(..., min_length=5, max_length=200)
    scenario: str = Field(..., min_length=20, max_length=3000)
    framework: str = Field(..., min_length=2, max_length=40)
    requirements: List[str] = Field(..., min_length=2, max_length=10)
    starter_html: Optional[str] = Field(default=None, max_length=8000)
    starter_css: Optional[str] = Field(default=None, max_length=8000)
    starter_jsx: Optional[str] = Field(default=None, max_length=8000)
    acceptance_criteria: List[UIAcceptanceCriterion] = Field(..., min_length=2, max_length=10)
    expected_solution_notes: str = Field(..., min_length=10, max_length=2000)
    difficulty: DifficultyLevel
    topic_tag: TopicTag
    estimated_time_minutes: int = Field(default=20, ge=5, le=90)

    @model_validator(mode="after")
    def validate_starter_code_present(self) -> "GeneratedUITaskQuestion":
        if not any([self.starter_html, self.starter_css, self.starter_jsx]):
            raise ValueError("UI task must include at least one of starter_html, starter_css, or starter_jsx.")
        return self


class SQLTableSchema(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    table_name: str = Field(..., min_length=1, max_length=64)
    ddl: str = Field(..., min_length=10, max_length=3000)
    sample_rows_description: str = Field(..., min_length=5, max_length=1500)


class GeneratedSQLTaskQuestion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    format: Literal[GeneratableAssessmentType.SQL_TASK] = GeneratableAssessmentType.SQL_TASK
    title: str = Field(..., min_length=5, max_length=200)
    scenario: str = Field(..., min_length=20, max_length=3000)
    dialect: SqlDialect
    tables: List[SQLTableSchema] = Field(..., min_length=1, max_length=6)
    query_requirement: str = Field(..., min_length=10, max_length=2000)
    expected_output_columns: List[str] = Field(..., min_length=1, max_length=20)
    reference_query: str = Field(..., min_length=10, max_length=3000)
    edge_cases: List[str] = Field(default_factory=list, max_length=8)
    difficulty: DifficultyLevel
    topic_tag: TopicTag
    estimated_time_minutes: int = Field(default=15, ge=3, le=60)


GeneratedQuestionUnion = Union[
    GeneratedMCQQuestion,
    GeneratedSimulationQuestion,
    GeneratedUITaskQuestion,
    GeneratedSQLTaskQuestion,
]


class GenerationMetadata(BaseModel):
    model_used: str
    cache_hit: bool = False
    latency_ms: float
    correlation_id: str


class MCQGenerationResponse(BaseModel):
    format: Literal[GeneratableAssessmentType.MCQ] = GeneratableAssessmentType.MCQ
    questions: List[GeneratedMCQQuestion]
    metadata: GenerationMetadata


class SimulationGenerationResponse(BaseModel):
    format: Literal[GeneratableAssessmentType.SIMULATION] = GeneratableAssessmentType.SIMULATION
    questions: List[GeneratedSimulationQuestion]
    metadata: GenerationMetadata


class UITaskGenerationResponse(BaseModel):
    format: Literal[GeneratableAssessmentType.UI_TASK] = GeneratableAssessmentType.UI_TASK
    questions: List[GeneratedUITaskQuestion]
    metadata: GenerationMetadata


class SQLTaskGenerationResponse(BaseModel):
    format: Literal[GeneratableAssessmentType.SQL_TASK] = GeneratableAssessmentType.SQL_TASK
    questions: List[GeneratedSQLTaskQuestion]
    metadata: GenerationMetadata


class BatchGenerationResponse(BaseModel):
    total_generated: int
    questions: List[GeneratedQuestionUnion]
    metadata: GenerationMetadata


class AsyncGenerationJobResponse(BaseModel):
    task_id: str
    status: str
    queue: str
    correlation_id: str
    message: str
