from typing import List
from pydantic import BaseModel, Field

from app.prompts.base import build_prompt_and_parser
from app.schemas.generation import GeneratedSQLTaskQuestion


class SQLTaskBatchEnvelope(BaseModel):
    questions: List[GeneratedSQLTaskQuestion] = Field(..., min_length=1)


_SPECIALTY_INSTRUCTIONS = """Specialty: Production SQL Query & Database Analytics Tasks.
- Design realistic multi-table relational business schemas (e.g., e-commerce orders, campus placement drives, SaaS billing subscriptions, banking transactions).
- Provide valid DDL (`CREATE TABLE ...`) in `tables` strictly matching the requested SQL dialect.
- Craft analytical query requirements testing JOINs, GROUP BY/HAVING, CTEs, subqueries, NULL handling, or window functions calibrated to difficulty.
- Include accurate `expected_output_columns`, an optimized `reference_query`, and `edge_cases` (e.g., ties, NULLs, empty groups)."""

_HUMAN_INSTRUCTIONS = """Generate exactly {count} SQL query task(s).
- Subject: {subject}
- Topic: {topic}
- Difficulty: {difficulty}
- SQL Dialect: {dialect}
- Minimum Related Tables: {min_tables}
- MNC Pattern Guidance: {company_guidance}

Set `format` to "SQL_TASK", `dialect` to "{dialect}", and `difficulty` to "{difficulty}" on every item."""

SQL_TASK_PROMPT, SQL_TASK_PARSER = build_prompt_and_parser(
    specialty_instructions=_SPECIALTY_INSTRUCTIONS,
    human_instructions=_HUMAN_INSTRUCTIONS,
    output_schema=SQLTaskBatchEnvelope,
)
