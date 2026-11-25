from typing import List
from pydantic import BaseModel, Field

from app.prompts.base import build_prompt_and_parser
from app.schemas.generation import GeneratedMCQQuestion


class MCQBatchEnvelope(BaseModel):
    questions: List[GeneratedMCQQuestion] = Field(..., min_length=1)


_SPECIALTY_INSTRUCTIONS = """Specialty: Multiple-Choice Question (MCQ) Design.
- Provide between 4 and 6 crisp options with IDs 'A', 'B', 'C', 'D' (and 'E'/'F' if needed).
- Distractors must reflect realistic misconceptions or subtle off-by-one/edge-case mistakes.
- When `allow_multiple_correct` is false, `correct_option_ids` MUST contain exactly 1 option ID.
- When `include_code_snippet` is true, populate `code_snippet` with clean, readable code relevant to the question."""

_HUMAN_INSTRUCTIONS = """Generate exactly {count} high-quality placement MCQ question(s).
- Subject: {subject}
- Topic: {topic}
- Difficulty: {difficulty}
- Multiple Correct Allowed: {allow_multiple_correct}
- Include Code Snippet: {include_code_snippet}
- MNC Pattern Guidance: {company_guidance}

Set `format` to "MCQ" and ensure `difficulty` is "{difficulty}" on every item."""

MCQ_PROMPT, MCQ_PARSER = build_prompt_and_parser(
    specialty_instructions=_SPECIALTY_INSTRUCTIONS,
    human_instructions=_HUMAN_INSTRUCTIONS,
    output_schema=MCQBatchEnvelope,
)
