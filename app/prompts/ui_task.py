from typing import List
from pydantic import BaseModel, Field

from app.prompts.base import build_prompt_and_parser
from app.schemas.generation import GeneratedUITaskQuestion


class UITaskBatchEnvelope(BaseModel):
    questions: List[GeneratedUITaskQuestion] = Field(..., min_length=1)


_SPECIALTY_INSTRUCTIONS = """Specialty: Frontend UI Modification & Debugging Tasks.
- Design realistic frontend engineering tasks where a student modifies or fixes an existing UI component (accessibility, responsive layout, state synchronization, form validation, Tailwind styling, or interactive sorting/filtering).
- Populate starter code appropriately (`starter_jsx` and optional `starter_css` for `react_tailwind`; `starter_html` and `starter_css` for `html_css_js`).
- Provide measurable `acceptance_criteria` with clear DOM selectors or CSS rules and numeric `weight` values."""

_HUMAN_INSTRUCTIONS = """Generate exactly {count} UI modification task(s).
- Subject: {subject}
- Topic: {topic}
- Difficulty: {difficulty}
- Framework: {framework}
- MNC Pattern Guidance: {company_guidance}

Set `format` to "UI_TASK", `framework` to "{framework}", and `difficulty` to "{difficulty}" on every item."""

UI_TASK_PROMPT, UI_TASK_PARSER = build_prompt_and_parser(
    specialty_instructions=_SPECIALTY_INSTRUCTIONS,
    human_instructions=_HUMAN_INSTRUCTIONS,
    output_schema=UITaskBatchEnvelope,
)
