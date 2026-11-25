from typing import List
from pydantic import BaseModel, Field

from app.prompts.base import build_prompt_and_parser
from app.schemas.generation import GeneratedSimulationQuestion


class SimulationBatchEnvelope(BaseModel):
    questions: List[GeneratedSimulationQuestion] = Field(..., min_length=1)


_SPECIALTY_INSTRUCTIONS = """Specialty: Story-Based Simulation Coding Problems.
- Frame each coding problem as a realistic engineering scenario (e.g., FinTech payment ledger reconciliation, cloud API rate limiter, warehouse order routing, hospital triage queue) rather than abstract textbook prompts.
- Provide explicit input_format, output_format, and realistic algorithmic constraints.
- Provide compilable/runnable `starter_code` in the requested programming language.
- Include at least `min_test_cases` deterministic test cases (mix public sample cases with `is_hidden: false` and edge/stress cases with `is_hidden: true`)."""

_HUMAN_INSTRUCTIONS = """Generate exactly {count} story-based Simulation coding challenge(s).
- Subject: {subject}
- Topic: {topic}
- Difficulty: {difficulty}
- Target Language: {language}
- Minimum Test Cases Per Problem: {min_test_cases}
- MNC Pattern Guidance: {company_guidance}

Set `format` to "SIMULATION", `language` to "{language}", and `difficulty` to "{difficulty}" on every item."""

SIMULATION_PROMPT, SIMULATION_PARSER = build_prompt_and_parser(
    specialty_instructions=_SPECIALTY_INSTRUCTIONS,
    human_instructions=_HUMAN_INSTRUCTIONS,
    output_schema=SimulationBatchEnvelope,
)
