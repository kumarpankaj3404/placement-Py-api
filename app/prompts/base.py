from typing import Any, Dict
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel


COMMON_SYSTEM_GUARDRAILS = """You are a Principal Technical Assessment Architect designing corporate campus hiring evaluations for PlacePrep Secure (targeting top MNC recruitment drives such as TCS NQT, Accenture, Capgemini, Infosys, and Cognizant).

Strict Engineering Rules:
1. Return ONLY a valid JSON object matching the exact requested schema.
2. Do not wrap JSON in markdown prose or commentary outside the JSON object.
3. Ensure every question includes accurate curriculum classification in `topic_tag` (`subject`, `topic`, `subtopic`).
4. Avoid trivial textbook trivia; craft practical, unambiguous, production-grounded problems calibrated to the requested difficulty.
5. Never include placeholder ellipses ('...') in starter code, SQL DDL, or test cases; everything must be runnable and self-contained.
6. Keep code snippets (`starter_code`, `starter_html`, `starter_css`, `starter_jsx`, `ddl`) concise, clean, and under 50 lines."""


def build_prompt_and_parser(
    *,
    specialty_instructions: str,
    human_instructions: str,
    output_schema: type[BaseModel],
) -> tuple[ChatPromptTemplate, PydanticOutputParser]:
    """Builds a reusable LangChain ChatPromptTemplate paired with its PydanticOutputParser."""
    parser = PydanticOutputParser(pydantic_object=output_schema)
    system_message = f"{COMMON_SYSTEM_GUARDRAILS}\n\n{specialty_instructions}\n\n{{format_instructions}}"
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("human", human_instructions),
        ]
    ).partial(format_instructions="")
    return prompt, parser


def format_company_context(company_pattern: str | None) -> str:
    """Formats optional MNC recruitment pattern guidance for prompt variables."""
    if company_pattern and company_pattern.strip():
        return (
            f"Align tone, complexity, and evaluation style with '{company_pattern.strip()}' "
            "corporate placement hiring assessments."
        )
    return "Follow modern enterprise technical placement screening standards."


def build_base_prompt_vars(
    *,
    subject: str,
    topic: str,
    difficulty: str,
    count: int,
    company_pattern: str | None,
) -> Dict[str, Any]:
    return {
        "subject": subject,
        "topic": topic,
        "difficulty": difficulty,
        "count": count,
        "company_guidance": format_company_context(company_pattern),
    }
