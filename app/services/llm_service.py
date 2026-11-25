import time
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

import langchain_groq.chat_models as groq_chat_models
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel

from app.core.config import settings
from app.core.exceptions import LLMGenerationError
from app.core.logging import logger

SchemaT = TypeVar("SchemaT", bound=BaseModel)
_STRICT_STRUCTURED_MODELS = getattr(
    groq_chat_models,
    "_STRICT_STRUCTURED_OUTPUT_MODELS",
    frozenset({"openai/gpt-oss-20b", "openai/gpt-oss-120b"}),
)


class GroqLLMService:
    """
    Production-grade LangChain-Groq wrapper service.
    Provides managed ChatGroq instances, structured output invocation,
    primary-to-fallback model failover, and status verification.
    """

    def __init__(self) -> None:
        self._primary_model: Optional[ChatGroq] = None
        self._fallback_model: Optional[ChatGroq] = None
        self.is_configured: bool = False
        self._check_configuration()

    def _check_configuration(self) -> bool:
        """Validates whether a valid Groq API key is present in settings."""
        key = settings.GROQ_API_KEY
        if key and not key.startswith("mock-") and not key.startswith("gsk_your"):
            self.is_configured = True
            return True
        self.is_configured = False
        return False

    def _candidate_models(self) -> List[str]:
        models = [settings.GROQ_MODEL]
        if settings.GROQ_FALLBACK_MODEL and settings.GROQ_FALLBACK_MODEL not in models:
            models.append(settings.GROQ_FALLBACK_MODEL)
        return models

    def get_llm(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_retries: Optional[int] = None,
        streaming: bool = False,
        max_tokens: Optional[int] = 4096,
    ) -> ChatGroq:
        """Returns a configured ChatGroq instance."""
        model_name = model or settings.GROQ_MODEL
        temp = temperature if temperature is not None else settings.GROQ_TEMPERATURE
        retries = max_retries if max_retries is not None else settings.GROQ_MAX_RETRIES

        if not settings.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set. Please provide a valid Groq API key in .env or environment variables."
            )

        return ChatGroq(
            groq_api_key=settings.GROQ_API_KEY,
            model_name=model_name,
            temperature=temp,
            max_retries=retries,
            max_tokens=max_tokens,
            timeout=settings.LLM_REQUEST_TIMEOUT_SECONDS,
            streaming=streaming,
        )

    def get_fallback_llm(self) -> ChatGroq:
        """Returns the lighter/faster fallback model (e.g. llama-3.1-8b-instant)."""
        return self.get_llm(
            model=settings.GROQ_FALLBACK_MODEL,
            temperature=settings.GROQ_TEMPERATURE,
        )

    def _build_structured_chain(
        self,
        *,
        prompt: ChatPromptTemplate,
        output_schema: Type[SchemaT],
        model_name: str,
        temperature: Optional[float],
    ):
        llm = self.get_llm(model=model_name, temperature=temperature)
        supports_strict_schema = model_name in _STRICT_STRUCTURED_MODELS
        if supports_strict_schema:
            configured_prompt = prompt.partial(format_instructions="")
            structured_llm = llm.with_structured_output(
                output_schema,
                method="json_schema",
                strict=True,
            )
        else:
            parser = PydanticOutputParser(pydantic_object=output_schema)
            configured_prompt = prompt.partial(
                format_instructions=parser.get_format_instructions()
            )
            structured_llm = llm.with_structured_output(
                output_schema,
                method="json_mode",
            )
        return configured_prompt | structured_llm

    async def ainvoke_structured(
        self,
        *,
        prompt: ChatPromptTemplate,
        prompt_vars: Dict[str, Any],
        output_schema: Type[SchemaT],
        temperature: Optional[float] = None,
    ) -> Tuple[SchemaT, str]:
        """
        Asynchronously invokes a LangChain structured-output chain using Groq JSON mode,
        automatically failing over from primary model to fallback model on error.
        """
        if not self._check_configuration():
            raise LLMGenerationError(
                "Groq API key is not configured for AI generation.",
                details="Set a valid GROQ_API_KEY in environment configuration.",
            )

        errors: List[str] = []
        for model_name in self._candidate_models():
            try:
                chain = self._build_structured_chain(
                    prompt=prompt,
                    output_schema=output_schema,
                    model_name=model_name,
                    temperature=temperature,
                )
                result = await chain.ainvoke(prompt_vars)
                validated = (
                    result
                    if isinstance(result, output_schema)
                    else output_schema.model_validate(result)
                )
                return validated, model_name
            except Exception as exc:
                logger.warning(f"Structured Groq generation failed on model '{model_name}': {exc}")
                errors.append(f"{model_name}: {exc}")

        raise LLMGenerationError(
            "AI question generation failed across primary and fallback Groq models.",
            details=errors,
        )

    def invoke_structured(
        self,
        *,
        prompt: ChatPromptTemplate,
        prompt_vars: Dict[str, Any],
        output_schema: Type[SchemaT],
        temperature: Optional[float] = None,
    ) -> Tuple[SchemaT, str]:
        """
        Synchronous counterpart of `ainvoke_structured` for Celery worker tasks.
        """
        if not self._check_configuration():
            raise LLMGenerationError(
                "Groq API key is not configured for AI generation.",
                details="Set a valid GROQ_API_KEY in environment configuration.",
            )

        errors: List[str] = []
        for model_name in self._candidate_models():
            try:
                chain = self._build_structured_chain(
                    prompt=prompt,
                    output_schema=output_schema,
                    model_name=model_name,
                    temperature=temperature,
                )
                result = chain.invoke(prompt_vars)
                validated = (
                    result
                    if isinstance(result, output_schema)
                    else output_schema.model_validate(result)
                )
                return validated, model_name
            except Exception as exc:
                logger.warning(f"Sync structured Groq generation failed on model '{model_name}': {exc}")
                errors.append(f"{model_name}: {exc}")

        raise LLMGenerationError(
            "AI question generation failed across primary and fallback Groq models.",
            details=errors,
        )

    async def test_connection(self, prompt: str = "Say 'OK' if you can read this message.") -> Dict[str, Any]:
        """
        Executes a lightweight verification call to Groq to test API reachability.
        Automatically tries the fallback model if primary model is unavailable.
        """
        if not self._check_configuration():
            return {
                "success": False,
                "configured": False,
                "latency_ms": None,
                "response": None,
                "message": "Groq API key is not configured or using default mock key.",
            }

        start = time.perf_counter()
        active_model = settings.GROQ_MODEL
        try:
            llm = self.get_llm(model=active_model, temperature=0.0)
            res = await llm.ainvoke([HumanMessage(content=prompt)])
            latency = (time.perf_counter() - start) * 1000

            return {
                "success": True,
                "configured": True,
                "latency_ms": round(latency, 2),
                "model": active_model,
                "response": res.content.strip() if hasattr(res, "content") else str(res),
                "message": f"Groq API is reachable and functional using {active_model}.",
            }
        except Exception as primary_err:
            logger.warning(f"Groq primary model '{active_model}' failed ({primary_err}). Attempting fallback...")
            try:
                fallback_model = settings.GROQ_FALLBACK_MODEL
                llm_fallback = self.get_llm(model=fallback_model, temperature=0.0)
                res = await llm_fallback.ainvoke([HumanMessage(content=prompt)])
                latency = (time.perf_counter() - start) * 1000

                return {
                    "success": True,
                    "configured": True,
                    "latency_ms": round(latency, 2),
                    "model": fallback_model,
                    "response": res.content.strip() if hasattr(res, "content") else str(res),
                    "message": f"Groq primary model failed, but fallback '{fallback_model}' succeeded.",
                }
            except Exception as e:
                latency = (time.perf_counter() - start) * 1000
                logger.error(f"Groq API connection test failed on both models: {e}")
                return {
                    "success": False,
                    "configured": True,
                    "latency_ms": round(latency, 2),
                    "model": active_model,
                    "response": None,
                    "message": f"Connection error: {str(e)}",
                }

    def get_status(self) -> Dict[str, Any]:
        """Returns the current configuration status of Groq service."""
        self._check_configuration()
        return {
            "configured": self.is_configured,
            "primary_model": settings.GROQ_MODEL,
            "fallback_model": settings.GROQ_FALLBACK_MODEL,
            "temperature": settings.GROQ_TEMPERATURE,
            "max_retries": settings.GROQ_MAX_RETRIES,
        }


# Global singleton instance
llm_service = GroqLLMService()
