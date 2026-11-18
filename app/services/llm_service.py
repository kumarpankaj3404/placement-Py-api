import time
from typing import Optional, Dict, Any
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from app.core.config import settings
from app.core.logging import logger


class GroqLLMService:
    """
    Production-grade LangChain-Groq wrapper service.
    Provides managed ChatGroq instances, fallback handling, and status verification.
    """

    def __init__(self) -> None:
        self._primary_model: Optional[ChatGroq] = None
        self._fallback_model: Optional[ChatGroq] = None
        self.is_configured: bool = False
        self._check_configuration()

    def _check_configuration(self) -> bool:
        """
        Validates whether a valid Groq API key is present in settings.
        """
        key = settings.GROQ_API_KEY
        if key and not key.startswith("mock-") and not key.startswith("gsk_your"):
            self.is_configured = True
            return True
        self.is_configured = False
        return False

    def get_llm(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_retries: Optional[int] = None,
        streaming: bool = False,
    ) -> ChatGroq:
        """
        Returns a configured ChatGroq instance.
        """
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
            streaming=streaming,
        )

    def get_fallback_llm(self) -> ChatGroq:
        """
        Returns the lighter/faster fallback model (e.g. llama-3.1-8b-instant).
        """
        return self.get_llm(
            model=settings.GROQ_FALLBACK_MODEL,
            temperature=settings.GROQ_TEMPERATURE,
        )

    async def test_connection(self, prompt: str = "Say 'OK' if you can read this message.") -> Dict[str, Any]:
        """
        Executes a lightweight verification call to Groq to test API reachability.
        Automatically tries the fallback model if primary model is unavailable.
        """
        if not self.is_configured:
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
        """
        Returns the current configuration status of Groq service.
        """
        return {
            "configured": self.is_configured,
            "primary_model": settings.GROQ_MODEL,
            "fallback_model": settings.GROQ_FALLBACK_MODEL,
            "temperature": settings.GROQ_TEMPERATURE,
            "max_retries": settings.GROQ_MAX_RETRIES,
        }


# Global singleton instance
llm_service = GroqLLMService()
