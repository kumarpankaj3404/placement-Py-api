from typing import Any, Dict, List, Optional
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config import settings
from app.core.logging import get_correlation_id, logger


class PlacePrepError(Exception):
    """Base domain exception for PlacePrep Secure AI Service."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        error_code: str = "BAD_REQUEST",
        details: Optional[Any] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details


class AuthenticationError(PlacePrepError):
    """Raised when internal service authentication fails."""

    def __init__(self, message: str = "Unauthorized service request.", details: Optional[Any] = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="UNAUTHORIZED",
            details=details,
        )


class SignatureVerificationError(PlacePrepError):
    """Raised when Upstash QStash webhook signature verification fails."""

    def __init__(self, message: str = "Invalid or missing webhook signature.", details: Optional[Any] = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="INVALID_SIGNATURE",
            details=details,
        )


class ServiceMisconfiguredError(PlacePrepError):
    """Raised when required production security or cloud credentials are missing."""

    def __init__(self, message: str = "Service configuration incomplete.", details: Optional[Any] = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="SERVICE_MISCONFIGURED",
            details=details,
        )


class LLMGenerationError(PlacePrepError):
    """Raised when both primary and fallback Groq models fail to produce valid output."""

    def __init__(self, message: str = "AI generation failed.", details: Optional[Any] = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            error_code="LLM_GENERATION_FAILED",
            details=details,
        )


class ExternalServiceError(PlacePrepError):
    """Raised when a required external dependency (Redis/Queue) is unavailable."""

    def __init__(self, message: str = "External service unavailable.", details: Optional[Any] = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="EXTERNAL_SERVICE_UNAVAILABLE",
            details=details,
        )


def _build_error_body(
    *,
    error: str,
    code: str,
    detail: Any,
    path: str,
) -> Dict[str, Any]:
    return {
        "error": error,
        "code": code,
        "detail": detail,
        "correlation_id": get_correlation_id(),
        "path": path,
    }


def _sanitize_validation_errors(errors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sanitized: List[Dict[str, Any]] = []
    for err in errors:
        entry: Dict[str, Any] = {
            "loc": [str(part) for part in err.get("loc", ())],
            "msg": str(err.get("msg", "Invalid value")),
            "type": str(err.get("type", "value_error")),
        }
        sanitized.append(entry)
    return sanitized


def register_exception_handlers(app: FastAPI) -> None:
    """Registers uniform production error handlers for validation, domain, HTTP, and unhandled errors."""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        cleaned_errors = _sanitize_validation_errors(list(exc.errors()))
        logger.warning(
            f"Validation failed on {request.method} {request.url.path}: {len(cleaned_errors)} error(s)"
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_build_error_body(
                error="Unprocessable Entity",
                code="VALIDATION_ERROR",
                detail=cleaned_errors,
                path=request.url.path,
            ),
        )

    @app.exception_handler(PlacePrepError)
    async def domain_exception_handler(request: Request, exc: PlacePrepError) -> JSONResponse:
        logger.warning(
            f"Domain error [{exc.error_code}] on {request.method} {request.url.path}: {exc.message}"
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_error_body(
                error=exc.message,
                code=exc.error_code,
                detail=exc.details if exc.details is not None else exc.message,
                path=request.url.path,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_error_body(
                error=str(exc.detail),
                code=f"HTTP_{exc.status_code}",
                detail=exc.detail,
                path=request.url.path,
            ),
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(f"Unhandled error processing {request.method} {request.url.path}: {exc}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_build_error_body(
                error="Internal Server Error",
                code="INTERNAL_SERVER_ERROR",
                detail=str(exc) if settings.DEBUG else "An unexpected error occurred.",
                path=request.url.path,
            ),
        )
