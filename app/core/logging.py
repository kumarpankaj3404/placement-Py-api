import logging
import sys
import uuid
from contextvars import ContextVar, Token
from typing import Optional

# Context variable for distributed tracing / correlation IDs across services
correlation_id_ctx: ContextVar[Optional[str]] = ContextVar("correlation_id", default=None)


def get_correlation_id() -> str:
    """Returns the active correlation ID or 'N/A' if unset."""
    return correlation_id_ctx.get() or "N/A"


def set_correlation_id(correlation_id: Optional[str] = None) -> Token[Optional[str]]:
    """Binds a correlation ID (generating one if absent) to the current execution context."""
    cid = (correlation_id or "").strip() or str(uuid.uuid4())
    return correlation_id_ctx.set(cid)


def reset_correlation_id(token: Token[Optional[str]]) -> None:
    """Resets the correlation ID context variable using its token."""
    correlation_id_ctx.reset(token)


class CorrelationIdFilter(logging.Filter):
    """
    Log filter that injects correlation_id into all logging records.
    """
    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = correlation_id_ctx.get() or "N/A"
        return True


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """
    Configures structured logging for production readiness.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    log_format = (
        "[%(asctime)s] [%(levelname)s] [cid:%(correlation_id)s] "
        "[%(name)s:%(funcName)s:%(lineno)d] - %(message)s"
    )

    formatter = logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(CorrelationIdFilter())

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    root_logger.addHandler(handler)

    # Set external libraries to warning to keep logs clean
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    logger = logging.getLogger("placeprep-py-api")
    logger.setLevel(level)
    return logger


logger = setup_logging()
