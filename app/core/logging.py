import logging
import sys
from contextvars import ContextVar
from typing import Optional

# Context variable for distributed tracing / correlation IDs across services
correlation_id_ctx: ContextVar[Optional[str]] = ContextVar("correlation_id", default=None)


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
