import time
import uuid
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.core.logging import correlation_id_ctx, logger


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """
    Middleware to propagate or generate X-Correlation-ID for distributed tracing,
    and measure request duration (X-Process-Time).
    """
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Check if incoming request already has a correlation ID (e.g. forwarded by Node.js or Gateway)
        correlation_id = request.headers.get("x-correlation-id") or str(uuid.uuid4())
        token = correlation_id_ctx.set(correlation_id)

        start_time = time.perf_counter()

        try:
            response = await call_next(request)
            process_time = time.perf_counter() - start_time
            response.headers["x-process-time"] = f"{process_time:.4f}s"
            response.headers["x-correlation-id"] = correlation_id

            logger.info(
                f"{request.method} {request.url.path} completed with status {response.status_code} in {process_time:.4f}s"
            )
            return response
        except Exception as exc:
            process_time = time.perf_counter() - start_time
            logger.exception(
                f"Unhandled exception during {request.method} {request.url.path} after {process_time:.4f}s: {exc}"
            )
            raise
        finally:
            correlation_id_ctx.reset(token)
