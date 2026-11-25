from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import logger
from app.core.middlewares import CorrelationIdMiddleware
from app.services.redis_service import redis_service
from app.services.llm_service import llm_service
from app.api.v1.router import api_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application Lifespan Context Manager.
    Handles startup infrastructure initialization and graceful shutdown.
    """
    logger.info(f"Starting {settings.PROJECT_NAME} in '{settings.ENVIRONMENT}' environment...")

    # Initialize Redis connection pool
    try:
        redis_connected = await redis_service.connect()
        if not redis_connected and settings.REDIS_REQUIRED:
            logger.critical("Failed to connect to Redis and REDIS_REQUIRED is True. Shutting down.")
            raise RuntimeError("Redis connection failure on startup.")
    except Exception as e:
        logger.error(f"Error during Redis startup connection: {e}")
        if settings.REDIS_REQUIRED:
            raise

    # Verify Groq LLM setup
    if llm_service.is_configured:
        logger.info(f"Groq LLM initialized with primary model: '{settings.GROQ_MODEL}'.")
    else:
        logger.warning(
            "Groq LLM is not configured with a valid API key. AI generation endpoints will operate in test/mock mode."
        )

    yield

    # Shutdown: Clean up connections
    logger.info(f"Shutting down {settings.PROJECT_NAME}...")
    await redis_service.disconnect()
    logger.info("Shutdown complete.")


def create_app() -> FastAPI:
    """
    Factory function to instantiate and configure the FastAPI application.
    """
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description=(
            "PlacePrep Secure - Backend Python AI & Worker Service.\n\n"
            "Phase 1: FastAPI Boilerplate, LangChain-Groq LLM integration, Upstash Redis Cache.\n"
            "Phase 2: Multi-Format AI Question Generation (MCQ, Simulation, UI, SQL), "
            "Celery Async Worker Pipeline, Upstash QStash Bridge, and Strict Pydantic Validation."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url=f"{settings.API_V1_STR}/openapi.json",
        lifespan=lifespan,
    )

    # 1. Custom Middlewares (Execution order: outer to inner)
    app.add_middleware(CorrelationIdMiddleware)

    # 2. CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 3. Unified Validation, Domain, HTTP, and Global Exception Handlers
    register_exception_handlers(app)

    # 4. Root & Direct Health Probes for Cloud Infrastructure (Azure / Docker)
    @app.get("/", include_in_schema=False)
    async def root_redirect():
        return RedirectResponse(url="/docs")

    @app.get("/health", tags=["Health"], include_in_schema=True)
    async def root_health():
        """Top-level health check endpoint for cloud load balancers and container orchestrators."""
        from app.api.v1.endpoints.health import check_health
        return await check_health()

    # 5. Include API v1 Router
    app.include_router(api_router, prefix=settings.API_V1_STR)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
