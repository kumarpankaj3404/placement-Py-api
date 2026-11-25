from fastapi import APIRouter
from app.api.v1.endpoints import generation, health, system, workers

api_router = APIRouter()

# Health endpoints
api_router.include_router(health.router, tags=["Health"])

# System endpoints
api_router.include_router(system.router)

# Phase 2: Multi-Format AI Question Generation endpoints
api_router.include_router(generation.router)

# Phase 2: Celery Workers & Upstash QStash Bridge endpoints
api_router.include_router(workers.router)
