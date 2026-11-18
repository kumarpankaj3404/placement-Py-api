from fastapi import APIRouter
from app.api.v1.endpoints import health, system

api_router = APIRouter()

# Health endpoints
api_router.include_router(health.router, tags=["Health"])

# System endpoints
api_router.include_router(system.router)
