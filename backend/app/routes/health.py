"""
health.py – Healthcheck endpoint.
"""
from fastapi import APIRouter, Request
from backend.app.models import HealthResponse

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """Return API health status."""
    state = request.app.state
    return HealthResponse(
        status="ok",
        model="Qwen2.5-3B-Instruct",
        chunks_indexed=getattr(state, "chunks_indexed", 0),
        sessions_active=len(getattr(state, "sessions", {})),
    )
