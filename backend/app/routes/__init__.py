from fastapi import APIRouter
from .health import router as health_router
from .chat import router as chat_router
from .history import router as history_router
from .upload import router as upload_router

api_router = APIRouter()

api_router.include_router(health_router, tags=["health"])
api_router.include_router(chat_router, tags=["chat"])
api_router.include_router(history_router, tags=["history"])
api_router.include_router(upload_router, tags=["upload"])
