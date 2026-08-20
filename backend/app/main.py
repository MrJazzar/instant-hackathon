"""
main.py – FastAPI application entry point.
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import get_settings
from backend.app.routes import api_router
from backend.app.rag.loader import load_pdfs
from backend.app.rag.chunker import build_chunks
from backend.app.rag.bootstrap import build_runtime_pipeline
from backend.app.session_store import SessionStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup event: build the RAG pipeline."""
    settings = get_settings()
    app.state.session_store = SessionStore(settings.sessions_database_path)
    logger.info("Starting up Glaucoma RAG backend...")

    if not settings.gemini_api_key:
        logger.warning("GEMINI_API_KEY is not set. Chat generation will fail.")

    # 1. Load and chunk documents
    documents = load_pdfs(settings.data_dir)
    app.state.docs_loaded = len(documents)
    
    chunks = build_chunks(documents, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    app.state.chunks_indexed = len(chunks)

    app.state.sessions = {}
    app.state.config = settings

    if not settings.gemini_api_key or not chunks:
        app.state.pipeline = None
        if not settings.gemini_api_key:
            app.state.chat_unavailable_reason = "Chat is unavailable because GEMINI_API_KEY is not configured."
        else:
            app.state.chat_unavailable_reason = "Chat is unavailable because no PDF documents are indexed. Upload a PDF first."
        logger.warning(app.state.chat_unavailable_reason)
        yield
        logger.info("Shutting down...")
        return

    app.state.pipeline = build_runtime_pipeline(settings, chunks)
    
    logger.info("Glaucoma RAG backend is ready.")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="Glaucoma RAG API",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")

# Serve frontend static files at root, independent of the current working directory.
frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
