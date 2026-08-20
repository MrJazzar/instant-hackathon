"""
config.py – Application settings loaded from environment / .env file.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Gemini ───────────────────────────────────────────────────
    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    hf_token: str = ""
    llm_model_name: str = "gemini-3.6-flash"
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Chunking ──────────────────────────────────────────────────
    chunk_size: int = 250
    chunk_overlap: int = 50

    # ── Retrieval ─────────────────────────────────────────────────
    retrieval_k: int = 3
    n_candidates: int = 10
    retrieval_score_threshold: float = 0.55
    unsupported_claim_threshold: float = 0.35

    # ── Memory ────────────────────────────────────────────────────
    max_memory_turns: int = 6

    # ── Paths ─────────────────────────────────────────────────────
    data_dir: Path = Path(__file__).parent.parent / "data"
    vectorstore_dir: Path = Path(__file__).parent.parent / "data" / ".chroma"
    sessions_database_path: Path = Path(__file__).parent.parent / "data" / "sessions.db"

    # ── Server ────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()
