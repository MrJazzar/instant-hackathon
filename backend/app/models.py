"""
models.py – Pydantic request / response schemas.
"""
from typing import Any
from pydantic import BaseModel, Field


# ── Request ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    session_id: str = Field(..., min_length=1, max_length=128)


# ── Response ──────────────────────────────────────────────────────────────────

class Citation(BaseModel):
    source: str
    section: str = "-"
    page_number: int | None = None
    chunk_number: int | None = None
    score: float | None = None


class EvaluationMetrics(BaseModel):
    k: int
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    f1_at_k: float | None = None
    mrr: float | None = None
    ndcg_at_k: float | None = None
    top_confidence: float = 0.0
    mean_confidence: float = 0.0
    lowest_confidence: float = 0.0
    confidence_spread: float = 0.0
    evaluated_chunks: int
    relevance_threshold: float
    ground_truth_available: bool = False
    metric_source: str = "confidence_threshold"


class ChatResponse(BaseModel):
    answer: str
    status: str                         # answered | refused | insufficient_evidence | ...
    risk_level: str                     # normal | unsafe | out_of_scope | ambiguous
    standalone_question: str
    citations: list[Citation] = []
    clinical_disclaimer: str
    history_length: int
    evaluation: EvaluationMetrics


class HistoryMessage(BaseModel):
    role: str                           # user | assistant
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    turns: list[HistoryMessage]


class SessionSummary(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class SessionListResponse(BaseModel):
    sessions: list[SessionSummary]


class HealthResponse(BaseModel):
    status: str
    model: str
    chunks_indexed: int
    sessions_active: int
