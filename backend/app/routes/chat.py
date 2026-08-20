"""
chat.py – The main conversation endpoint.
"""
import logging
from fastapi import APIRouter, HTTPException, Request

from backend.app.models import ChatRequest, ChatResponse, Citation
from backend.app.rag.memory import ConversationMemory

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request):
    """Process a user question through the RAG pipeline."""
    session_id = payload.session_id
    user_question = payload.question
    
    pipeline = request.app.state.pipeline
    sessions = request.app.state.sessions
    session_store = request.app.state.session_store
    config = request.app.state.config

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=getattr(
                request.app.state,
                "chat_unavailable_reason",
                "Chat is temporarily unavailable.",
            ),
        )
    
    if session_id not in sessions:
        logger.info("Creating new memory for session %s", session_id)
        sessions[session_id] = ConversationMemory(max_turns=config.max_memory_turns)
        sessions[session_id].restore(
            session_store.get_messages(session_id, limit=config.max_memory_turns * 2)
        )
        
    memory = sessions[session_id]
    
    try:
        result = pipeline.answer_question(user_question, memory)
        session_store.save_turn(session_id, user_question, result["answer"])
        
        citations = [
            Citation(
                source=c["source"],
                section=c.get("section", "-"),
                page_number=c.get("page_number"),
                chunk_number=c.get("chunk_number"),
                score=c.get("score")
            )
            for c in result.get("citations", [])
        ]
        
        return ChatResponse(
            answer=result["answer"],
            status=result["status"],
            risk_level=result["risk_level"],
            standalone_question=result["standalone_question"],
            citations=citations,
            clinical_disclaimer=result["clinical_disclaimer"],
            history_length=result["history_length"],
            evaluation=result["evaluation"],
        )
    except Exception as e:
        logger.exception("Error during chat generation")
        raise HTTPException(status_code=500, detail="Internal server error while processing the question.")
