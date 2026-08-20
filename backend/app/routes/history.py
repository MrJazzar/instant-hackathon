"""
history.py – Manage session histories.
"""
from fastapi import APIRouter, HTTPException, Request
from backend.app.models import HistoryResponse, HistoryMessage, SessionListResponse, SessionSummary

router = APIRouter()


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(request: Request):
    """List persisted sessions, newest first."""
    sessions = [SessionSummary(**item) for item in request.app.state.session_store.list_sessions()]
    return SessionListResponse(sessions=sessions)


@router.get("/history", response_model=SessionListResponse)
async def list_history(request: Request):
    """List persisted sessions, newest first."""
    return await list_sessions(request)


@router.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str, request: Request):
    """Get the conversation history for a given session ID."""
    sessions = request.app.state.sessions
    session_store = request.app.state.session_store
    
    if session_id not in sessions:
        stored_messages = session_store.get_messages(session_id)
        if stored_messages:
            return HistoryResponse(
                session_id=session_id,
                turns=[HistoryMessage(**message) for message in stored_messages],
            )
        return HistoryResponse(session_id=session_id, turns=[])
        
    memory = sessions[session_id]
    turns = [HistoryMessage(role=msg["role"], content=msg["content"]) for msg in memory.get_history()]
    
    return HistoryResponse(session_id=session_id, turns=turns)


@router.delete("/history/{session_id}")
async def delete_history(session_id: str, request: Request):
    """Clear the conversation history for a given session ID."""
    sessions = request.app.state.sessions
    session_store = request.app.state.session_store
    
    sessions.pop(session_id, None)
    session_store.delete_session(session_id)
        
    return {"status": "success", "message": f"Session {session_id} deleted."}


