"""
Schemas for chat/Q&A endpoints.
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any


class ChatRequest(BaseModel):
    """Request schema for chat endpoint."""

    question: str = Field(..., description="User's question about candidates/jobs")
    session_id: str = Field(default="default_session", description="Session ID for chat history")
    model: str = Field(default="openai-gpt-4o", description="LLM model to use")
    mode: str = Field(default="hybrid", description="Chat mode: 'vector', 'graph', 'hybrid', 'fulltext'")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of documents to retrieve")

    class Config:
        json_schema_extra = {
            "example": {
                "question": "Give me the best candidates from IIT colleges",
                "session_id": "user_123_session",
                "model": "openai-gpt-4o",
                "mode": "hybrid",
                "top_k": 5
            }
        }


class ChatResponse(BaseModel):
    """Response schema for chat endpoint."""

    session_id: str
    question: str
    answer: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    context: Optional[str] = None
    mode: str
    model: str
    total_tokens: Optional[int] = None
    response_time: Optional[float] = None
    widget_code: Optional[str] = None
    node_details: Optional[Dict[str, Any]] = None
    entities: Optional[Dict[str, Any]] = None
    structured_data: Optional[List[Dict[str, Any]]] = Field(default_factory=list)

    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "user_123_session",
                "question": "Give me the best candidates from IIT colleges",
                "answer": "Here are the top candidates from IIT colleges: 1. John Doe (IIT Delhi) - Senior Software Engineer with 8 years...",
                "sources": [],
                "context": "Retrieved from knowledge graph",
                "mode": "hybrid",
                "model": "openai-gpt-4o",
                "total_tokens": 1250,
                "response_time": 2.34,
                "widget_code": None
            }
        }


class ClearChatHistoryRequest(BaseModel):
    """Request schema for clearing chat history."""

    session_id: str = Field(..., description="Session ID to clear history for")


class ClearChatHistoryResponse(BaseModel):
    """Response schema for clearing chat history."""

    session_id: str
    message: str
    success: bool
