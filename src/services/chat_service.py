"""
Chat service for Knowledge Graph Q&A with hybrid retrieval.

This service provides a chat interface to query the candidate/job knowledge graph
using hybrid retrieval (vector + graph + full-text search).
"""
import logging
import time
import re
from typing import Dict, Any, Tuple
from langchain_neo4j import Neo4jGraph

from src.QA_integration import QA_RAG, get_chat_mode_settings
from src.shared.constants import (
    CHAT_VECTOR_MODE,
    CHAT_GRAPH_MODE,
    CHAT_GLOBAL_VECTOR_FULLTEXT_MODE,
    CHAT_ENTITY_VECTOR_MODE
)

logger = logging.getLogger(__name__)


# Mode mapping for easier frontend integration
# Note: For candidate/job KG without document chunks, use graph mode
MODE_MAP = {
    "vector": CHAT_GRAPH_MODE,  # Fallback to graph mode (no document chunks)
    "graph": CHAT_GRAPH_MODE,  # Direct Cypher queries - best for candidate/job KG
    "hybrid": CHAT_GRAPH_MODE,  # Use graph mode (no document chunks in candidate KG)
    "fulltext": CHAT_GRAPH_MODE,  # Fallback to graph mode
    "entity": CHAT_GRAPH_MODE  # Fallback to graph mode
}


def extract_widget_code(question: str) -> Tuple[str, str]:
    """
    Extract widget code from question if present.

    Args:
        question: User's question potentially containing widget code

    Returns:
        Tuple of (clean_question, widget_code)
    """
    # Check if widget code is present between [WIDGET_CODE] tags
    widget_match = re.search(r'\[WIDGET_CODE\](.*?)\[/WIDGET_CODE\]', question, re.DOTALL)

    if widget_match:
        widget_code = widget_match.group(1).strip()
        clean_question = question.replace(widget_match.group(0), '').strip()
        logger.info(f"Widget code detected ({len(widget_code)} chars)")
        return clean_question, widget_code

    return question, ""


async def chat_with_knowledge_graph(
    graph: Neo4jGraph,
    question: str,
    session_id: str = "default_session",
    model: str = "openai-gpt-4o",
    mode: str = "hybrid",
    document_names: str = "[]"
) -> Dict[str, Any]:
    """
    Chat with the knowledge graph using hybrid retrieval.

    This function uses vector similarity, graph traversal, and full-text search
    to find the most relevant information from the candidate/job knowledge graph.

    Args:
        graph: Neo4j graph connection
        question: User's question
        session_id: Chat session ID for maintaining conversation history
        model: LLM model to use (e.g., "openai-gpt-4o", "openai-gpt-3.5-turbo")
        mode: Retrieval mode ("vector", "graph", "hybrid", "fulltext", "entity")
        document_names: JSON string of document names to filter (default: all documents)

    Returns:
        Dictionary containing answer, sources, context, and metadata

    Example:
        >>> result = await chat_with_knowledge_graph(
        ...     graph=graph,
        ...     question="Give me the best candidates from IIT colleges",
        ...     mode="hybrid"
        ... )
        >>> print(result["answer"])
    """
    start_time = time.time()

    try:
        # Extract widget code if present
        clean_question, widget_code = extract_widget_code(question)

        # Map frontend mode to backend mode constant
        chat_mode = MODE_MAP.get(mode.lower(), CHAT_GLOBAL_VECTOR_FULLTEXT_MODE)

        logger.info(f"Chat request - Mode: {chat_mode}, Question: {clean_question[:100]}...")

        # Call the existing QA_RAG function from QA_integration.py
        # This function handles:
        # 1. Vector similarity search (embedding-based)
        # 2. Graph traversal (Cypher queries)
        # 3. Full-text search (keyword-based)
        # 4. Contextual compression and retrieval
        result = QA_RAG(
            graph=graph,
            model=model,
            question=clean_question,  # Use cleaned question without widget code
            document_names=document_names,
            session_id=session_id,
            mode=chat_mode,
            write_access=False  # Don't persist to Neo4j chat history (use local)
        )

        response_time = time.time() - start_time

        # Extract structured data from graph response if available
        structured_data = result.get("info", {}).get("structured_data", [])

        # Format response
        formatted_response = {
            "session_id": result.get("session_id", session_id),
            "question": clean_question,
            "answer": result.get("message", ""),
            "sources": result.get("info", {}).get("sources", []),
            "context": result.get("info", {}).get("cypher_query") or None,
            "mode": mode,
            "model": result.get("info", {}).get("model", model),
            "total_tokens": result.get("info", {}).get("total_tokens"),
            "response_time": round(response_time, 2),
            "node_details": result.get("info", {}).get("nodedetails", {}),
            "entities": result.get("info", {}).get("entities", {}),
            "widget_code": widget_code if widget_code else None,  # Include widget code in response
            "structured_data": structured_data  # Include raw database results for widget rendering
        }

        logger.info(f"Chat response generated in {response_time:.2f}s")
        return formatted_response

    except Exception as e:
        logger.error(f"Error in chat service: {e}", exc_info=True)
        # Return error response
        return {
            "session_id": session_id,
            "question": question,
            "answer": f"I encountered an error while processing your question: {str(e)}",
            "sources": [],
            "context": None,
            "mode": mode,
            "model": model,
            "total_tokens": 0,
            "response_time": time.time() - start_time,
            "error": str(e)
        }


async def clear_chat_session(
    graph: Neo4jGraph,
    session_id: str
) -> Dict[str, Any]:
    """
    Clear chat history for a session.

    Args:
        graph: Neo4j graph connection
        session_id: Session ID to clear

    Returns:
        Dictionary with success status and message
    """
    try:
        from src.QA_integration import clear_chat_history

        result = clear_chat_history(graph, session_id, local=True)

        return {
            "session_id": session_id,
            "message": result.get("message", "Chat history cleared successfully"),
            "success": True
        }

    except Exception as e:
        logger.error(f"Error clearing chat history: {e}", exc_info=True)
        return {
            "session_id": session_id,
            "message": f"Failed to clear chat history: {str(e)}",
            "success": False
        }
