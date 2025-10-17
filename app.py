"""
FastAPI application for Job Recommendation System using Knowledge Graph.
"""
import os
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List, Optional
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
import tempfile
import shutil

from src.services import job_service
from src.services import candidate_service
from src.services import recommendation_service
from src.services import bulk_ingestion_service
from src.services import job_matching_service
from src.schemas.job_schema import JobResponse, JobListResponse
from src.schemas.candidate_schema import CandidateResponse, CandidateListResponse
from src.schemas.recommendation_schema import (
    JobRecommendationResponse,
    CandidateRecommendationResponse,
    RecommendationRequest,
    RecommendationStats
)
from src.schemas.bulk_ingestion_schema import (
    BulkCandidateIngestionRequest,
    BulkCandidateIngestionResponse
)
from src.schemas.job_matching_schema import JobDescriptionTextRequest
from src.schemas.prompt_schema import (
    PromptConfig,
    PromptUpdate,
    PromptListResponse,
    PromptResponse
)
from src.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    ClearChatHistoryRequest,
    ClearChatHistoryResponse
)
from src.services.prompt_service import get_prompt_manager
from src.services import chat_service

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Job Recommendation System API",
    description="Knowledge Graph-based job matching and recommendation system",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependency: Get Neo4j graph connection
def get_graph():
    """Get Neo4j graph connection."""
    uri = os.getenv('NEO4J_URI')
    username = os.getenv('NEO4J_USERNAME')
    password = os.getenv('NEO4J_PASSWORD')
    database = os.getenv('NEO4J_DATABASE', 'neo4j')

    if not all([uri, username, password]):
        raise HTTPException(
            status_code=500,
            detail="Neo4j credentials not configured properly"
        )

    graph = None
    try:
        graph = Neo4jGraph(
            url=uri,
            username=username,
            password=password,
            database=database
        )
        yield graph
    finally:
        if graph is not None and hasattr(graph, '_driver') and graph._driver:
            graph._driver.close()


# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "job-recommendation-api"}


# ===========================
# JOB ENDPOINTS
# ===========================

@app.post("/api/v1/jobs/upload", response_model=dict)
async def upload_job_description(
    file: UploadFile = File(...),
    model: str = Query(default="openai-gpt-4o"),
    graph: Neo4jGraph = Depends(get_graph)
):
    """
    Upload a job description file (PDF/text) and extract job information.

    Args:
        file: Job description file
        model: LLM model to use for extraction

    Returns:
        Job details including extracted information
    """
    try:
        # Validate file type
        if not file.filename.endswith(('.pdf', '.txt', '.docx')):
            raise HTTPException(
                status_code=400,
                detail="Only PDF, TXT, and DOCX files are supported"
            )

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name

        try:
            # Process the job description
            result = await job_service.process_job_description(
                file_path=temp_path,
                file_name=file.filename,
                graph=graph,
                model=model
            )

            return {
                "success": True,
                "message": "Job description processed successfully",
                "data": result
            }

        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)

    except Exception as e:
        logger.error(f"Error uploading job: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/jobs", response_model=JobListResponse)
async def list_jobs(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=1000),
    graph: Neo4jGraph = Depends(get_graph)
):
    """
    Get list of all jobs.

    Args:
        skip: Number of jobs to skip (pagination)
        limit: Maximum number of jobs to return

    Returns:
        List of jobs with pagination info
    """
    try:
        jobs = job_service.get_all_jobs(graph, skip=skip, limit=limit)
        total = job_service.count_jobs(graph)

        # Transform to response format
        job_responses = [
            JobResponse(
                id=job["id"],
                title=job["title"],
                company=job["company"],
                location=job["location"],
                experience_required=job["experienceRequired"],
                salary=job.get("salary"),
                job_type=job.get("jobType", "Full-time"),
                description=job["description"],
                status=job["status"],
                created_at=job["createdAt"],
                updated_at=job.get("updatedAt"),
                skills=job.get("skills", []),
                node_count=job.get("nodeCount", 0),
                relationship_count=job.get("relationshipCount", 0)
            )
            for job in jobs
        ]

        return JobListResponse(
            jobs=job_responses,
            total=total,
            page=skip // limit + 1,
            page_size=limit
        )

    except Exception as e:
        logger.error(f"Error listing jobs: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
async def get_job(
    job_id: str,
    graph: Neo4jGraph = Depends(get_graph)
):
    """Get job details by ID."""
    try:
        job = job_service.get_job_by_id(graph, job_id)

        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

        return JobResponse(
            id=job["id"],
            title=job["title"],
            company=job["company"],
            location=job["location"],
            experience_required=job["experienceRequired"],
            salary=job.get("salary"),
            job_type=job.get("jobType", "Full-time"),
            description=job["description"],
            status=job["status"],
            created_at=job["createdAt"],
            updated_at=job.get("updatedAt"),
            skills=job.get("skills", []),
            node_count=job.get("nodeCount", 0),
            relationship_count=job.get("relationshipCount", 0)
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/v1/jobs/{job_id}")
async def delete_job(
    job_id: str,
    graph: Neo4jGraph = Depends(get_graph)
):
    """Delete a job by ID."""
    try:
        job_service.delete_job(graph, job_id)
        return {"success": True, "message": f"Job {job_id} deleted successfully"}

    except Exception as e:
        logger.error(f"Error deleting job: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ===========================
# CANDIDATE ENDPOINTS
# ===========================

@app.post("/api/v1/candidates/upload", response_model=dict)
async def upload_resume(
    file: UploadFile = File(...),
    model: str = Query(default="openai-gpt-4o"),
    graph: Neo4jGraph = Depends(get_graph)
):
    """
    Upload a resume file (PDF/text) and extract candidate information.

    Args:
        file: Resume file
        model: LLM model to use for extraction

    Returns:
        Candidate details including extracted information
    """
    try:
        if not file.filename.endswith(('.pdf', '.txt', '.docx')):
            raise HTTPException(
                status_code=400,
                detail="Only PDF, TXT, and DOCX files are supported"
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name

        try:
            result = await candidate_service.process_resume(
                file_path=temp_path,
                file_name=file.filename,
                graph=graph,
                model=model
            )

            return {
                "success": True,
                "message": "Resume processed successfully",
                "data": result
            }

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    except Exception as e:
        logger.error(f"Error uploading resume: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/candidates", response_model=CandidateListResponse)
async def list_candidates(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=1000),
    graph: Neo4jGraph = Depends(get_graph)
):
    """Get list of all candidates."""
    try:
        candidates = candidate_service.get_all_candidates(graph, skip=skip, limit=limit)
        total = candidate_service.count_candidates(graph)

        candidate_responses = [
            CandidateResponse(
                id=c["id"],
                name=c["name"],
                email=c.get("email"),
                phone=c.get("phone"),
                location=c["location"],
                current_role=c.get("currentRole"),
                total_experience=c["totalExperience"],
                status=c["status"],
                created_at=c["createdAt"],
                updated_at=c.get("updatedAt"),
                skills=c.get("skills", []),
                node_count=c.get("nodeCount", 0),
                relationship_count=c.get("relationshipCount", 0)
            )
            for c in candidates
        ]

        return CandidateListResponse(
            candidates=candidate_responses,
            total=total,
            page=skip // limit + 1,
            page_size=limit
        )

    except Exception as e:
        logger.error(f"Error listing candidates: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/candidates/{candidate_id}", response_model=CandidateResponse)
async def get_candidate(
    candidate_id: str,
    graph: Neo4jGraph = Depends(get_graph)
):
    """Get candidate details by ID."""
    try:
        candidate = candidate_service.get_candidate_by_id(graph, candidate_id)

        if not candidate:
            raise HTTPException(status_code=404, detail=f"Candidate not found: {candidate_id}")

        return CandidateResponse(
            id=candidate["id"],
            name=candidate["name"],
            email=candidate.get("email"),
            phone=candidate.get("phone"),
            location=candidate["location"],
            current_role=candidate.get("currentRole"),
            total_experience=candidate["totalExperience"],
            summary=candidate.get("summary"),
            status=candidate["status"],
            created_at=candidate["createdAt"],
            updated_at=candidate.get("updatedAt"),
            skills=candidate.get("skills", []),
            experience=candidate.get("experience", []),
            education=candidate.get("education", []),
            node_count=candidate.get("nodeCount", 0),
            relationship_count=candidate.get("relationshipCount", 0)
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting candidate: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ===========================
# RECOMMENDATION ENDPOINTS
# ===========================

@app.get("/api/v1/recommendations/jobs/{candidate_id}", response_model=JobRecommendationResponse)
async def get_job_recommendations(
    candidate_id: str,
    top_k: int = Query(default=10, ge=1, le=100),
    min_score: float = Query(default=0.3, ge=0.0, le=1.0),
    graph: Neo4jGraph = Depends(get_graph)
):
    """
    Get job recommendations for a candidate.

    Args:
        candidate_id: Candidate ID
        top_k: Number of recommendations to return
        min_score: Minimum match score threshold

    Returns:
        List of recommended jobs with match scores
    """
    try:
        recommendations = recommendation_service.get_job_recommendations_for_candidate(
            graph=graph,
            candidate_id=candidate_id,
            top_k=top_k,
            min_score=min_score
        )

        return recommendations

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting recommendations: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/recommendations/candidates/{job_id}", response_model=CandidateRecommendationResponse)
async def get_candidate_recommendations(
    job_id: str,
    top_k: int = Query(default=10, ge=1, le=100),
    min_score: float = Query(default=0.3, ge=0.0, le=1.0),
    graph: Neo4jGraph = Depends(get_graph)
):
    """
    Get candidate recommendations for a job (for recruiters).

    Args:
        job_id: Job ID
        top_k: Number of recommendations to return
        min_score: Minimum match score threshold

    Returns:
        List of recommended candidates with match scores
    """
    try:
        recommendations = recommendation_service.get_candidate_recommendations_for_job(
            graph=graph,
            job_id=job_id,
            top_k=top_k,
            min_score=min_score
        )

        return recommendations

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting recommendations: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/recommendations/stats", response_model=RecommendationStats)
async def get_recommendation_stats(
    graph: Neo4jGraph = Depends(get_graph)
):
    """Get overall recommendation system statistics."""
    try:
        stats = recommendation_service.get_recommendation_statistics(graph)
        return stats

    except Exception as e:
        logger.error(f"Error getting stats: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/recommendations/candidates-by-jd-text", response_model=CandidateRecommendationResponse)
async def get_candidates_for_jd_text(
    request: JobDescriptionTextRequest,
    graph: Neo4jGraph = Depends(get_graph)
):
    """
    Find matching candidates for a job description text without saving it.

    This endpoint extracts requirements from the JD text using LLM and
    finds the best matching candidates from the database.

    Args:
        request: Job description text and matching parameters
        graph: Neo4j graph connection

    Returns:
        List of matching candidates with scores

    Example request body:
    {
        "job_description_text": "We are looking for a Senior Python Developer with 5+ years...",
        "model": "openai-gpt-4o",
        "top_k": 10,
        "min_score": 0.3
    }
    """
    try:
        logger.info("Finding candidates for JD text")

        result = await job_matching_service.find_candidates_for_jd_text(
            graph=graph,
            jd_text=request.job_description_text,
            model=request.model,
            top_k=request.top_k,
            min_score=request.min_score,
            include_location_score=request.include_location_score
        )

        return result

    except Exception as e:
        logger.error(f"Error finding candidates for JD text: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ===========================
# BULK INGESTION ENDPOINTS
# ===========================

@app.post("/api/v1/candidates/bulk-ingest", response_model=BulkCandidateIngestionResponse)
async def bulk_ingest_candidates_from_s3(
    request: BulkCandidateIngestionRequest,
    graph: Neo4jGraph = Depends(get_graph)
):
    """
    Bulk ingest candidates from S3 resume URLs.

    This endpoint processes multiple candidate resumes from S3 URLs,
    extracts information using LLM, and creates candidate nodes in Neo4j.

    Args:
        request: Bulk ingestion request with list of S3 resume URLs
        graph: Neo4j graph connection

    Returns:
        Processing results for each candidate

    Example request body:
    {
        "candidates": [
            {
                "candidate_id": "6864ffd1b2aa170013a89d72",
                "resume_link": "https://unberry-ats-prod.s3.ap-south-1.amazonaws.com/candidate/unberry/resumes/resume.pdf"
            }
        ],
        "model": "openai-gpt-4o"
    }
    """
    try:
        logger.info(f"Bulk ingestion request for {len(request.candidates)} candidates")

        result = await bulk_ingestion_service.bulk_ingest_candidates(
            candidates=request.candidates,
            graph=graph,
            model=request.model
        )

        return BulkCandidateIngestionResponse(**result)

    except Exception as e:
        logger.error(f"Error in bulk ingestion: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ===========================
# PROMPT MANAGEMENT ENDPOINTS
# ===========================

@app.get("/api/v1/prompts", response_model=PromptListResponse)
async def list_prompts():
    """
    List all available prompts in the system.

    Returns:
        Dictionary of all prompts with their configurations
    """
    try:
        prompt_manager = get_prompt_manager()
        prompts = prompt_manager.list_prompts()

        return PromptListResponse(
            prompts=prompts,
            total=len(prompts)
        )

    except Exception as e:
        logger.error(f"Error listing prompts: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/prompts/{prompt_name}", response_model=PromptResponse)
async def get_prompt(prompt_name: str):
    """
    Get a specific prompt by name.

    Args:
        prompt_name: Name of the prompt to retrieve

    Returns:
        Prompt configuration
    """
    try:
        prompt_manager = get_prompt_manager()
        prompt_config = prompt_manager.get_prompt_config(prompt_name)

        return PromptResponse(
            success=True,
            message=f"Prompt '{prompt_name}' retrieved successfully",
            data=prompt_config
        )

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting prompt: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/api/v1/prompts/{prompt_name}", response_model=PromptResponse)
async def update_prompt(prompt_name: str, prompt_update: PromptUpdate):
    """
    Update a prompt's text.

    Args:
        prompt_name: Name of the prompt to update
        prompt_update: New prompt text

    Returns:
        Updated prompt configuration
    """
    try:
        prompt_manager = get_prompt_manager()
        updated_prompt = prompt_manager.update_prompt(
            prompt_name,
            prompt_update.prompt_text
        )

        return PromptResponse(
            success=True,
            message=f"Prompt '{prompt_name}' updated successfully",
            data=updated_prompt
        )

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error updating prompt: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/prompts/{prompt_name}/reset", response_model=PromptResponse)
async def reset_prompt(prompt_name: str):
    """
    Reset a prompt to its default value.

    Args:
        prompt_name: Name of the prompt to reset

    Returns:
        Reset prompt configuration
    """
    try:
        prompt_manager = get_prompt_manager()
        reset_prompt_config = prompt_manager.reset_prompt(prompt_name)

        return PromptResponse(
            success=True,
            message=f"Prompt '{prompt_name}' reset to default",
            data=reset_prompt_config
        )

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error resetting prompt: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/prompts/reset-all")
async def reset_all_prompts():
    """
    Reset all prompts to their default values.

    Returns:
        Success message
    """
    try:
        prompt_manager = get_prompt_manager()
        prompt_manager.reset_all_prompts()

        return {
            "success": True,
            "message": "All prompts reset to defaults"
        }

    except Exception as e:
        logger.error(f"Error resetting all prompts: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ===========================
# CHAT / Q&A ENDPOINTS
# ===========================

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_with_kg(
    request: ChatRequest,
    graph: Neo4jGraph = Depends(get_graph)
):
    """
    Chat with the Knowledge Graph using hybrid retrieval.

    This endpoint uses a combination of:
    - Vector similarity search (semantic)
    - Graph traversal (relationships)
    - Full-text search (keywords)

    to answer questions about candidates and jobs in the knowledge graph.

    Args:
        request: Chat request with question and parameters
        graph: Neo4j graph connection

    Returns:
        Chat response with answer, sources, and metadata

    Example request body:
    {
        "question": "Give me the best candidates from IIT colleges",
        "session_id": "user_123",
        "model": "openai-gpt-4o",
        "mode": "hybrid",
        "top_k": 5
    }

    Supported modes:
    - "hybrid": Vector + Full-text + Graph (recommended for best results)
    - "vector": Semantic similarity search only
    - "graph": Graph traversal with Cypher queries
    - "fulltext": Keyword-based search
    - "entity": Entity-focused retrieval
    """
    try:
        logger.info(f"Chat request - Question: {request.question[:100]}...")

        result = await chat_service.chat_with_knowledge_graph(
            graph=graph,
            question=request.question,
            session_id=request.session_id,
            model=request.model,
            mode=request.mode,
            document_names="[]"  # All documents
        )

        return ChatResponse(**result)

    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/chat/clear-history", response_model=ClearChatHistoryResponse)
async def clear_chat_history_endpoint(
    request: ClearChatHistoryRequest,
    graph: Neo4jGraph = Depends(get_graph)
):
    """
    Clear chat history for a session.

    Args:
        request: Request with session_id
        graph: Neo4j graph connection

    Returns:
        Success status and message
    """
    try:
        result = await chat_service.clear_chat_session(
            graph=graph,
            session_id=request.session_id
        )

        return ClearChatHistoryResponse(**result)

    except Exception as e:
        logger.error(f"Error clearing chat history: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ===========================
# CACHE MANAGEMENT ENDPOINTS
# ===========================

@app.post("/api/v1/cache/clear")
async def clear_caches():
    """
    Clear all in-memory caches (JD extraction cache, etc.).

    Useful when you want fresh LLM responses without cached results.

    Returns:
        Success message with number of items cleared
    """
    try:
        from src.services import job_matching_service

        cache_size = len(job_matching_service._jd_extraction_cache)
        job_matching_service._jd_extraction_cache.clear()

        logger.info(f"Cleared {cache_size} cached JD extractions")

        return {
            "success": True,
            "message": f"Cleared {cache_size} cached items",
            "cleared": {
                "jd_extraction_cache": cache_size
            }
        }

    except Exception as e:
        logger.error(f"Error clearing caches: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
