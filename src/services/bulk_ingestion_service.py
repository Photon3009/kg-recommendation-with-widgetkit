"""
Service for bulk candidate ingestion from S3 URLs.
"""
import logging
import asyncio
from datetime import datetime
from typing import List, Dict
from langchain_neo4j import Neo4jGraph

from src.services.candidate_service import process_resume
from src.shared.s3_utils import download_file_from_s3_url, cleanup_temp_file
from src.schemas.bulk_ingestion_schema import (
    CandidateS3Record,
    CandidateIngestionResult
)

logging.basicConfig(level=logging.INFO)


async def process_single_candidate(
    candidate_record: CandidateS3Record,
    graph: Neo4jGraph,
    model: str
) -> CandidateIngestionResult:
    """
    Process a single candidate from S3 URL.

    Args:
        candidate_record: Candidate record with S3 resume link
        graph: Neo4j graph connection
        model: LLM model to use

    Returns:
        CandidateIngestionResult with processing status
    """
    temp_file_path = None
    try:
        logging.info(f"Processing candidate: {candidate_record.candidate_id}")

        # Download resume from S3
        temp_file_path, original_filename = download_file_from_s3_url(str(candidate_record.resume_link))

        # Process the resume using existing service with provided candidate_id
        result = await process_resume(
            file_path=temp_file_path,
            file_name=original_filename,
            graph=graph,
            model=model,
            candidate_id=candidate_record.candidate_id
        )

        logging.info(f"Successfully processed candidate: {candidate_record.candidate_id}")

        return CandidateIngestionResult(
            candidate_id=candidate_record.candidate_id,
            status="success",
            message="Resume processed successfully",
            neo4j_candidate_id=result.get("candidate_id"),
            error=None
        )

    except Exception as e:
        logging.error(f"Failed to process candidate {candidate_record.candidate_id}: {e}")
        return CandidateIngestionResult(
            candidate_id=candidate_record.candidate_id,
            status="failed",
            message="Failed to process resume",
            neo4j_candidate_id=None,
            error=str(e)
        )

    finally:
        # Clean up temporary file
        if temp_file_path:
            cleanup_temp_file(temp_file_path)


async def bulk_ingest_candidates(
    candidates: List[CandidateS3Record],
    graph: Neo4jGraph,
    model: str = "openai-gpt-4o"
) -> Dict:
    """
    Process multiple candidates in bulk from S3 URLs.

    Args:
        candidates: List of candidate records with S3 resume links
        graph: Neo4j graph connection
        model: LLM model to use for extraction

    Returns:
        Dictionary with processing results
    """
    start_time = datetime.now()

    logging.info(f"Starting bulk ingestion of {len(candidates)} candidates")

    # Process candidates sequentially to avoid overwhelming the system
    # You can modify this to use asyncio.gather() for parallel processing
    results = []
    for candidate_record in candidates:
        result = await process_single_candidate(candidate_record, graph, model)
        results.append(result)

    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()

    # Calculate statistics
    successful = sum(1 for r in results if r.status == "success")
    failed = sum(1 for r in results if r.status == "failed")

    logging.info(f"Bulk ingestion completed: {successful} successful, {failed} failed, {processing_time:.2f}s")

    return {
        "total_submitted": len(candidates),
        "successful": successful,
        "failed": failed,
        "results": results,
        "processing_time_seconds": round(processing_time, 2)
    }
