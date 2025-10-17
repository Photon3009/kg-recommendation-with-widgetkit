"""
Schemas for bulk candidate ingestion from S3.
"""
from pydantic import BaseModel, Field, HttpUrl, validator
from typing import List, Optional


class CandidateS3Record(BaseModel):
    """Schema for a single candidate record with S3 resume link."""
    candidate_id: str = Field(..., description="Unique candidate ID from source system")
    resume_link: HttpUrl = Field(..., description="Public S3 URL to resume PDF")

    @validator('resume_link')
    def validate_s3_link(cls, v):
        """Ensure the link is an S3 URL."""
        url_str = str(v)
        if 's3' not in url_str.lower() and 'amazonaws.com' not in url_str.lower():
            raise ValueError('URL must be a valid S3 link')
        return v


class BulkCandidateIngestionRequest(BaseModel):
    """Schema for bulk candidate ingestion request."""
    candidates: List[CandidateS3Record] = Field(..., min_items=1, description="List of candidates to ingest")
    model: str = Field(default="openai-gpt-4o", description="LLM model to use for extraction")

    @validator('candidates')
    def validate_candidates(cls, v):
        """Validate candidates list."""
        if len(v) > 100:
            raise ValueError('Maximum 100 candidates allowed per batch')
        return v


class CandidateIngestionResult(BaseModel):
    """Result of ingesting a single candidate."""
    candidate_id: str
    status: str  # "success" or "failed"
    message: str
    neo4j_candidate_id: Optional[str] = None
    error: Optional[str] = None


class BulkCandidateIngestionResponse(BaseModel):
    """Response for bulk candidate ingestion."""
    total_submitted: int
    successful: int
    failed: int
    results: List[CandidateIngestionResult]
    processing_time_seconds: float
