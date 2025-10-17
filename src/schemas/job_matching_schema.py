"""
Schemas for matching candidates to job description text (without saving JD).
"""
from pydantic import BaseModel, Field
from typing import List


class JobDescriptionTextRequest(BaseModel):
    """Request to find candidates for a job description text."""
    job_description_text: str = Field(..., min_length=50, description="Job description text")
    model: str = Field(default="openai-gpt-4o", description="LLM model to use for extraction")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of candidates to return")
    min_score: float = Field(default=0.3, ge=0.0, le=1.0, description="Minimum match score")
    include_location_score: bool = Field(default=True, description="Whether to include location in matching score")


class JobSkillsExtraction(BaseModel):
    """Extracted skills and requirements from job description."""
    title: str
    skills: List[str]
    experience_required: str
    location: str
