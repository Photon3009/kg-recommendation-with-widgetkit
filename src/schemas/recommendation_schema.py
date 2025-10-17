from pydantic import BaseModel, Field
from typing import List, Optional


class MatchedSkill(BaseModel):
    """Schema for a matched skill."""
    skill: str
    match_type: str = Field(description="exact or similar")
    similarity_score: Optional[float] = None


class JobRecommendation(BaseModel):
    """Schema for a single job recommendation."""
    job_id: str
    title: str
    company: str
    location: str
    experience_required: str
    salary: Optional[str] = None
    job_type: Optional[str] = None
    description: Optional[str] = None

    # Match details
    overall_score: float = Field(ge=0.0, le=1.0, description="Overall match score")
    match_percentage: str = Field(description="Percentage representation of score")

    # Skill matching
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    skill_match_count: str = Field(description="e.g., '5/8 skills matched'")
    skill_match_score: float = Field(ge=0.0, le=1.0)

    # Experience matching
    experience_match: bool
    experience_match_score: float = Field(ge=0.0, le=1.0)
    experience_gap: Optional[str] = None

    # Location matching
    location_match: bool
    location_match_score: float = Field(ge=0.0, le=1.0)

    # Additional metadata
    created_at: Optional[str] = None


class CandidateRecommendation(BaseModel):
    """Schema for a single candidate recommendation (for recruiters)."""
    candidate_id: str
    name: str
    current_role: Optional[str] = None
    location: str
    total_experience: str
    email: Optional[str] = None
    phone: Optional[str] = None

    # Match details
    overall_score: float = Field(ge=0.0, le=1.0)
    match_percentage: str

    # Skill matching
    matched_skills: List[str] = Field(default_factory=list)
    matched_must_have_skills: List[str] = Field(default_factory=list, description="Must-have skills that candidate has")
    matched_optional_skills: List[str] = Field(default_factory=list, description="Optional skills that candidate has")
    additional_skills: List[str] = Field(default_factory=list, description="Skills candidate has that job doesn't require")
    missing_skills: List[str] = Field(default_factory=list, description="Skills job requires but candidate lacks")
    skill_match_count: str
    skill_match_score: float = Field(ge=0.0, le=1.0)

    # Experience matching
    experience_match: bool
    experience_match_score: float = Field(ge=0.0, le=1.0)

    # Location matching
    location_match: bool
    location_match_score: float = Field(ge=0.0, le=1.0)

    # Context from KG for reasoning
    companies: List[str] = Field(default_factory=list, description="Companies candidate worked at")
    institutions: List[str] = Field(default_factory=list, description="Educational institutions attended")
    job_roles: List[str] = Field(default_factory=list, description="Job roles held")
    reasons: List[str] = Field(default_factory=list, description="Why this candidate is a good match")

    # Knowledge Graph Relationship Scores
    kg_bonus: float = Field(default=0.0, ge=0.0, le=0.15, description="LLM-determined KG relationship bonus")
    kg_reasoning: List[str] = Field(default_factory=list, description="LLM-generated reasoning statements for KG advantages")
    base_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Base score before KG bonus")

    # Legacy fields (kept for backward compatibility)
    company_network_score: float = Field(default=0.0, ge=0.0, le=0.15, description="Score from company network strength")
    institution_network_score: float = Field(default=0.0, ge=0.0, le=0.10, description="Score from institution alumni network")
    industry_cluster_score: float = Field(default=0.0, ge=0.0, le=0.05, description="Score from industry career trajectory")
    local_network_score: float = Field(default=0.0, ge=0.0, le=0.05, description="Score from local talent pool")
    role_progression_score: float = Field(default=0.0, ge=0.0, le=0.03, description="Score from role progression similarity")
    kg_relationship_bonus: float = Field(default=0.0, ge=0.0, le=0.38, description="Total KG relationship bonus")


class RecommendationRequest(BaseModel):
    """Schema for recommendation request."""
    candidate_id: Optional[str] = None
    job_id: Optional[str] = None
    top_k: int = Field(default=10, ge=1, le=100, description="Number of recommendations to return")
    min_score: float = Field(default=0.3, ge=0.0, le=1.0, description="Minimum match score threshold")
    filters: Optional[dict] = Field(default_factory=dict, description="Additional filters (location, experience, etc.)")


class JobRecommendationResponse(BaseModel):
    """Schema for job recommendation response."""
    candidate_id: str
    candidate_name: str
    total_recommendations: int
    recommendations: List[JobRecommendation]

    # Summary statistics
    avg_match_score: float
    top_matched_skills: List[str] = Field(default_factory=list)
    common_missing_skills: List[str] = Field(default_factory=list)


class CandidateRecommendationResponse(BaseModel):
    """Schema for candidate recommendation response (for recruiters)."""
    job_id: str
    job_title: str
    total_recommendations: int
    recommendations: List[CandidateRecommendation]

    # Summary statistics
    avg_match_score: float
    top_matched_skills: List[str] = Field(default_factory=list)


class RecommendationStats(BaseModel):
    """Schema for recommendation statistics."""
    total_jobs: int
    total_candidates: int
    total_skills: int
    avg_skills_per_job: float
    avg_skills_per_candidate: float
    top_demanded_skills: List[dict] = Field(default_factory=list)
    top_locations: List[dict] = Field(default_factory=list)
