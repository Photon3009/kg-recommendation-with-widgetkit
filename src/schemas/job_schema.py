from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict
from datetime import datetime


class SkillSchema(BaseModel):
    """Schema for skill entity."""
    name: str
    category: Optional[str] = None
    proficiency: Optional[str] = None


class ExperienceSchema(BaseModel):
    """Schema for experience entity."""
    company: str
    role: str
    duration: str
    description: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class JobBase(BaseModel):
    """Base schema for Job."""
    title: str = Field(..., min_length=3, max_length=200)
    company: str = Field(..., min_length=2, max_length=200)
    location: str = Field(..., min_length=2, max_length=200)
    experience_required: str
    description: str = Field(..., min_length=10)
    skills: List[str] = Field(default_factory=list)
    job_type: Optional[str] = Field(default="Full-time")
    salary: Optional[str] = None
    education_required: Optional[str] = None
    responsibilities: Optional[List[str]] = Field(default_factory=list)
    benefits: Optional[List[str]] = Field(default_factory=list)


class JobCreate(JobBase):
    """Schema for creating a job."""
    model: str = Field(default="openai-gpt-4o")

    @validator('skills')
    def validate_skills(cls, v):
        if not v or len(v) == 0:
            raise ValueError('At least one skill is required')
        return [skill.strip() for skill in v if skill.strip()]


class JobUpdate(BaseModel):
    """Schema for updating a job."""
    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    experience_required: Optional[str] = None
    description: Optional[str] = None
    skills: Optional[List[str]] = None
    job_type: Optional[str] = None
    salary: Optional[str] = None
    status: Optional[str] = None


class JobResponse(JobBase):
    """Schema for job response."""
    id: str
    status: str
    created_at: datetime
    updated_at: Optional[datetime] = None
    node_count: Optional[int] = 0
    relationship_count: Optional[int] = 0

    class Config:
        from_attributes = True


class JobListResponse(BaseModel):
    """Schema for listing jobs."""
    jobs: List[JobResponse]
    total: int
    page: int
    page_size: int


class JobUploadRequest(BaseModel):
    """Schema for job upload request."""
    model: str = Field(default="openai-gpt-4o")
    file_name: str
    file_source: str = Field(default="local file")
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)


class JobExtractionResult(BaseModel):
    """Schema for LLM extraction result."""
    title: str = Field(default="Untitled Position")
    company: Optional[str] = Field(default="Unknown Company")
    location: str = Field(default="Not Specified")
    skills: List[str] = Field(default_factory=list)
    experience_required: str = Field(default="Not Specified")
    education_required: Optional[str] = None
    salary: Optional[str] = None
    job_type: Optional[str] = Field(default="Full-time")
    description: str = Field(default="No description provided")
    responsibilities: Optional[List[str]] = Field(default_factory=list)
    benefits: Optional[List[str]] = Field(default_factory=list)

    @validator('company', pre=True)
    def validate_company(cls, v):
        """Convert None to default value."""
        return v if v else "Unknown Company"

    @validator('location', pre=True)
    def validate_location(cls, v):
        """Convert None to default value."""
        return v if v else "Not Specified"

    @validator('skills', pre=True)
    def validate_skills(cls, v):
        """Ensure skills is a list."""
        if not v:
            return []
        return v if isinstance(v, list) else [v]

    @validator('title', pre=True)
    def validate_title(cls, v):
        """Convert None to default value."""
        return v if v else "Untitled Position"

    @validator('description', pre=True)
    def validate_description(cls, v):
        """Convert None to default value."""
        return v if v else "No description provided"
