from pydantic import BaseModel, Field, EmailStr, validator
from typing import Optional, List, Dict
from datetime import datetime


class EducationSchema(BaseModel):
    """Schema for education entity."""
    degree: str
    institution: str
    year: Optional[str] = None
    field_of_study: Optional[str] = None


class WorkExperienceSchema(BaseModel):
    """Schema for work experience entity."""
    company: str
    role: str
    duration: str
    description: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class CandidateBase(BaseModel):
    """Base schema for Candidate."""
    name: str = Field(..., min_length=2, max_length=200)
    email: Optional[EmailStr] = None
    phone: Optional[str] = None
    location: str = Field(..., min_length=2, max_length=200)
    current_role: Optional[str] = None
    total_experience: Optional[str] = "0 years"
    summary: Optional[str] = None
    skills: List[str] = Field(default_factory=list)
    experience: Optional[List[WorkExperienceSchema]] = Field(default_factory=list)
    education: Optional[List[EducationSchema]] = Field(default_factory=list)
    certifications: Optional[List[str]] = Field(default_factory=list)
    languages: Optional[List[str]] = Field(default_factory=list)


class CandidateCreate(CandidateBase):
    """Schema for creating a candidate."""
    model: str = Field(default="openai-gpt-4o")

    @validator('skills')
    def validate_skills(cls, v):
        if not v or len(v) == 0:
            raise ValueError('At least one skill is required')
        return [skill.strip() for skill in v if skill.strip()]

    @validator('email', pre=True, always=True)
    def validate_email(cls, v):
        if v and not v.strip():
            return None
        return v


class CandidateUpdate(BaseModel):
    """Schema for updating a candidate."""
    name: Optional[str] = None
    email: Optional[EmailStr] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    current_role: Optional[str] = None
    total_experience: Optional[str] = None
    summary: Optional[str] = None
    skills: Optional[List[str]] = None
    status: Optional[str] = None


class CandidateResponse(CandidateBase):
    """Schema for candidate response."""
    id: str
    status: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    node_count: Optional[int] = 0
    relationship_count: Optional[int] = 0

    @validator('email', pre=True, always=True)
    def validate_email(cls, v):
        if v == 'null' or v == '' or not v:
            return None
        return v

    @validator('created_at', 'updated_at', pre=True, always=True)
    def validate_datetime(cls, v):
        if v is None or v == 'null' or v == '':
            return None
        return v

    @validator('total_experience', pre=True, always=True)
    def validate_total_experience(cls, v):
        if v is None or v == 'null' or v == '':
            return "0 years"
        return v

    class Config:
        from_attributes = True


class CandidateListResponse(BaseModel):
    """Schema for listing candidates."""
    candidates: List[CandidateResponse]
    total: int
    page: int
    page_size: int


class CandidateUploadRequest(BaseModel):
    """Schema for resume upload request."""
    model: str = Field(default="openai-gpt-4o")
    file_name: str
    file_source: str = Field(default="local file")
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)


class CandidateExtractionResult(BaseModel):
    """Schema for LLM extraction result."""
    name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    location: str
    current_role: Optional[str] = None
    total_experience: str
    summary: Optional[str] = None
    skills: List[str]
    experience: List[Dict[str, str]]
    education: List[Dict[str, str]]
    certifications: Optional[List[str]] = None
    languages: Optional[List[str]] = None
