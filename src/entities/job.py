from datetime import datetime
from typing import Optional, List


class Job:
    """Entity model for Job nodes in Neo4j."""

    id: str = None
    title: str = None
    company: str = None
    location: str = None
    experience_required: str = None
    salary: Optional[str] = None
    description: str = None
    job_type: Optional[str] = None
    education_required: Optional[str] = None
    status: str = None
    file_name: str = None
    file_size: int = None
    file_source: str = None
    url: Optional[str] = None
    created_at: datetime = None
    updated_at: datetime = None
    embedding: Optional[List[float]] = None

    # Extracted entities
    skills: List[str] = None
    responsibilities: Optional[List[str]] = None
    benefits: Optional[List[str]] = None

    # Metadata
    model: str = None
    processing_time: float = None
    node_count: int = None
    relationship_count: int = None

    def __init__(self):
        self.skills = []
        self.responsibilities = []
        self.benefits = []
