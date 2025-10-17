from datetime import datetime
from typing import Optional, List, Dict


class Candidate:
    """Entity model for Candidate nodes in Neo4j."""

    id: str = None
    name: str = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: str = None
    current_role: Optional[str] = None
    total_experience: str = None
    summary: Optional[str] = None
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
    experience: List[Dict[str, str]] = None
    education: List[Dict[str, str]] = None
    certifications: Optional[List[str]] = None
    languages: Optional[List[str]] = None

    # Metadata
    model: str = None
    processing_time: float = None
    node_count: int = None
    relationship_count: int = None

    def __init__(self):
        self.skills = []
        self.experience = []
        self.education = []
        self.certifications = []
        self.languages = []
