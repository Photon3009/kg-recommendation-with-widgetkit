from pydantic import BaseModel, Field
from typing import Optional, Dict
from datetime import datetime


class PromptConfig(BaseModel):
    """Schema for prompt configuration."""
    name: str = Field(..., description="Unique name identifier for the prompt")
    prompt_text: str = Field(..., description="The actual prompt text")
    description: Optional[str] = Field(None, description="Description of what this prompt does")
    category: str = Field(..., description="Category: resume, job, schema, etc.")
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class PromptUpdate(BaseModel):
    """Schema for updating a prompt."""
    prompt_text: str = Field(..., min_length=10, description="The updated prompt text")


class PromptListResponse(BaseModel):
    """Schema for listing all prompts."""
    prompts: Dict[str, PromptConfig]
    total: int


class PromptResponse(BaseModel):
    """Schema for single prompt response."""
    success: bool
    message: str
    data: Optional[PromptConfig] = None
