import logging
import json
import uuid
from datetime import datetime
from typing import List, Dict, Optional, Any
from langchain_neo4j import Neo4jGraph
from neo4j.time import DateTime as Neo4jDateTime

from src.llm import get_llm
from src.entities.job import Job
from src.schemas.job_schema import JobCreate, JobExtractionResult
from src.shared.recommendation_queries import (
    CREATE_JOB_NODE,
    CREATE_SKILL_NODE,
    CREATE_JOB_SKILL_RELATIONSHIP,
    GET_JOB_BY_ID,
    GET_ALL_JOBS,
    DELETE_JOB,
    COUNT_JOBS
)
from src.shared.common_fn import load_embedding_model
from src.document_sources.local_file import get_documents_from_file_by_path
from src.shared.llm_graph_builder_exception import LLMGraphBuilderException
from src.services.prompt_service import get_prompt
import os

logging.basicConfig(level=logging.INFO)


def convert_neo4j_datetime(obj: Any) -> Any:
    """Convert Neo4j DateTime objects to Python datetime objects."""
    if isinstance(obj, Neo4jDateTime):
        return datetime(
            year=obj.year,
            month=obj.month,
            day=obj.day,
            hour=obj.hour,
            minute=obj.minute,
            second=obj.second,
            microsecond=obj.nanosecond // 1000
        )
    return obj


def convert_neo4j_types(data: Dict) -> Dict:
    """Recursively convert Neo4j types in a dictionary to Python types."""
    result = {}
    for key, value in data.items():
        if isinstance(value, Neo4jDateTime):
            result[key] = convert_neo4j_datetime(value)
        elif isinstance(value, dict):
            result[key] = convert_neo4j_types(value)
        elif isinstance(value, list):
            result[key] = [convert_neo4j_datetime(item) if isinstance(item, Neo4jDateTime) else item for item in value]
        else:
            result[key] = value
    return result


async def extract_job_entities_from_text(llm, text: str) -> JobExtractionResult:
    """
    Use LLM to extract structured job information from raw text.

    Args:
        llm: Language model instance
        text: Raw job description text

    Returns:
        JobExtractionResult with extracted information
    """
    try:
        # Get the prompt dynamically
        prompt_template = get_prompt("JOB_EXTRACTION_PROMPT")
        prompt = prompt_template.format(job_text=text[:8000])  # Limit text length

        logging.info("Extracting job entities using LLM...")
        response = await llm.ainvoke(prompt)

        # Extract JSON from response
        response_text = response.content if hasattr(response, 'content') else str(response)
        logging.info(f"LLM Response: {response_text[:500]}...")

        # Try to find JSON in the response
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1

        if json_start == -1 or json_end == 0:
            raise ValueError("No JSON found in LLM response")

        json_str = response_text[json_start:json_end]
        job_data = json.loads(json_str)

        # Ensure required fields have defaults if missing
        job_data.setdefault('title', 'Untitled Position')
        job_data.setdefault('company', 'Unknown Company')
        job_data.setdefault('location', 'Not Specified')
        job_data.setdefault('skills', [])
        job_data.setdefault('experience_required', 'Not Specified')
        job_data.setdefault('description', 'No description provided')
        job_data.setdefault('job_type', 'Full-time')
        job_data.setdefault('responsibilities', [])
        job_data.setdefault('benefits', [])

        # Log skill extraction for debugging
        if not job_data.get('skills') or len(job_data.get('skills', [])) == 0:
            logging.warning("No skills extracted from job description - this may indicate extraction issues")
        else:
            logging.info(f"Extracted {len(job_data['skills'])} skills: {job_data['skills'][:10]}")

        # Validate and create JobExtractionResult
        result = JobExtractionResult(**job_data)
        logging.info(f"Successfully extracted job: {result.title} at {result.company} with {len(result.skills)} skills")

        return result

    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse JSON from LLM response: {e}")
        logging.error(f"Response text: {response_text}")
        raise LLMGraphBuilderException(f"Invalid JSON in LLM response: {e}")
    except Exception as e:
        logging.error(f"Error extracting job entities: {e}")
        logging.error(f"Job data: {job_data if 'job_data' in locals() else 'No data parsed'}")
        raise LLMGraphBuilderException(f"Failed to extract job information: {e}")


async def process_job_description(
    file_path: str,
    file_name: str,
    graph: Neo4jGraph,
    model: str = "openai-gpt-4o"
) -> Dict:
    """
    Process a job description file and create Job node in Neo4j.

    Args:
        file_path: Path to the job description file
        file_name: Name of the file
        graph: Neo4j graph connection
        model: LLM model to use for extraction

    Returns:
        Dictionary with job_id and extracted job data
    """
    try:
        start_time = datetime.now()

        # 1. Extract text from document
        logging.info(f"Processing job description: {file_name}")
        _, pages, file_extension = get_documents_from_file_by_path(file_path, file_name)

        if not pages or len(pages) == 0:
            raise LLMGraphBuilderException(f"No content extracted from file: {file_name}")

        # Combine all pages into single text
        full_text = "\n\n".join([page.page_content for page in pages])

        # 2. Use LLM to extract job details
        llm, model_name = get_llm(model)
        job_data = await extract_job_entities_from_text(llm, full_text)

        # 3. Create Job node in Neo4j
        job_id = f"job_{uuid.uuid4().hex[:12]}"

        # Generate embedding for job description
        embedding_model = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
        embeddings, _ = load_embedding_model(embedding_model)
        job_embedding = embeddings.embed_query(job_data.description)

        # Create job node
        create_result = graph.query(
            CREATE_JOB_NODE,
            {
                "job_id": job_id,
                "title": job_data.title,
                "company": job_data.company,
                "location": job_data.location,
                "experience_required": job_data.experience_required,
                "salary": job_data.salary,
                "description": job_data.description,
                "job_type": job_data.job_type or "Full-time",
                "education_required": job_data.education_required,
                "status": "Completed",
                "file_name": file_name,
                "file_size": len(full_text),
                "file_source": "local file",
                "url": None,
                "created_at": datetime.now(),
                "updated_at": datetime.now(),
                "model": model_name,
                "node_count": 1 + len(job_data.skills),  # Job + Skills
                "relationship_count": len(job_data.skills),  # REQUIRES_SKILL relationships
                "embedding": job_embedding
            }
        )

        logging.info(f"Created Job node with ID: {job_id}")

        # 4. Create Skill nodes and relationships
        skills_created = 0
        for skill in job_data.skills:
            skill_id = f"skill_{skill.lower().replace(' ', '_')}"

            # Create skill node
            graph.query(
                CREATE_SKILL_NODE,
                {
                    "skill_name": skill,
                    "skill_id": skill_id,
                    "category": None,
                    "embedding": None
                }
            )

            # Create REQUIRES_SKILL relationship
            graph.query(
                CREATE_JOB_SKILL_RELATIONSHIP,
                {
                    "job_id": job_id,
                    "skill_name": skill,
                    "importance": "required"
                }
            )
            skills_created += 1

        logging.info(f"Created {skills_created} skill nodes and relationships")

        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()

        return {
            "job_id": job_id,
            "title": job_data.title,
            "company": job_data.company,
            "location": job_data.location,
            "skills": job_data.skills,
            "status": "Completed",
            "processing_time": processing_time,
            "node_count": 1 + skills_created,
            "relationship_count": skills_created
        }

    except Exception as e:
        logging.error(f"Error processing job description: {e}", exc_info=True)
        raise LLMGraphBuilderException(f"Failed to process job description: {e}")


def get_job_by_id(graph: Neo4jGraph, job_id: str) -> Optional[Dict]:
    """Get job details by ID."""
    try:
        result = graph.query(GET_JOB_BY_ID, {"jobId": job_id})

        if not result or len(result) == 0:
            return None

        job_data = result[0]
        return convert_neo4j_types(job_data)

    except Exception as e:
        logging.error(f"Error fetching job {job_id}: {e}")
        raise


def get_all_jobs(graph: Neo4jGraph, skip: int = 0, limit: int = 100) -> List[Dict]:
    """Get all jobs with pagination."""
    try:
        result = graph.query(
            GET_ALL_JOBS,
            {"skip": skip, "limit": limit}
        )
        return [convert_neo4j_types(job) for job in result]

    except Exception as e:
        logging.error(f"Error fetching jobs: {e}")
        raise


def delete_job(graph: Neo4jGraph, job_id: str) -> bool:
    """Delete a job by ID."""
    try:
        graph.query(DELETE_JOB, {"jobId": job_id})
        logging.info(f"Deleted job: {job_id}")
        return True

    except Exception as e:
        logging.error(f"Error deleting job {job_id}: {e}")
        raise


def count_jobs(graph: Neo4jGraph) -> int:
    """Count total jobs."""
    try:
        result = graph.query(COUNT_JOBS)
        return result[0]["total"] if result else 0

    except Exception as e:
        logging.error(f"Error counting jobs: {e}")
        return 0
