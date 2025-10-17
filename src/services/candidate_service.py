import logging
import json
import uuid
from datetime import datetime
from typing import List, Dict, Optional, Any
from langchain_neo4j import Neo4jGraph
from neo4j.time import DateTime as Neo4jDateTime

from src.llm import get_llm
from src.schemas.candidate_schema import CandidateExtractionResult
from src.shared.recommendation_queries import (
    GET_CANDIDATE_BY_ID,
    GET_ALL_CANDIDATES,
    DELETE_CANDIDATE,
    COUNT_CANDIDATES
)
from src.shared.common_fn import load_embedding_model
from src.document_sources.local_file import get_documents_from_file_by_path
from src.shared.llm_graph_builder_exception import LLMGraphBuilderException
from src.services.prompt_service import get_prompt
from src.services.entity_normalizer import get_entity_normalizer
from src.services.enhanced_kg_builder import get_kg_builder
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

async def extract_candidate_entities_from_text(llm, text: str) -> CandidateExtractionResult:
    """Extract structured candidate information from resume text."""
    try:
        # Get the prompt dynamically
        prompt_template = get_prompt("RESUME_EXTRACTION_PROMPT")
        prompt = prompt_template.format(resume_text=text[:8000])
        logging.info("Extracting candidate entities using LLM...")
        response = await llm.ainvoke(prompt)
        response_text = response.content if hasattr(response, 'content') else str(response)

        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1
        if json_start == -1 or json_end == 0:
            raise ValueError("No JSON found in LLM response")

        json_str = response_text[json_start:json_end]
        candidate_data = json.loads(json_str)

        # Ensure skills is populated
        if not candidate_data.get('skills') or len(candidate_data.get('skills', [])) == 0:
            logging.warning("No skills extracted from resume - this may indicate extraction issues")
        else:
            logging.info(f"Extracted {len(candidate_data['skills'])} skills: {candidate_data['skills'][:10]}")

        result = CandidateExtractionResult(**candidate_data)
        logging.info(f"Successfully extracted candidate: {result.name} with {len(result.skills)} skills")
        return result
    except Exception as e:
        logging.error(f"Error extracting candidate entities: {e}")
        raise LLMGraphBuilderException(f"Failed to extract candidate information: {e}")

async def process_resume(
    file_path: str,
    file_name: str,
    graph: Neo4jGraph,
    model: str = "openai-gpt-4o",
    candidate_id: Optional[str] = None
) -> Dict:
    """
    Process a resume file and create comprehensive knowledge graph in Neo4j.
    Uses entity normalization and enhanced KG builder.

    Args:
        file_path: Path to resume file
        file_name: Name of the file
        graph: Neo4j graph connection
        model: LLM model to use
        candidate_id: Optional candidate ID to use (if not provided, generates new one)
    """
    try:
        start_time = datetime.now()
        logging.info(f"Processing resume: {file_name}")

        # Step 1: Extract text from file
        _, pages, _ = get_documents_from_file_by_path(file_path, file_name)
        if not pages:
            raise LLMGraphBuilderException(f"No content extracted from file: {file_name}")

        full_text = "\n\n".join([page.page_content for page in pages])

        # Step 2: Extract entities using LLM
        llm, model_name = get_llm(model)
        candidate_data = await extract_candidate_entities_from_text(llm, full_text)

        # Use provided candidate_id or generate new one
        if not candidate_id:
            candidate_id = f"cand_{uuid.uuid4().hex[:12]}"

        logging.info(f"Using candidate_id: {candidate_id}")

        # Step 3: Normalize entities with self-learning
        logging.info("Normalizing entities...")
        normalizer = get_entity_normalizer()

        # Convert CandidateExtractionResult to dict for normalization
        raw_data = {
            "candidate_id": candidate_id,
            "name": candidate_data.name,
            "email": candidate_data.email,
            "phone": candidate_data.phone,
            "location": candidate_data.location,
            "current_role": candidate_data.current_role,
            "summary": candidate_data.summary,
            "skills": candidate_data.skills,
            "experience": [
                {
                    "company": exp.get("company", ""),
                    "role": exp.get("role", ""),
                    "duration": exp.get("duration", ""),
                    "description": exp.get("description", ""),
                    "start_date": exp.get("start_date"),
                    "end_date": exp.get("end_date")
                }
                for exp in candidate_data.experience
            ],
            "education": [
                {
                    "institution": edu.get("institution", ""),
                    "degree": edu.get("degree", ""),
                    "field_of_study": edu.get("field_of_study", ""),
                    "start_date": edu.get("year", ""),
                    "end_date": edu.get("year", ""),
                    "grade": edu.get("grade", "")
                }
                for edu in candidate_data.education
            ],
            "certifications": candidate_data.certifications or [],
            "languages": candidate_data.languages or [],
            "interests": []
        }

        normalized_data = await normalizer.normalize_candidate_data(raw_data, llm)

        # Step 4: Build comprehensive knowledge graph
        logging.info("Building knowledge graph...")
        kg_builder = get_kg_builder(graph)
        kg_stats = kg_builder.build_candidate_graph(normalized_data)

        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()

        logging.info(f"Resume processed successfully in {processing_time:.2f}s")
        logging.info(f"KG Stats: {kg_stats}")

        return {
            "candidate_id": candidate_id,
            "name": candidate_data.name,
            "location": normalized_data.get("location", {}).get("canonical", candidate_data.location),
            "skills": normalized_data.get("skills", []),
            "status": "Completed",
            "processing_time": processing_time,
            "kg_stats": kg_stats
        }
    except Exception as e:
        logging.error(f"Error processing resume: {e}", exc_info=True)
        raise LLMGraphBuilderException(f"Failed to process resume: {e}")

def get_candidate_by_id(graph: Neo4jGraph, candidate_id: str) -> Optional[Dict]:
    """Get candidate details by ID."""
    result = graph.query(GET_CANDIDATE_BY_ID, {"candidateId": candidate_id})
    return convert_neo4j_types(result[0]) if result else None

def get_all_candidates(graph: Neo4jGraph, skip: int = 0, limit: int = 100) -> List[Dict]:
    """Get all candidates with pagination."""
    result = graph.query(GET_ALL_CANDIDATES, {"skip": skip, "limit": limit})
    return [convert_neo4j_types(candidate) for candidate in result]

def delete_candidate(graph: Neo4jGraph, candidate_id: str) -> bool:
    """Delete a candidate by ID."""
    graph.query(DELETE_CANDIDATE, {"candidateId": candidate_id})
    logging.info(f"Deleted candidate: {candidate_id}")
    return True

def count_candidates(graph: Neo4jGraph) -> int:
    """Count total candidates."""
    result = graph.query(COUNT_CANDIDATES)
    return result[0]["total"] if result else 0
