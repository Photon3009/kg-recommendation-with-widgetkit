"""
Enhanced Candidate Service with Normalization Pipeline

Flow:
1. Extract data from resume using LLM
2. Normalize entities (skills, companies, locations, etc.)
3. Build comprehensive knowledge graph
"""
import logging
from typing import Dict
from langchain_neo4j import Neo4jGraph

from src.document_sources.local_file import get_documents_from_file_by_path
from src.services.candidate_service import extract_candidate_entities_from_text
from src.services.entity_normalizer import get_entity_normalizer
from src.services.enhanced_kg_builder import get_kg_builder
from src.shared.common_fn import load_embedding_model
from src.llm import get_llm

logging.basicConfig(level=logging.INFO)


async def process_resume_with_normalization(
    file_path: str,
    file_name: str,
    candidate_id: str,
    graph: Neo4jGraph,
    model: str = "openai-gpt-4o"
) -> Dict:
    """
    Complete resume processing pipeline with normalization.

    Args:
        file_path: Path to resume file
        file_name: Original file name
        candidate_id: Unique candidate ID
        graph: Neo4j graph connection
        model: LLM model to use

    Returns:
        {
            "success": True,
            "candidate_id": "...",
            "normalized_data": {...},
            "kg_stats": {...}
        }
    """
    try:
        logging.info(f"=" * 80)
        logging.info(f"Starting normalized processing for candidate: {candidate_id}")
        logging.info(f"Resume file: {file_name}")

        # Step 1: Extract text from document
        logging.info("Step 1: Extracting text from resume...")
        documents = get_documents_from_file_by_path(file_path)

        if not documents or len(documents) == 0:
            raise ValueError("No text could be extracted from resume")

        # Combine all pages
        resume_text = "\n".join([doc.page_content for doc in documents])
        logging.info(f"Extracted {len(resume_text)} characters from resume")

        # Step 2: Extract entities using LLM
        logging.info("Step 2: Extracting entities using LLM...")
        llm, _ = get_llm(model)
        extraction_result = await extract_candidate_entities_from_text(llm, resume_text)

        # Add candidate_id to extracted data
        extracted_data = extraction_result.to_dict()
        extracted_data["candidate_id"] = candidate_id

        logging.info("LLM Extraction Results:")
        logging.info(f"  - Name: {extracted_data.get('name')}")
        logging.info(f"  - Skills: {len(extracted_data.get('skills', []))} skills")
        logging.info(f"  - Experience: {len(extracted_data.get('experience', []))} roles")
        logging.info(f"  - Education: {len(extracted_data.get('education', []))} degrees")

        # Step 3: Normalize entities
        logging.info("Step 3: Normalizing entities with self-learning lookups...")
        normalizer = get_entity_normalizer()
        normalized_data = await normalizer.normalize_candidate_data(
            extracted_data,
            llm
        )

        logging.info("Normalization Results:")
        logging.info(f"  - Skills: {len(normalized_data.get('skills', []))} (normalized)")
        logging.info(f"  - Location: {normalized_data.get('location', {}).get('canonical')}")
        logging.info(f"  - Total Experience: {normalized_data.get('experience_stats', {}).get('total_years')}")
        logging.info(f"  - Full-time: {normalized_data.get('experience_stats', {}).get('fulltime_months', 0)} months")
        logging.info(f"  - Internship: {normalized_data.get('experience_stats', {}).get('internship_months', 0)} months")

        # Step 4: Build knowledge graph
        logging.info("Step 4: Building comprehensive knowledge graph...")
        kg_builder = get_kg_builder(graph)
        kg_stats = kg_builder.build_candidate_graph(normalized_data)

        logging.info("Knowledge Graph Stats:")
        logging.info(f"  - Nodes created: {kg_stats['nodes_created']}")
        logging.info(f"  - Relationships created: {kg_stats['relationships_created']}")
        logging.info(f"  - Skills linked: {kg_stats['skills_linked']}")
        logging.info(f"  - Companies linked: {kg_stats['companies_linked']}")

        logging.info(f"✅ Successfully processed candidate: {candidate_id}")
        logging.info("=" * 80)

        return {
            "success": True,
            "candidate_id": candidate_id,
            "extracted_data": extracted_data,
            "normalized_data": normalized_data,
            "kg_stats": kg_stats,
            "message": "Resume processed successfully with normalization"
        }

    except Exception as e:
        logging.error(f"❌ Error processing candidate {candidate_id}: {e}", exc_info=True)
        raise


async def bulk_process_resumes_with_normalization(
    candidates: list,
    graph: Neo4jGraph,
    model: str = "openai-gpt-4o"
) -> Dict:
    """
    Process multiple resumes with normalization pipeline.

    Args:
        candidates: List of {candidate_id, resume_s3_link}
        graph: Neo4j graph connection
        model: LLM model to use

    Returns:
        {
            "total": 10,
            "successful": 8,
            "failed": 2,
            "results": [...]
        }
    """
    from src.shared.s3_utils import download_file_from_s3_url, cleanup_temp_file

    results = []
    successful = 0
    failed = 0

    logging.info(f"Starting bulk processing of {len(candidates)} candidates with normalization")

    for idx, candidate_record in enumerate(candidates, 1):
        temp_file = None
        try:
            candidate_id = candidate_record.candidate_id
            resume_link = candidate_record.resume_link

            logging.info(f"\n{'=' * 80}")
            logging.info(f"Processing candidate {idx}/{len(candidates)}: {candidate_id}")
            logging.info(f"{'=' * 80}")

            # Download from S3
            temp_file, original_filename = download_file_from_s3_url(str(resume_link))

            # Process with normalization
            result = await process_resume_with_normalization(
                file_path=temp_file,
                file_name=original_filename,
                candidate_id=candidate_id,
                graph=graph,
                model=model
            )

            results.append({
                "candidate_id": candidate_id,
                "status": "success",
                "message": result["message"],
                "kg_stats": result["kg_stats"]
            })
            successful += 1

        except Exception as e:
            logging.error(f"Failed to process {candidate_record.candidate_id}: {e}")
            results.append({
                "candidate_id": candidate_record.candidate_id,
                "status": "failed",
                "error": str(e)
            })
            failed += 1

        finally:
            if temp_file:
                cleanup_temp_file(temp_file)

    summary = {
        "total": len(candidates),
        "successful": successful,
        "failed": failed,
        "success_rate": f"{(successful/len(candidates)*100):.1f}%",
        "results": results
    }

    logging.info(f"\n{'=' * 80}")
    logging.info("BULK PROCESSING COMPLETE")
    logging.info(f"Total: {summary['total']}")
    logging.info(f"Successful: {summary['successful']}")
    logging.info(f"Failed: {summary['failed']}")
    logging.info(f"Success Rate: {summary['success_rate']}")
    logging.info(f"{'=' * 80}\n")

    return summary
