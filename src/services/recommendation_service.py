import logging
from typing import List, Dict
from langchain_neo4j import Neo4jGraph

from src.schemas.recommendation_schema import (
    JobRecommendation,
    CandidateRecommendation,
    JobRecommendationResponse,
    CandidateRecommendationResponse,
    RecommendationStats
)
from src.shared.recommendation_queries import (
    GET_JOB_RECOMMENDATIONS,
    GET_CANDIDATE_RECOMMENDATIONS,
    GET_RECOMMENDATION_STATS,
    GET_CANDIDATE_BY_ID
)

logging.basicConfig(level=logging.INFO)


def get_job_recommendations_for_candidate(
    graph: Neo4jGraph,
    candidate_id: str,
    top_k: int = 10,
    min_score: float = 0.3
) -> JobRecommendationResponse:
    """
    Get job recommendations for a candidate.

    Args:
        graph: Neo4j graph connection
        candidate_id: Candidate ID
        top_k: Number of recommendations to return
        min_score: Minimum match score threshold

    Returns:
        JobRecommendationResponse with ranked job recommendations
    """
    try:
        logging.info(f"Getting job recommendations for candidate: {candidate_id}")

        # Get candidate info
        candidate_result = graph.query(GET_CANDIDATE_BY_ID, {"candidateId": candidate_id})
        if not candidate_result:
            raise ValueError(f"Candidate not found: {candidate_id}")

        candidate = candidate_result[0]

        # Get job recommendations
        results = graph.query(
            GET_JOB_RECOMMENDATIONS,
            {
                "candidateId": candidate_id,
                "topK": top_k,
                "minScore": min_score
            }
        )

        logging.info(f"Found {len(results)} matching jobs")

        # Transform results into JobRecommendation objects
        recommendations = []
        all_matched_skills = []
        all_missing_skills = []

        for record in results:
            matched_count = len(record["matchedSkills"])
            total_required = len(record["matchedSkills"]) + len(record["missingSkills"])

            skill_match_count = f"{matched_count}/{total_required} skills matched" if total_required > 0 else "0/0 skills matched"
            match_percentage = f"{int(record['overallScore'] * 100)}%"

            # Determine experience gap
            experience_gap = None
            if not record["experienceMatch"]:
                experience_gap = f"Requires {record['experienceRequired']}"

            recommendation = JobRecommendation(
                job_id=record["jobId"],
                title=record["title"],
                company=record["company"],
                location=record["location"],
                experience_required=record["experienceRequired"],
                salary=record.get("salary"),
                job_type=record.get("jobType"),
                description=record.get("description"),
                created_at=str(record.get("createdAt", "")),
                overall_score=round(record["overallScore"], 3),
                match_percentage=match_percentage,
                matched_skills=record["matchedSkills"],
                missing_skills=record["missingSkills"],
                skill_match_count=skill_match_count,
                skill_match_score=round(record["skillScore"], 3),
                experience_match=record["experienceMatch"],
                experience_match_score=round(record["experienceScore"], 3),
                experience_gap=experience_gap,
                location_match=record["locationMatch"],
                location_match_score=round(record["locationScore"], 3)
            )

            recommendations.append(recommendation)
            all_matched_skills.extend(record["matchedSkills"])
            all_missing_skills.extend(record["missingSkills"])

        # Calculate summary statistics
        avg_score = sum(r.overall_score for r in recommendations) / len(recommendations) if recommendations else 0.0

        # Get top matched skills (most common across all recommendations)
        skill_counts = {}
        for skill in all_matched_skills:
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
        top_matched_skills = sorted(skill_counts.keys(), key=lambda x: skill_counts[x], reverse=True)[:5]

        # Get common missing skills
        missing_skill_counts = {}
        for skill in all_missing_skills:
            missing_skill_counts[skill] = missing_skill_counts.get(skill, 0) + 1
        common_missing_skills = sorted(missing_skill_counts.keys(), key=lambda x: missing_skill_counts[x], reverse=True)[:5]

        return JobRecommendationResponse(
            candidate_id=candidate_id,
            candidate_name=candidate["name"],
            total_recommendations=len(recommendations),
            recommendations=recommendations,
            avg_match_score=round(avg_score, 3),
            top_matched_skills=top_matched_skills,
            common_missing_skills=common_missing_skills
        )

    except Exception as e:
        logging.error(f"Error getting job recommendations: {e}", exc_info=True)
        raise


def get_candidate_recommendations_for_job(
    graph: Neo4jGraph,
    job_id: str,
    top_k: int = 10,
    min_score: float = 0.3
) -> CandidateRecommendationResponse:
    """
    Get candidate recommendations for a job (for recruiters).

    Args:
        graph: Neo4j graph connection
        job_id: Job ID
        top_k: Number of recommendations to return
        min_score: Minimum match score threshold

    Returns:
        CandidateRecommendationResponse with ranked candidate recommendations
    """
    try:
        logging.info(f"Getting candidate recommendations for job: {job_id}")

        # Get job recommendations
        results = graph.query(
            GET_CANDIDATE_RECOMMENDATIONS,
            {
                "jobId": job_id,
                "topK": top_k,
                "minScore": min_score
            }
        )

        logging.info(f"Found {len(results)} matching candidates")

        # Transform results
        recommendations = []
        all_matched_skills = []

        for record in results:
            matched_count = len(record["matchedSkills"])
            missing_count = len(record.get("missingSkills", []))
            total_required = matched_count + missing_count

            skill_match_count = f"{matched_count}/{total_required} skills matched" if total_required > 0 else "0/0 skills matched"
            match_percentage = f"{int(record['overallScore'] * 100)}%"

            recommendation = CandidateRecommendation(
                candidate_id=record["candidateId"],
                name=record["name"],
                current_role=record.get("currentRole"),
                location=record["location"],
                total_experience=record["totalExperience"],
                email=record.get("email"),
                overall_score=round(record["overallScore"], 3),
                match_percentage=match_percentage,
                matched_skills=record["matchedSkills"],
                additional_skills=record.get("additionalSkills", []),
                missing_skills=record.get("missingSkills", []),
                skill_match_count=skill_match_count,
                skill_match_score=round(record["skillScore"], 3),
                experience_match=record["experienceMatch"],
                experience_match_score=round(record["experienceScore"], 3),
                location_match=record["locationMatch"],
                location_match_score=round(record["locationScore"], 3),
                companies=record.get("companies", []),
                institutions=record.get("institutions", []),
                job_roles=record.get("jobRoles", []),
                reasons=record.get("reasons", []),
                # KG relationship scores
                company_network_score=round(record.get("companyNetworkScore", 0.0), 3),
                institution_network_score=round(record.get("institutionNetworkScore", 0.0), 3),
                industry_cluster_score=round(record.get("industryClusterScore", 0.0), 3),
                local_network_score=round(record.get("localNetworkScore", 0.0), 3),
                role_progression_score=round(record.get("roleProgressionScore", 0.0), 3),
                kg_relationship_bonus=round(record.get("kgRelationshipBonus", 0.0), 3)
            )

            recommendations.append(recommendation)
            all_matched_skills.extend(record["matchedSkills"])

        # Calculate summary statistics
        avg_score = sum(r.overall_score for r in recommendations) / len(recommendations) if recommendations else 0.0

        skill_counts = {}
        for skill in all_matched_skills:
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
        top_matched_skills = sorted(skill_counts.keys(), key=lambda x: skill_counts[x], reverse=True)[:5]

        # Get job title for response
        job_title = "Unknown"  # You could fetch this from another query if needed

        return CandidateRecommendationResponse(
            job_id=job_id,
            job_title=job_title,
            total_recommendations=len(recommendations),
            recommendations=recommendations,
            avg_match_score=round(avg_score, 3),
            top_matched_skills=top_matched_skills
        )

    except Exception as e:
        logging.error(f"Error getting candidate recommendations: {e}", exc_info=True)
        raise


def get_recommendation_statistics(graph: Neo4jGraph) -> RecommendationStats:
    """Get overall recommendation system statistics."""
    try:
        result = graph.query(GET_RECOMMENDATION_STATS)

        if not result:
            return RecommendationStats(
                total_jobs=0,
                total_candidates=0,
                total_skills=0,
                avg_skills_per_job=0.0,
                avg_skills_per_candidate=0.0,
                top_demanded_skills=[],
                top_locations=[]
            )

        data = result[0]

        return RecommendationStats(
            total_jobs=data.get("totalJobs", 0),
            total_candidates=data.get("totalCandidates", 0),
            total_skills=data.get("totalSkills", 0),
            avg_skills_per_job=data.get("avgSkillsPerJob", 0.0),
            avg_skills_per_candidate=data.get("avgSkillsPerCandidate", 0.0),
            top_demanded_skills=data.get("topDemandedSkills", []),
            top_locations=data.get("topLocations", [])
        )

    except Exception as e:
        logging.error(f"Error getting recommendation stats: {e}", exc_info=True)
        raise
