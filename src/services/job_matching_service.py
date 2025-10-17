"""
Service for matching candidates to job description text without saving the JD.
"""
import logging
import re
import hashlib
from typing import List, Dict
from langchain_neo4j import Neo4jGraph

from src.llm import get_llm
from src.schemas.recommendation_schema import CandidateRecommendation, CandidateRecommendationResponse
from src.services.prompt_service import get_prompt

logging.basicConfig(level=logging.INFO)

# In-memory cache for JD extraction results (ensures consistent results)
_jd_extraction_cache: Dict[str, Dict] = {}


async def extract_jd_requirements(llm, text: str) -> Dict:
    """Extract skills and requirements from job description text."""
    try:
        # Create cache key from JD text
        cache_key = hashlib.md5(text[:8000].encode()).hexdigest()

        # Check cache first
        if cache_key in _jd_extraction_cache:
            logging.info(f"Using cached JD extraction for key: {cache_key}")
            return _jd_extraction_cache[cache_key]

        logging.info(f"Extracting JD requirements (cache miss for key: {cache_key})")

        # Get the prompt dynamically from prompt manager
        prompt_template = get_prompt("JD_SKILLS_EXTRACTION_PROMPT")
        prompt = prompt_template.format(job_text=text[:8000])
        response = await llm.ainvoke(prompt)
        response_text = response.content if hasattr(response, 'content') else str(response)

        # Extract JSON
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1

        if json_start == -1 or json_end == 0:
            raise ValueError("No JSON found in response")

        import json
        json_str = response_text[json_start:json_end]
        data = json.loads(json_str)

        result = {
            "title": data.get("title", "Position"),
            "role": data.get("role", "Not Specified"),
            "domain": data.get("domain", "Not Specified"),
            "must_have_skills": data.get("must_have_skills", []),
            "optional_skills": data.get("optional_skills", []),
            "min_experience_months": data.get("min_experience_months", 0),
            "preferred_experience_months": data.get("preferred_experience_months", 0),
            "location": data.get("location", "Not Specified"),
            "work_model": data.get("work_model", "Not Specified")
        }

        # Cache the result
        _jd_extraction_cache[cache_key] = result
        logging.info(f"Cached JD extraction result: {len(result.get('must_have_skills', []))} must-have + {len(result.get('optional_skills', []))} optional skills")

        return result

    except Exception as e:
        logging.error(f"Error extracting JD requirements: {e}")
        raise


def extract_experience_years(exp_string: str) -> int:
    """Extract numeric years from experience string."""
    if not exp_string:
        return 0
    match = re.search(r'(\d+)', str(exp_string))
    return int(match.group(1)) if match else 0


async def analyze_kg_bonus(llm, job_data: Dict, candidate_data: Dict, kg_data: Dict, matched_must_have: List[str], matched_optional: List[str], must_have_ratio: float) -> Dict:
    """
    Use LLM to analyze KG relationships and determine bonus points and reasoning.

    Args:
        llm: Language model instance
        job_data: Job requirements data
        candidate_data: Candidate profile data
        kg_data: Knowledge graph relationship data
        matched_must_have: List of matched must-have skills
        matched_optional: List of matched optional skills
        must_have_ratio: Ratio of must-have skills matched

    Returns:
        Dict with kg_bonus (float) and reasoning (list of strings)
    """
    try:
        # Get the prompt
        prompt_template = get_prompt("KG_BONUS_ANALYSIS_PROMPT")

        # Format optional skills for display
        optional_skills_display = []
        if isinstance(job_data.get("optional_skills", []), list):
            for item in job_data.get("optional_skills", []):
                if isinstance(item, dict):
                    optional_skills_display.append(f"{item.get('skill', '')} (weight: {item.get('weight', 0.5)})")
                else:
                    optional_skills_display.append(str(item))

        # Extract enriched context
        enriched = kg_data.get("enriched_context", {})

        # Format enriched peer insights
        top_peer_companies = enriched.get("topPeerCompanies", [])
        top_peer_institutions = enriched.get("topPeerInstitutions", [])
        top_peer_certs = enriched.get("topPeerCertifications", [])
        common_roles = enriched.get("commonRoles", [])

        peer_companies_str = ", ".join([f"{c.get('company')} ({c.get('frequency')} peers)" for c in top_peer_companies[:5]]) if top_peer_companies else "None"
        peer_institutions_str = ", ".join([f"{i.get('institution')} ({i.get('frequency')} peers)" for i in top_peer_institutions[:5]]) if top_peer_institutions else "None"
        peer_certs_str = ", ".join([f"{c.get('certification')} ({c.get('frequency')} peers)" for c in top_peer_certs[:5]]) if top_peer_certs else "None"
        common_roles_str = ", ".join([f"{r.get('role')} ({r.get('frequency')} peers)" for r in common_roles[:5]]) if common_roles else "None"

        # Fill the prompt with enriched context
        prompt = prompt_template.format(
            job_title=job_data.get("title", "Not Specified"),
            must_have_skills=", ".join(job_data.get("must_have_skills", [])),
            optional_skills=", ".join(optional_skills_display),
            min_exp_years=job_data.get("min_experience_months", 0) // 12,
            job_domain=job_data.get("domain", "Not Specified"),
            candidate_name=candidate_data.get("name", "Unknown"),
            current_role=candidate_data.get("currentRole", "Not Specified"),
            matched_must_have=", ".join(matched_must_have) if matched_must_have else "None",
            must_have_match_ratio=int(must_have_ratio * 100),
            matched_optional=", ".join(matched_optional) if matched_optional else "None",
            experience=candidate_data.get("totalExperience", "0 years"),
            companies=", ".join(kg_data.get("companies", [])) if kg_data.get("companies") else "None",
            institutions=", ".join(kg_data.get("institutions", [])) if kg_data.get("institutions") else "None",
            job_roles=", ".join(kg_data.get("job_roles", [])) if kg_data.get("job_roles") else "None",
            degrees=", ".join(kg_data.get("degrees", [])) if kg_data.get("degrees") else "None",
            certifications=", ".join(kg_data.get("certifications", [])) if kg_data.get("certifications") else "None",
            peers_with_similar_skills=kg_data.get("peers_with_similar_skills", 0),
            domain_aligned_peers=kg_data.get("domain_aligned_peers", 0),
            strong_alumni_count=kg_data.get("strong_alumni_count", 0),
            # Enriched context from vector + Cypher
            total_similar_peers=enriched.get("totalSimilarPeers", 0),
            peers_shared_companies=enriched.get("peersWithSharedCompanies", 0),
            peers_shared_institutions=enriched.get("peersWithSharedInstitutions", 0),
            peers_shared_skills=enriched.get("peersWithManySharedSkills", 0),
            peer_companies=peer_companies_str,
            peer_institutions=peer_institutions_str,
            peer_certifications=peer_certs_str,
            common_peer_roles=common_roles_str
        )

        # Call LLM
        response = await llm.ainvoke(prompt)
        response_text = response.content if hasattr(response, 'content') else str(response)

        # Extract JSON
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1

        if json_start == -1 or json_end == 0:
            logging.warning(f"No JSON found in KG bonus response for {candidate_data.get('name')}")
            return {"kg_bonus": 0.0, "reasoning": []}

        import json
        json_str = response_text[json_start:json_end]
        data = json.loads(json_str)

        # Validate and cap bonus
        kg_bonus = float(data.get("kg_bonus", 0.0))
        kg_bonus = max(0.0, min(0.15, kg_bonus))  # Cap between 0 and 0.15

        reasoning = data.get("reasoning", [])
        if not isinstance(reasoning, list):
            reasoning = []

        return {
            "kg_bonus": kg_bonus,
            "reasoning": reasoning
        }

    except Exception as e:
        logging.error(f"Error analyzing KG bonus for {candidate_data.get('name')}: {e}")
        return {"kg_bonus": 0.0, "reasoning": []}


async def enrich_candidate_context_vector_cypher(
    graph: Neo4jGraph,
    candidate_id: str,
    candidate_embedding: List[float],
    job_skills: List[str],
    top_k_similar: int = 20
) -> Dict:
    """
    Enrich candidate context by finding ~20 similar candidates using vector + Cypher.

    This provides rich contextual data to LLM for determining meaningful KG relationships.

    Strategy:
    1. Vector similarity search: Find semantically similar candidates
    2. Cypher graph traversal: Get their relationships (companies, skills, institutions)
    3. Aggregate context: Build enriched profile showing how candidate relates to peer network

    Args:
        graph: Neo4j graph connection
        candidate_id: Target candidate ID
        candidate_embedding: Candidate's vector embedding
        job_skills: Required job skills for context
        top_k_similar: Number of similar candidates to fetch (default 20)

    Returns:
        Enriched context dict with peer insights, company alignments, certification patterns, etc.
    """
    try:
        # HYBRID QUERY: Vector similarity + Cypher relationship traversal
        query = """
        // Step 1: Find semantically similar candidates using vector similarity
        MATCH (target:Candidate {id: $candidate_id})
        MATCH (similar:Candidate)
        WHERE similar.id <> $candidate_id
          AND similar.embedding IS NOT NULL
          AND target.embedding IS NOT NULL

        // Calculate cosine similarity
        WITH target, similar,
             gds.similarity.cosine(target.embedding, similar.embedding) AS similarity
        WHERE similarity > 0.5
        ORDER BY similarity DESC
        LIMIT $top_k_similar

        // Step 2: Gather rich context from similar candidates
        WITH target, collect(similar) AS similarCandidates

        // Get target candidate's data
        OPTIONAL MATCH (target)-[:HAS_SKILL]->(ts:Skill)
        WITH target, similarCandidates, collect(DISTINCT ts.name) AS targetSkills

        OPTIONAL MATCH (target)-[:WORKED_AT]->(tc:Company)
        WITH target, similarCandidates, targetSkills, collect(DISTINCT tc.name) AS targetCompanies

        OPTIONAL MATCH (target)-[:STUDIED_AT]->(ti:Institution)
        WITH target, similarCandidates, targetSkills, targetCompanies, collect(DISTINCT ti.name) AS targetInstitutions

        OPTIONAL MATCH (target)-[:HAS_CERTIFICATION]->(cert:Certification)
        WITH target, similarCandidates, targetSkills, targetCompanies, targetInstitutions,
             collect(DISTINCT cert.name) AS targetCertifications

        // Step 3: Analyze similar candidates' patterns
        UNWIND similarCandidates AS sim

        // Get their skills
        OPTIONAL MATCH (sim)-[:HAS_SKILL]->(simSkill:Skill)
        WITH target, targetSkills, targetCompanies, targetInstitutions, targetCertifications,
             sim, collect(DISTINCT simSkill.name) AS simSkills

        // Get their companies
        OPTIONAL MATCH (sim)-[:WORKED_AT]->(simComp:Company)
        WITH target, targetSkills, targetCompanies, targetInstitutions, targetCertifications,
             sim, simSkills, collect(DISTINCT simComp.name) AS simCompanies

        // Get their institutions
        OPTIONAL MATCH (sim)-[:STUDIED_AT]->(simInst:Institution)
        WITH target, targetSkills, targetCompanies, targetInstitutions, targetCertifications,
             sim, simSkills, simCompanies, collect(DISTINCT simInst.name) AS simInstitutions

        // Get their certifications
        OPTIONAL MATCH (sim)-[:HAS_CERTIFICATION]->(simCert:Certification)
        WITH target, targetSkills, targetCompanies, targetInstitutions, targetCertifications,
             sim, simSkills, simCompanies, simInstitutions,
             collect(DISTINCT simCert.name) AS simCertifications

        // Get their roles
        OPTIONAL MATCH (sim)-[:HAS_ROLE]->(simRole:JobRole)
        WITH target, targetSkills, targetCompanies, targetInstitutions, targetCertifications,
             sim, simSkills, simCompanies, simInstitutions, simCertifications,
             collect(DISTINCT simRole.name) AS simRoles

        // Step 4: Aggregate insights
        WITH target, targetSkills, targetCompanies, targetInstitutions, targetCertifications,
             collect({
                 name: sim.name,
                 skills: simSkills,
                 companies: simCompanies,
                 institutions: simInstitutions,
                 certifications: simCertifications,
                 roles: simRoles,
                 sharedSkills: [s IN simSkills WHERE s IN targetSkills],
                 sharedCompanies: [c IN simCompanies WHERE c IN targetCompanies],
                 sharedInstitutions: [i IN simInstitutions WHERE i IN targetInstitutions]
             }) AS similarPeers

        // Calculate aggregate metrics
        WITH target, targetSkills, targetCompanies, targetInstitutions, targetCertifications, similarPeers,
             // Count peers with shared attributes
             size([p IN similarPeers WHERE size(p.sharedCompanies) > 0]) AS peersWithSharedCompanies,
             size([p IN similarPeers WHERE size(p.sharedInstitutions) > 0]) AS peersWithSharedInstitutions,
             size([p IN similarPeers WHERE size(p.sharedSkills) >= 3]) AS peersWithManySharedSkills,

             // Find common patterns
             reduce(companies = [], p IN similarPeers | companies + p.companies) AS allPeerCompanies,
             reduce(institutions = [], p IN similarPeers | institutions + p.institutions) AS allPeerInstitutions,
             reduce(certs = [], p IN similarPeers | certs + p.certifications) AS allPeerCertifications,
             reduce(roles = [], p IN similarPeers | roles + p.roles) AS allPeerRoles

        // Get unique items for frequency calculation
        WITH target, targetSkills, targetCompanies, targetInstitutions, targetCertifications,
             similarPeers, peersWithSharedCompanies, peersWithSharedInstitutions, peersWithManySharedSkills,
             allPeerCompanies, allPeerInstitutions, allPeerCertifications, allPeerRoles,
             reduce(uComp = [], c IN allPeerCompanies |
                CASE WHEN c IN uComp THEN uComp ELSE uComp + c END) AS uniqueCompanies,
             reduce(uInst = [], i IN allPeerInstitutions |
                CASE WHEN i IN uInst THEN uInst ELSE uInst + i END) AS uniqueInstitutions,
             reduce(uCert = [], cert IN allPeerCertifications |
                CASE WHEN cert IN uCert THEN uCert ELSE uCert + cert END) AS uniqueCertifications,
             reduce(uRole = [], r IN allPeerRoles |
                CASE WHEN r IN uRole THEN uRole ELSE uRole + r END) AS uniqueRoles

        // Build frequency maps (simplified - just get top items without sorting)
        WITH target, targetSkills, targetCompanies, targetInstitutions, targetCertifications,
             similarPeers, peersWithSharedCompanies, peersWithSharedInstitutions, peersWithManySharedSkills,
             [comp IN uniqueCompanies | {company: comp, frequency: size([c IN allPeerCompanies WHERE c = comp])}][0..10] AS topPeerCompanies,
             [inst IN uniqueInstitutions | {institution: inst, frequency: size([i IN allPeerInstitutions WHERE i = inst])}][0..10] AS topPeerInstitutions,
             [cert IN uniqueCertifications | {certification: cert, frequency: size([c IN allPeerCertifications WHERE c = cert])}][0..10] AS topPeerCertifications,
             [role IN uniqueRoles | {role: role, frequency: size([r IN allPeerRoles WHERE r = role])}][0..10] AS commonRoles

        RETURN {
            candidateId: target.id,
            candidateName: target.name,
            candidateSkills: targetSkills,
            candidateCompanies: targetCompanies,
            candidateInstitutions: targetInstitutions,
            candidateCertifications: targetCertifications,

            // Peer network insights
            totalSimilarPeers: size(similarPeers),
            peersWithSharedCompanies: peersWithSharedCompanies,
            peersWithSharedInstitutions: peersWithSharedInstitutions,
            peersWithManySharedSkills: peersWithManySharedSkills,

            // Top patterns among similar successful candidates
            topPeerCompanies: topPeerCompanies,
            topPeerInstitutions: topPeerInstitutions,
            topPeerCertifications: topPeerCertifications,
            commonRoles: commonRoles,

            // Raw similar peers for detailed analysis
            similarPeersSample: similarPeers[0..5]
        } AS enrichedContext
        """

        result = graph.query(
            query,
            params={
                "candidate_id": candidate_id,
                "top_k_similar": top_k_similar
            }
        )

        if result and len(result) > 0:
            enriched = result[0]["enrichedContext"]
            logging.info(f"✅ Enriched context for {enriched.get('candidateName')}: {enriched.get('totalSimilarPeers')} similar peers found")
            return enriched
        else:
            logging.warning(f"No similar candidates found for {candidate_id}")
            return {
                "totalSimilarPeers": 0,
                "topPeerCompanies": [],
                "topPeerInstitutions": [],
                "topPeerCertifications": [],
                "commonRoles": []
            }

    except Exception as e:
        logging.error(f"Error enriching candidate context: {e}")
        return {
            "totalSimilarPeers": 0,
            "topPeerCompanies": [],
            "topPeerInstitutions": [],
            "topPeerCertifications": [],
            "commonRoles": []
        }


async def find_candidates_for_jd_text(
    graph: Neo4jGraph,
    jd_text: str,
    model: str = "openai-gpt-4o",
    top_k: int = 10,
    min_score: float = 0.3,
    include_location_score: bool = True
) -> CandidateRecommendationResponse:
    """
    Find matching candidates for a job description text without saving it.

    Args:
        graph: Neo4j graph connection
        jd_text: Job description text
        model: LLM model to use
        top_k: Number of candidates to return
        min_score: Minimum match score
        include_location_score: Whether to include location in score calculation

    Returns:
        CandidateRecommendationResponse with ranked candidates
    """
    try:
        logging.info("Extracting requirements from job description text")

        # Extract requirements from JD text using LLM
        llm, _ = get_llm(model)
        jd_requirements = await extract_jd_requirements(llm, jd_text)

        logging.info(f"Extracted requirements: {jd_requirements}")

        # Get skill categories with individual weights
        must_have_skills = jd_requirements.get("must_have_skills", [])
        optional_skills_data = jd_requirements.get("optional_skills", [])

        # Create weighted skill dictionary
        skill_weights = {}

        # Must-have skills always get weight 1.0
        for skill in must_have_skills:
            skill_weights[skill] = 1.0

        # Optional skills with individual weights
        optional_skills = []
        if optional_skills_data:
            # Check if it's the new format (list of dicts with weights)
            if isinstance(optional_skills_data, list) and len(optional_skills_data) > 0:
                if isinstance(optional_skills_data[0], dict):
                    # New format: [{"skill": "Firebase", "weight": 0.8}, ...]
                    for item in optional_skills_data:
                        skill_name = item.get("skill", "")
                        weight = item.get("weight", 0.5)
                        if skill_name:
                            optional_skills.append(skill_name)
                            skill_weights[skill_name] = weight
                else:
                    # Old format: ["skill1", "skill2", ...]
                    for skill in optional_skills_data:
                        optional_skills.append(skill)
                        skill_weights[skill] = 0.7  # Default weight

        all_job_skills = set(must_have_skills + optional_skills)

        # Get experience requirement in months
        min_exp_months = jd_requirements.get("min_experience_months", 0)
        job_exp_years = min_exp_months // 12 if min_exp_months else 0

        job_location = jd_requirements.get("location", "").lower()

        # Log extraction results
        logging.info(f"Must-have skills ({len(must_have_skills)}): {must_have_skills}")
        logging.info(f"Optional skills ({len(optional_skills)}): {optional_skills}")
        logging.info(f"Skill weights: {skill_weights}")

        # Calculate must-have threshold (100% for 1-2 skills, 50% for 3-4 skills)
        min_must_have_threshold = 1.0 if len(must_have_skills) <= 2 else 0.5
        min_must_have_count = int(len(must_have_skills) * min_must_have_threshold)

        # Get candidates WITH must-have skills AND their KG relationships
        query = """
        MATCH (c:Candidate)
        WHERE c.name IS NOT NULL

        // Get candidate's skills
        OPTIONAL MATCH (c)-[:HAS_SKILL]->(s:Skill)
        WITH c, collect(DISTINCT s.name) AS candidateSkills

        // Filter by must-have skills (must match at least min threshold)
        WITH c, candidateSkills,
             [skill IN $mustHaveSkills WHERE skill IN candidateSkills] AS matchedMustHave
        WHERE size(matchedMustHave) >= $minMustHaveCount

        // Get location
        OPTIONAL MATCH (c)-[:LOCATED_IN]->(loc:Location)
        WITH c, candidateSkills, matchedMustHave, COALESCE(loc.name, c.location) AS location

        // Get companies
        OPTIONAL MATCH (c)-[:WORKED_AT]->(comp:Company)
        WITH c, candidateSkills, matchedMustHave, location, collect(DISTINCT comp.name) AS companies

        // Get institutions
        OPTIONAL MATCH (c)-[:STUDIED_AT]->(inst:Institution)
        WITH c, candidateSkills, matchedMustHave, location, companies, collect(DISTINCT inst.name) AS institutions

        // Get job roles
        OPTIONAL MATCH (c)-[:HAS_ROLE]->(jr:JobRole)
        WITH c, candidateSkills, matchedMustHave, location, companies, institutions, collect(DISTINCT jr.name) AS jobRoles

        // Get degrees
        OPTIONAL MATCH (c)-[:HAS_DEGREE]->(deg:Degree)
        WITH c, candidateSkills, matchedMustHave, location, companies, institutions, jobRoles, collect(DISTINCT deg.name) AS degrees

        // Get certifications
        OPTIONAL MATCH (c)-[:HAS_CERTIFICATION]->(cert:Certification)
        WITH c, candidateSkills, matchedMustHave, location, companies, institutions, jobRoles, degrees,
             collect(DISTINCT cert.name) AS certifications

        // Get KG relationship counts for skill-based connections
        OPTIONAL MATCH (c)-[:WORKED_AT]->(comp:Company)<-[:WORKED_AT]-(peer:Candidate)-[:HAS_SKILL]->(peerSkill:Skill)
        WHERE peerSkill.name IN $allJobSkills AND peer.id <> c.id
        WITH c, candidateSkills, matchedMustHave, location, companies, institutions, jobRoles, degrees, certifications,
             count(DISTINCT peer) AS peersWithSimilarSkills

        // Get domain-aligned peers (same role + similar skills)
        OPTIONAL MATCH (c)-[:HAS_ROLE]->(role:JobRole)<-[:HAS_ROLE]-(domainPeer:Candidate)-[:HAS_SKILL]->(dPeerSkill:Skill)
        WHERE dPeerSkill.name IN $allJobSkills AND domainPeer.id <> c.id
        WITH c, candidateSkills, matchedMustHave, location, companies, institutions, jobRoles, degrees, certifications,
             peersWithSimilarSkills, count(DISTINCT domainPeer) AS domainAlignedPeers

        // Get alumni network strength
        OPTIONAL MATCH (c)-[:STUDIED_AT]->(inst:Institution)<-[:STUDIED_AT]-(alumniPeer:Candidate)-[:HAS_SKILL]->(aPeerSkill:Skill)
        WHERE aPeerSkill.name IN $allJobSkills AND alumniPeer.id <> c.id
        WITH c, candidateSkills, matchedMustHave, location, companies, institutions, jobRoles, degrees, certifications,
             peersWithSimilarSkills, domainAlignedPeers, count(DISTINCT alumniPeer) AS strongAlumniCount

        RETURN
            c.id AS candidateId,
            c.name AS name,
            c.email AS email,
            c.phone AS phone,
            c.currentRole AS currentRole,
            location AS location,
            CASE
              WHEN c.totalExperienceMonths >= 12 THEN toString(c.totalExperienceMonths / 12) + ' years'
              WHEN c.totalExperienceMonths > 0 THEN toString(c.totalExperienceMonths) + ' months'
              ELSE COALESCE(c.totalExperience, '0 years')
            END AS totalExperience,
            c.summary AS summary,
            candidateSkills AS skills,
            matchedMustHave,
            companies,
            institutions,
            jobRoles,
            degrees,
            certifications,
            peersWithSimilarSkills,
            domainAlignedPeers,
            strongAlumniCount
        """

        candidates_data = graph.query(query, {
            "mustHaveSkills": must_have_skills,
            "minMustHaveCount": min_must_have_count,
            "allJobSkills": list(all_job_skills)
        })
        logging.info(f"Found {len(candidates_data)} candidates to evaluate")

        # Score each candidate (already filtered by Cypher query for must-have skills)
        scored_candidates = []

        for candidate in candidates_data:
            candidate_skills = set(candidate["skills"] or [])
            matched_must_have = candidate["matchedMustHave"] or []  # Already computed by Cypher

            # Helper function for fuzzy skill matching
            def fuzzy_match_skill(job_skill: str, candidate_skills_set: set) -> bool:
                """Check if job skill matches any candidate skill (partial match)."""
                job_skill_lower = job_skill.lower()
                # Extract core skill name (before parenthesis)
                core_skill = job_skill.split('(')[0].strip().lower()

                for cand_skill in candidate_skills_set:
                    cand_skill_lower = cand_skill.lower()
                    # Exact match
                    if job_skill_lower == cand_skill_lower:
                        return True
                    # Core skill match (e.g., "Firebase" matches "Firebase (Auth, Firestore...)")
                    if core_skill in cand_skill_lower or cand_skill_lower in core_skill:
                        return True
                    # Partial match (e.g., "State Management" in candidate matches "State Management (Provider, Riverpod)")
                    if core_skill in cand_skill_lower or cand_skill_lower in job_skill_lower:
                        return True
                return False

            # Calculate WEIGHTED skill match with fuzzy matching
            matched_optional = []
            for job_skill in optional_skills:
                if fuzzy_match_skill(job_skill, candidate_skills):
                    matched_optional.append(job_skill)

            all_matched_skills = matched_must_have + matched_optional
            additional_skills = list(candidate_skills - all_job_skills)

            # Weighted skill scoring with individual weights
            total_weighted_score = sum(skill_weights.get(skill, 0) for skill in all_matched_skills)
            max_possible_score = sum(skill_weights.values()) if skill_weights else 1.0

            skill_score = total_weighted_score / max_possible_score if max_possible_score > 0 else 0.0

            # Calculate must-have fulfillment (for display purposes)
            must_have_ratio = len(matched_must_have) / len(must_have_skills) if must_have_skills else 1.0

            # Calculate experience match
            cand_exp_years = extract_experience_years(candidate.get("totalExperience", "0"))
            if cand_exp_years >= job_exp_years:
                exp_score = 1.0
                exp_match = True
            elif cand_exp_years >= job_exp_years * 0.7:
                exp_score = 0.7
                exp_match = False
            elif cand_exp_years >= job_exp_years * 0.5:
                exp_score = 0.5
                exp_match = False
            else:
                exp_score = 0.3
                exp_match = False

            # Calculate location match
            if include_location_score:
                cand_location = (candidate.get("location") or "").lower()
                if cand_location == job_location or 'remote' in job_location:
                    loc_score = 1.0
                    loc_match = True
                elif cand_location and job_location and cand_location.split(',')[0] in job_location:
                    loc_score = 0.7
                    loc_match = False
                else:
                    loc_score = 0.0
                    loc_match = False
            else:
                # Location scoring disabled
                loc_score = 0.0
                loc_match = False

            # Get KG relationship data
            kg_data = {
                "companies": candidate.get("companies", []),
                "institutions": candidate.get("institutions", []),
                "job_roles": candidate.get("jobRoles", []),
                "degrees": candidate.get("degrees", []),
                "certifications": candidate.get("certifications", []),
                "peers_with_similar_skills": candidate.get("peersWithSimilarSkills", 0),
                "domain_aligned_peers": candidate.get("domainAlignedPeers", 0),
                "strong_alumni_count": candidate.get("strongAlumniCount", 0)
            }

            # Calculate base score (before KG bonus)
            # If location scoring is disabled, redistribute weight: Skills 50%, Experience 30%, Base 5%
            if include_location_score:
                base_score = (skill_score * 0.50) + (exp_score * 0.30) + (loc_score * 0.15) + 0.05
            else:
                base_score = (skill_score * 0.50) + (exp_score * 0.30) + 0.05

            # Store for LLM processing (only if base score meets minimum threshold)
            if base_score >= min_score * 0.8:  # Process candidates with potential to reach min_score after KG bonus
                scored_candidates.append({
                    "candidate": candidate,
                    "matched_skills": all_matched_skills,
                    "matched_must_have": matched_must_have,
                    "matched_optional": matched_optional,
                    "additional_skills": additional_skills,
                    "skill_score": skill_score,
                    "must_have_ratio": must_have_ratio,
                    "total_weighted_score": total_weighted_score,
                    "max_possible_score": max_possible_score,
                    "exp_score": exp_score,
                    "exp_match": exp_match,
                    "loc_score": loc_score,
                    "loc_match": loc_match,
                    "base_score": base_score,
                    "kg_data": kg_data,
                    "kg_bonus": 0.0,  # Will be filled by LLM
                    "kg_reasoning": [],  # Will be filled by LLM
                    "overall_score": base_score  # Will be updated with KG bonus
                })

        logging.info(f"Analyzing KG bonuses for {len(scored_candidates)} candidates using LLM with enriched context...")

        # Analyze KG bonuses using LLM for each candidate with enriched context
        for item in scored_candidates:
            candidate_id = item["candidate"].get("candidateId")

            # Enrich candidate context with vector + Cypher hybrid query
            enriched_context = await enrich_candidate_context_vector_cypher(
                graph=graph,
                candidate_id=candidate_id,
                candidate_embedding=None,  # Will be fetched in query
                job_skills=must_have_skills + optional_skills,
                top_k_similar=20
            )

            # Merge enriched context with existing KG data
            enhanced_kg_data = {
                **item["kg_data"],
                "enriched_context": enriched_context
            }

            logging.info(f"Enriched context for {item['candidate'].get('name')}: {enriched_context.get('totalSimilarPeers', 0)} similar peers")

            kg_analysis = await analyze_kg_bonus(
                llm=llm,
                job_data=jd_requirements,
                candidate_data=item["candidate"],
                kg_data=enhanced_kg_data,
                matched_must_have=item["matched_must_have"],
                matched_optional=item["matched_optional"],
                must_have_ratio=item["must_have_ratio"]
            )

            item["kg_bonus"] = kg_analysis["kg_bonus"]
            item["kg_reasoning"] = kg_analysis["reasoning"]
            item["overall_score"] = item["base_score"] + item["kg_bonus"]

        # Filter by minimum score and sort
        scored_candidates = [c for c in scored_candidates if c["overall_score"] >= min_score]
        scored_candidates.sort(key=lambda x: x["overall_score"], reverse=True)
        top_candidates = scored_candidates[:top_k]

        logging.info(f"Found {len(top_candidates)} matching candidates")

        # Build response
        recommendations = []
        all_matched_skills = []

        for item in top_candidates:
            cand = item["candidate"]
            matched_count = len(item["matched_skills"])
            total_skills = len(must_have_skills) + len(optional_skills)

            # Build detailed skill match info
            must_have_matched = len(item["matched_must_have"])
            must_have_total = len(must_have_skills)
            optional_matched = len(item["matched_optional"])

            skill_match_count = f"{matched_count}/{total_skills} skills matched ({must_have_matched}/{must_have_total} must-have, {optional_matched}/{len(optional_skills)} optional)"
            match_percentage = f"{int(item['overall_score'] * 100)}%"

            recommendation = CandidateRecommendation(
                candidate_id=cand["candidateId"],
                name=cand["name"],
                email=cand.get("email"),
                phone=cand.get("phone"),
                current_role=cand.get("currentRole"),
                location=cand["location"],
                total_experience=cand["totalExperience"],
                overall_score=round(item["overall_score"], 3),
                match_percentage=match_percentage,
                matched_skills=item["matched_skills"],
                matched_must_have_skills=item["matched_must_have"],
                matched_optional_skills=item["matched_optional"],
                additional_skills=item["additional_skills"],
                skill_match_count=skill_match_count,
                skill_match_score=round(item["skill_score"], 3),
                experience_match=item["exp_match"],
                experience_match_score=round(item["exp_score"], 3),
                location_match=item["loc_match"],
                location_match_score=round(item["loc_score"], 3),
                # KG data
                companies=item["kg_data"].get("companies", []),
                institutions=item["kg_data"].get("institutions", []),
                job_roles=item["kg_data"].get("job_roles", []),
                # KG bonus and reasoning
                kg_bonus=round(item["kg_bonus"], 3),
                kg_reasoning=item["kg_reasoning"],
                base_score=round(item["base_score"], 3)
            )

            recommendations.append(recommendation)
            all_matched_skills.extend(item["matched_skills"])

        # Calculate statistics
        avg_score = sum(r.overall_score for r in recommendations) / len(recommendations) if recommendations else 0.0

        skill_counts = {}
        for skill in all_matched_skills:
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
        top_matched_skills = sorted(skill_counts.keys(), key=lambda x: skill_counts[x], reverse=True)[:5]

        return CandidateRecommendationResponse(
            job_id="temp_jd",
            job_title=jd_requirements["title"],
            total_recommendations=len(recommendations),
            recommendations=recommendations,
            avg_match_score=round(avg_score, 3),
            top_matched_skills=top_matched_skills
        )

    except Exception as e:
        logging.error(f"Error finding candidates for JD text: {e}", exc_info=True)
        raise
