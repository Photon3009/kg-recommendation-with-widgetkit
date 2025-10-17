"""
Enhanced Knowledge Graph Builder

Creates a comprehensive knowledge graph enabling queries like:
- "Find all candidates from KIIT University"
- "Find all candidates who worked at Google"
- "Find candidates with Python skills from IIT colleges"

Graph Structure:
- Nodes: Candidate, Skill, Company, Institution, Location, JobRole, Degree, Interest, Certification, Language
- Relationships enable connecting candidates by shared attributes
"""
import logging
from typing import Dict, List
from langchain_neo4j import Neo4jGraph
from datetime import datetime

logging.basicConfig(level=logging.INFO)


class EnhancedKGBuilder:
    """
    Build comprehensive knowledge graph from normalized candidate data.
    Enables querying candidates by shared attributes (institution, company, skills, etc.)
    """

    def __init__(self, graph: Neo4jGraph):
        """
        Initialize KG builder.

        Args:
            graph: Neo4j graph connection
        """
        self.graph = graph
        logging.info("Enhanced KG Builder initialized")

    def build_candidate_graph(self, normalized_data: Dict) -> Dict:
        """
        Build complete knowledge graph for a candidate.

        Args:
            normalized_data: Normalized candidate data

        Returns:
            Graph statistics
        """
        candidate_id = normalized_data["candidate_id"]
        logging.info(f"Building KG for candidate: {candidate_id}")

        stats = {
            "nodes_created": 0,
            "relationships_created": 0,
            "skills_linked": 0,
            "companies_linked": 0,
            "institutions_linked": 0,
            "locations_linked": 0,
        }

        # 1. Create/Update Candidate Node
        self._create_candidate_node(normalized_data)
        stats["nodes_created"] += 1

        # 2. Create Skills and link to candidate
        if "skills" in normalized_data:
            stats["skills_linked"] = self._create_skills(
                candidate_id,
                normalized_data["skills"]
            )
            stats["relationships_created"] += stats["skills_linked"]

        # 3. Create Location hierarchy and link
        if "location" in normalized_data:
            self._create_location(candidate_id, normalized_data["location"])
            stats["locations_linked"] = 1
            stats["relationships_created"] += 1

        # 4. Create Experience with Companies (as first-class nodes)
        if "experience" in normalized_data:
            exp_stats = self._create_experience(
                candidate_id,
                normalized_data["experience"]
            )
            stats["relationships_created"] += exp_stats["relationships"]
            stats["companies_linked"] = exp_stats["companies"]

        # 5. Create Education with Institutions (as first-class nodes)
        if "education" in normalized_data:
            edu_stats = self._create_education(
                candidate_id,
                normalized_data["education"]
            )
            stats["relationships_created"] += edu_stats["relationships"]
            stats["institutions_linked"] = edu_stats["institutions"]

        # 6. Create Interests
        if "interests" in normalized_data and normalized_data["interests"]:
            interest_stats = self._create_interests(
                candidate_id,
                normalized_data["interests"]
            )
            stats["relationships_created"] += interest_stats

        # 7. Create Certifications
        if "certifications" in normalized_data and normalized_data["certifications"]:
            cert_stats = self._create_certifications(
                candidate_id,
                normalized_data["certifications"]
            )
            stats["relationships_created"] += cert_stats

        # 8. Create Languages
        if "languages" in normalized_data and normalized_data["languages"]:
            lang_stats = self._create_languages(
                candidate_id,
                normalized_data["languages"]
            )
            stats["relationships_created"] += lang_stats

        logging.info(f"KG built for {candidate_id}: {stats}")
        return stats

    def _create_candidate_node(self, data: Dict):
        """Create or update Candidate node with properties."""
        query = """
        MERGE (c:Candidate {id: $candidateId})
        ON CREATE SET c.createdAt = datetime()
        SET
            c.name = $name,
            c.email = $email,
            c.phone = $phone,
            c.currentRole = $currentRole,
            c.location = $location,
            c.summary = $summary,
            c.totalExperienceMonths = $totalExperienceMonths,
            c.fulltimeExperienceMonths = $fulltimeExperienceMonths,
            c.internshipExperienceMonths = $internshipExperienceMonths,
            c.updatedAt = datetime()
        """

        # Extract current role from normalized data
        current_role = ""
        if "current_role" in data:
            current_role_data = data["current_role"]
            if isinstance(current_role_data, dict):
                current_role = current_role_data.get("canonical", "")
            else:
                current_role = str(current_role_data) if current_role_data else ""

        # Extract location string
        location = ""
        if "location" in data:
            location_data = data["location"]
            if isinstance(location_data, dict):
                city = location_data.get("city", "")
                state = location_data.get("state", "")
                country = location_data.get("country", "")
                location = f"{city}, {state}, {country}".strip(", ")
            else:
                location = str(location_data) if location_data else ""

        params = {
            "candidateId": data["candidate_id"],
            "name": data.get("name", ""),
            "email": data.get("email", ""),
            "phone": data.get("phone", ""),
            "currentRole": current_role,
            "location": location,
            "summary": data.get("summary", ""),
            "totalExperienceMonths": data.get("experience_stats", {}).get("total_months", 0),
            "fulltimeExperienceMonths": data.get("experience_stats", {}).get("fulltime_months", 0),
            "internshipExperienceMonths": data.get("experience_stats", {}).get("internship_months", 0),
        }

        self.graph.query(query, params)
        logging.info(f"Created/Updated Candidate node: {data['candidate_id']} with currentRole: {current_role}")

    def _create_skills(self, candidate_id: str, skills: List[str]) -> int:
        """
        Create Skill nodes and link to candidate.
        Uses MERGE to avoid duplicate skills.
        """
        if not skills:
            return 0

        query = """
        MATCH (c:Candidate {id: $candidateId})
        UNWIND $skills AS skillName
        MERGE (s:Skill {name: skillName})
        ON CREATE SET s.createdAt = datetime(), s.candidateCount = 1
        ON MATCH SET s.candidateCount = COALESCE(s.candidateCount, 0) + 1
        MERGE (c)-[r:HAS_SKILL]->(s)
        ON CREATE SET r.createdAt = datetime()
        RETURN count(r) as count
        """

        params = {
            "candidateId": candidate_id,
            "skills": skills
        }

        result = self.graph.query(query, params)
        count = result[0]["count"] if result else 0
        logging.info(f"Linked {count} skills to candidate {candidate_id}")
        return count

    def _create_location(self, candidate_id: str, location_data: Dict):
        """
        Create hierarchical location nodes: City → State → Country
        Link candidate to city.
        """
        if location_data.get("is_remote"):
            query = """
            MATCH (c:Candidate {id: $candidateId})
            MERGE (l:Location {name: "Remote", type: "Remote"})
            MERGE (c)-[r:LOCATED_IN]->(l)
            ON CREATE SET r.createdAt = datetime()
            """
            self.graph.query(query, {"candidateId": candidate_id})
            return

        # Create hierarchical locations
        city = location_data.get("city")
        state = location_data.get("state")
        country = location_data.get("country")

        if not city:
            return

        # Create City → State → Country hierarchy
        # Simplified approach without CALL subquery
        if state:
            query = """
            MATCH (c:Candidate {id: $candidateId})

            // Create Country
            MERGE (country:Location {name: $country, type: "Country"})
            ON CREATE SET country.createdAt = datetime()

            // Create State
            MERGE (state:Location {name: $state, type: "State"})
            ON CREATE SET state.createdAt = datetime()
            MERGE (state)-[:IN_COUNTRY]->(country)

            // Create City
            MERGE (city:Location {name: $city, type: "City"})
            ON CREATE SET city.createdAt = datetime()
            MERGE (city)-[:IN_STATE]->(state)
            MERGE (city)-[:IN_COUNTRY]->(country)

            // Link Candidate → City
            MERGE (c)-[r:LOCATED_IN]->(city)
            ON CREATE SET r.createdAt = datetime()
            """
        else:
            query = """
            MATCH (c:Candidate {id: $candidateId})

            // Create Country
            MERGE (country:Location {name: $country, type: "Country"})
            ON CREATE SET country.createdAt = datetime()

            // Create City
            MERGE (city:Location {name: $city, type: "City"})
            ON CREATE SET city.createdAt = datetime()
            MERGE (city)-[:IN_COUNTRY]->(country)

            // Link Candidate → City
            MERGE (c)-[r:LOCATED_IN]->(city)
            ON CREATE SET r.createdAt = datetime()
            """

        params = {
            "candidateId": candidate_id,
            "city": city,
            "state": state,
            "country": country
        }

        self.graph.query(query, params)
        logging.info(f"Created location hierarchy for {candidate_id}: {city}, {state}, {country}")

    def _create_experience(self, candidate_id: str, experiences: List[Dict]) -> Dict:
        """
        Create Company nodes (normalized) and link via WORKED_AT relationships.
        Store job details in relationship properties.
        """
        if not experiences:
            return {"companies": 0, "relationships": 0}

        companies_linked = 0
        relationships_created = 0

        for exp in experiences:
            company_name = exp.get("company", {}).get("canonical", "") if isinstance(exp.get("company"), dict) else exp.get("company", "")
            role_data = exp.get("role", {})
            role_name = role_data.get("canonical", "") if isinstance(role_data, dict) else str(role_data)

            if not company_name:
                continue

            # Determine experience type
            description = exp.get("description", "")
            exp_type = self._determine_experience_type(description)

            # Simplified query without CALL subquery
            if role_name:
                query = """
                MATCH (c:Candidate {id: $candidateId})

                // Create Company node (normalized)
                MERGE (comp:Company {name: $companyName})
                ON CREATE SET comp.createdAt = datetime(), comp.employeeCount = 1
                ON MATCH SET comp.employeeCount = COALESCE(comp.employeeCount, 0) + 1

                // Create WORKED_AT relationship with details
                MERGE (c)-[r:WORKED_AT]->(comp)
                SET
                    r.role = $roleName,
                    r.startDate = $startDate,
                    r.endDate = $endDate,
                    r.type = $expType,
                    r.description = $description,
                    r.createdAt = COALESCE(r.createdAt, datetime()),
                    r.updatedAt = datetime()

                // Create JobRole node and link
                WITH c
                MERGE (jr:JobRole {name: $roleName})
                ON CREATE SET jr.createdAt = datetime()
                MERGE (c)-[hr:HAS_ROLE]->(jr)
                ON CREATE SET hr.createdAt = datetime()

                RETURN c.id as candidateId
                """
            else:
                query = """
                MATCH (c:Candidate {id: $candidateId})

                // Create Company node (normalized)
                MERGE (comp:Company {name: $companyName})
                ON CREATE SET comp.createdAt = datetime(), comp.employeeCount = 1
                ON MATCH SET comp.employeeCount = COALESCE(comp.employeeCount, 0) + 1

                // Create WORKED_AT relationship with details
                MERGE (c)-[r:WORKED_AT]->(comp)
                SET
                    r.role = $roleName,
                    r.startDate = $startDate,
                    r.endDate = $endDate,
                    r.type = $expType,
                    r.description = $description,
                    r.createdAt = COALESCE(r.createdAt, datetime()),
                    r.updatedAt = datetime()

                RETURN c.id as candidateId
                """

            params = {
                "candidateId": candidate_id,
                "companyName": company_name,
                "roleName": role_name,
                "startDate": exp.get("start_date"),
                "endDate": exp.get("end_date"),
                "expType": exp_type,
                "description": description
            }

            result = self.graph.query(query, params)
            if result:
                companies_linked += 1
                relationships_created += 1

        logging.info(f"Linked {companies_linked} companies to candidate {candidate_id}")
        return {"companies": companies_linked, "relationships": relationships_created}

    def _determine_experience_type(self, description: str) -> str:
        """Determine experience type from description."""
        if not description:
            return "Full-time"

        desc_lower = description.lower()
        if "intern" in desc_lower:
            return "Internship"
        elif "contract" in desc_lower or "freelance" in desc_lower:
            return "Contract"
        elif "part-time" in desc_lower:
            return "Part-time"
        else:
            return "Full-time"

    def _create_education(self, candidate_id: str, education: List[Dict]) -> Dict:
        """
        Create Institution nodes (normalized) and link via STUDIED_AT relationships.
        Store degree and field_of_study in relationship properties.
        """
        if not education:
            return {"institutions": 0, "relationships": 0}

        institutions_linked = 0
        relationships_created = 0

        for edu in education:
            institution_data = edu.get("institution", {})
            institution_name = institution_data.get("canonical", "") if isinstance(institution_data, dict) else str(institution_data)
            institution_type = institution_data.get("type", "Institute") if isinstance(institution_data, dict) else "Institute"

            if not institution_name:
                continue

            degree = edu.get("degree", "")
            field_of_study = edu.get("field_of_study", "")
            start_date = edu.get("start_date")
            end_date = edu.get("end_date")
            grade = edu.get("grade", "")

            # Simplified query without CALL subquery
            if degree:
                query = """
                MATCH (c:Candidate {id: $candidateId})

                // Create Institution node (normalized)
                MERGE (inst:Institution {name: $institutionName})
                ON CREATE SET
                    inst.type = $institutionType,
                    inst.createdAt = datetime(),
                    inst.studentCount = 1
                ON MATCH SET inst.studentCount = COALESCE(inst.studentCount, 0) + 1

                // Create STUDIED_AT relationship
                MERGE (c)-[r:STUDIED_AT]->(inst)
                SET
                    r.degree = $degree,
                    r.fieldOfStudy = $fieldOfStudy,
                    r.startDate = $startDate,
                    r.endDate = $endDate,
                    r.grade = $grade,
                    r.createdAt = COALESCE(r.createdAt, datetime()),
                    r.updatedAt = datetime()

                // Create Degree node and link
                WITH c
                MERGE (d:Degree {name: $degree})
                ON CREATE SET d.createdAt = datetime()
                MERGE (c)-[hd:HAS_DEGREE]->(d)
                ON CREATE SET hd.createdAt = datetime()

                RETURN c.id as candidateId
                """
            else:
                query = """
                MATCH (c:Candidate {id: $candidateId})

                // Create Institution node (normalized)
                MERGE (inst:Institution {name: $institutionName})
                ON CREATE SET
                    inst.type = $institutionType,
                    inst.createdAt = datetime(),
                    inst.studentCount = 1
                ON MATCH SET inst.studentCount = COALESCE(inst.studentCount, 0) + 1

                // Create STUDIED_AT relationship
                MERGE (c)-[r:STUDIED_AT]->(inst)
                SET
                    r.degree = $degree,
                    r.fieldOfStudy = $fieldOfStudy,
                    r.startDate = $startDate,
                    r.endDate = $endDate,
                    r.grade = $grade,
                    r.createdAt = COALESCE(r.createdAt, datetime()),
                    r.updatedAt = datetime()

                RETURN c.id as candidateId
                """

            params = {
                "candidateId": candidate_id,
                "institutionName": institution_name,
                "institutionType": institution_type,
                "degree": degree,
                "fieldOfStudy": field_of_study,
                "startDate": start_date,
                "endDate": end_date,
                "grade": grade
            }

            result = self.graph.query(query, params)
            if result:
                institutions_linked += 1
                relationships_created += 1

        logging.info(f"Linked {institutions_linked} institutions to candidate {candidate_id}")
        return {"institutions": institutions_linked, "relationships": relationships_created}

    def _create_interests(self, candidate_id: str, interests: List[str]) -> int:
        """Create Interest nodes and link to candidate."""
        if not interests:
            return 0

        query = """
        MATCH (c:Candidate {id: $candidateId})
        UNWIND $interests AS interestName
        MERGE (i:Interest {name: interestName})
        ON CREATE SET i.createdAt = datetime()
        MERGE (c)-[r:INTERESTED_IN]->(i)
        ON CREATE SET r.createdAt = datetime()
        RETURN count(r) as count
        """

        params = {
            "candidateId": candidate_id,
            "interests": interests
        }

        result = self.graph.query(query, params)
        count = result[0]["count"] if result else 0
        logging.info(f"Linked {count} interests to candidate {candidate_id}")
        return count

    def _create_certifications(self, candidate_id: str, certifications: List) -> int:
        """Create Certification nodes and link to candidate."""
        if not certifications:
            return 0

        count = 0
        for cert in certifications:
            # Handle both string and dict certifications
            if isinstance(cert, str):
                cert_name = cert
                issuer = ""
                issued_date = None
                expiry_date = None
            elif isinstance(cert, dict):
                cert_name = cert.get("name", "")
                issuer = cert.get("issuer", "")
                issued_date = cert.get("issued_date")
                expiry_date = cert.get("expiry_date")
            else:
                continue

            if not cert_name:
                continue

            query = """
            MATCH (c:Candidate {id: $candidateId})
            MERGE (cert:Certification {name: $certName})
            ON CREATE SET cert.createdAt = datetime()
            MERGE (c)-[r:HAS_CERTIFICATION]->(cert)
            SET
                r.issuer = $issuer,
                r.issuedDate = $issuedDate,
                r.expiryDate = $expiryDate,
                r.createdAt = COALESCE(r.createdAt, datetime())
            RETURN r
            """

            params = {
                "candidateId": candidate_id,
                "certName": cert_name,
                "issuer": issuer,
                "issuedDate": issued_date,
                "expiryDate": expiry_date
            }

            result = self.graph.query(query, params)
            if result:
                count += 1

        logging.info(f"Linked {count} certifications to candidate {candidate_id}")
        return count

    def _create_languages(self, candidate_id: str, languages: List) -> int:
        """Create Language nodes and link to candidate."""
        if not languages:
            return 0

        # Normalize languages to list of dicts
        normalized_languages = []
        for lang in languages:
            if isinstance(lang, str):
                normalized_languages.append({"name": lang, "proficiency": ""})
            elif isinstance(lang, dict) and lang.get("name"):
                normalized_languages.append({
                    "name": lang.get("name", ""),
                    "proficiency": lang.get("proficiency", "")
                })

        if not normalized_languages:
            return 0

        query = """
        MATCH (c:Candidate {id: $candidateId})
        UNWIND $languages AS lang
        MERGE (l:Language {name: lang.name})
        ON CREATE SET l.createdAt = datetime()
        MERGE (c)-[r:SPEAKS]->(l)
        SET r.proficiency = lang.proficiency,
            r.createdAt = COALESCE(r.createdAt, datetime())
        RETURN count(r) as count
        """

        params = {
            "candidateId": candidate_id,
            "languages": normalized_languages
        }

        result = self.graph.query(query, params)
        count = result[0]["count"] if result else 0
        logging.info(f"Linked {count} languages to candidate {candidate_id}")
        return count


# Singleton instance
_kg_builder_instance = None

def get_kg_builder(graph: Neo4jGraph) -> EnhancedKGBuilder:
    """Get singleton KG builder instance."""
    global _kg_builder_instance
    if _kg_builder_instance is None:
        _kg_builder_instance = EnhancedKGBuilder(graph)
    return _kg_builder_instance
