"""
Entity Normalization Service with Self-Learning Capability

This service normalizes entities extracted from resumes using:
1. Lookup tables for known mappings
2. LLM for discovering canonical forms of unknown entities
3. Auto-updating lookup tables for future use
"""
import logging
import json
import os
from typing import Dict, List, Set, Optional
from datetime import datetime
from pathlib import Path

from src.llm import get_llm

logging.basicConfig(level=logging.INFO)


class EntityNormalizer:
    """
    Self-learning entity normalizer that maintains lookup tables
    and uses LLM to discover canonical forms for unknown entities.
    """

    def __init__(self, lookup_dir: str = "src/data/normalization_lookups"):
        """
        Initialize normalizer with lookup table directory.

        Args:
            lookup_dir: Directory to store/load lookup tables
        """
        self.lookup_dir = Path(lookup_dir)
        self.lookup_dir.mkdir(parents=True, exist_ok=True)

        # Load existing lookup tables
        self.skill_mappings = self._load_lookup("skills.json")
        self.company_mappings = self._load_lookup("companies.json")
        self.location_mappings = self._load_lookup("locations.json")
        self.job_role_mappings = self._load_lookup("job_roles.json")
        self.institution_mappings = self._load_lookup("institutions.json")

        # Cache for LLM normalization within session
        self.session_cache = {
            "skills": {},
            "companies": {},
            "locations": {},
            "job_roles": {},
            "institutions": {}
        }

        logging.info(f"Loaded {len(self.skill_mappings)} skill mappings")
        logging.info(f"Loaded {len(self.company_mappings)} company mappings")
        logging.info(f"Loaded {len(self.location_mappings)} location mappings")
        logging.info(f"Loaded {len(self.job_role_mappings)} job role mappings")
        logging.info(f"Loaded {len(self.institution_mappings)} institution mappings")

    def _load_lookup(self, filename: str) -> Dict[str, str]:
        """Load lookup table from JSON file."""
        filepath = self.lookup_dir / filename
        if filepath.exists():
            with open(filepath, 'r') as f:
                return json.load(f)

        # Return default mappings if file doesn't exist
        return self._get_default_mappings(filename)

    def _get_default_mappings(self, filename: str) -> Dict[str, str]:
        """Get default mappings for each entity type."""
        defaults = {
            "skills.json": {
                # Programming Languages
                "py": "Python",
                "python3": "Python",
                "js": "JavaScript",
                "javascript": "JavaScript",
                "ts": "TypeScript",
                "typescript": "TypeScript",

                # Frameworks
                "react.js": "React",
                "reactjs": "React",
                "react": "React",
                "vue.js": "Vue",
                "vuejs": "Vue",
                "angular.js": "Angular",
                "angularjs": "Angular",
                "node.js": "Node.js",
                "nodejs": "Node.js",
                "express.js": "Express",
                "expressjs": "Express",

                # Databases
                "postgres": "PostgreSQL",
                "postgresql": "PostgreSQL",
                "mongo": "MongoDB",
                "mongodb": "MongoDB",
                "mysql": "MySQL",
                "sql server": "Microsoft SQL Server",
                "mssql": "Microsoft SQL Server",

                # Cloud
                "aws": "Amazon Web Services",
                "amazon web services": "Amazon Web Services",
                "gcp": "Google Cloud Platform",
                "google cloud": "Google Cloud Platform",
                "azure": "Microsoft Azure",

                # DevOps
                "k8s": "Kubernetes",
                "kubernetes": "Kubernetes",
                "docker": "Docker",
                "jenkins": "Jenkins",
                "gitlab ci": "GitLab CI/CD",
                "github actions": "GitHub Actions",
                "ci/cd": "CI/CD",
                "cicd": "CI/CD",
            },
            "companies.json": {
                "google inc": "Google",
                "alphabet inc": "Google",
                "facebook": "Meta",
                "meta platforms": "Meta",
                "amazon.com": "Amazon",
                "microsoft corporation": "Microsoft",
                "apple inc": "Apple",
                "ibm corporation": "IBM",
            },
            "locations.json": {
                "nyc": "New York, NY, USA",
                "sf": "San Francisco, CA, USA",
                "la": "Los Angeles, CA, USA",
                "boston": "Boston, MA, USA",
                "seattle": "Seattle, WA, USA",
                "remote": "Remote",
            },
            "job_roles.json": {
                "swe": "Software Engineer",
                "software dev": "Software Engineer",
                "software developer": "Software Engineer",
                "full stack dev": "Full Stack Developer",
                "fullstack": "Full Stack Developer",
                "backend dev": "Backend Developer",
                "frontend dev": "Frontend Developer",
                "devops engineer": "DevOps Engineer",
                "data scientist": "Data Scientist",
                "ml engineer": "Machine Learning Engineer",
                "product manager": "Product Manager",
                "ui/ux designer": "UI/UX Designer",
            },
            "institutions.json": {
                "kiit": "KIIT University",
                "iit": "IIT",
                "iit bombay": "IIT Bombay",
                "iit delhi": "IIT Delhi",
                "iit kharagpur": "IIT Kharagpur",
                "mit": "Massachusetts Institute of Technology",
                "stanford": "Stanford University",
                "harvard": "Harvard University",
                "iiit": "IIIT",
                "nit": "NIT",
                "bits": "BITS Pilani",
            }
        }
        return defaults.get(filename, {})

    def _save_lookup(self, filename: str, mappings: Dict[str, str]):
        """Save lookup table to JSON file."""
        filepath = self.lookup_dir / filename
        with open(filepath, 'w') as f:
            json.dump(mappings, f, indent=2)
        logging.info(f"Saved {len(mappings)} mappings to {filename}")

    async def normalize_skill(self, skill: str, llm=None) -> str:
        """
        Normalize a skill name using lookup table or LLM.

        Args:
            skill: Raw skill name
            llm: LLM instance for discovering canonical forms

        Returns:
            Normalized skill name
        """
        # Clean input
        skill_lower = skill.strip().lower()

        # Check lookup table first
        if skill_lower in self.skill_mappings:
            return self.skill_mappings[skill_lower]

        # Check session cache
        if skill_lower in self.session_cache["skills"]:
            return self.session_cache["skills"][skill_lower]

        # Use LLM to discover canonical form
        if llm:
            canonical = await self._discover_canonical_skill(skill, llm)

            # Update session cache
            self.session_cache["skills"][skill_lower] = canonical

            # Add to lookup table for future use
            self.skill_mappings[skill_lower] = canonical
            self._save_lookup("skills.json", self.skill_mappings)

            logging.info(f"Learned new skill mapping: '{skill}' → '{canonical}'")
            return canonical

        # Fallback: title case
        return skill.title()

    async def _discover_canonical_skill(self, skill: str, llm) -> str:
        """Use LLM to discover the canonical/standard form of a skill."""
        prompt = f"""You are a technical skill normalizer. Given a skill name, return its standard/canonical form.

Rules:
- Use official product names (e.g., "PostgreSQL" not "Postgres")
- Use proper casing (e.g., "JavaScript" not "javascript")
- Expand abbreviations when appropriate (e.g., "k8s" → "Kubernetes")
- Keep well-known frameworks as-is (e.g., "React", "Vue", "Angular")
- For generic terms, use title case (e.g., "Machine Learning")

Examples:
- "react.js" → "React"
- "postgres" → "PostgreSQL"
- "k8s" → "Kubernetes"
- "ml" → "Machine Learning"
- "aws lambda" → "AWS Lambda"

Skill: "{skill}"

Return ONLY the canonical form, nothing else."""

        response = await llm.ainvoke(prompt)
        canonical = response.content.strip().strip('"')
        return canonical

    async def normalize_skills(self, skills: List[str], llm=None) -> List[str]:
        """
        Normalize a list of skills.

        Returns:
            List of normalized, deduplicated skills
        """
        normalized = set()

        for skill in skills:
            canonical = await self.normalize_skill(skill, llm)
            normalized.add(canonical)

        return sorted(list(normalized))

    async def normalize_company(self, company: str, llm=None) -> str:
        """Normalize company name."""
        company_lower = company.strip().lower()

        # Check lookup
        if company_lower in self.company_mappings:
            return self.company_mappings[company_lower]

        # Check session cache
        if company_lower in self.session_cache["companies"]:
            return self.session_cache["companies"][company_lower]

        # Remove common suffixes
        suffixes = ["inc.", "inc", "llc", "ltd", "ltd.", "corporation",
                   "corp", "corp.", "company", "co.", "co", ".com"]
        cleaned = company
        for suffix in suffixes:
            if cleaned.lower().endswith(suffix):
                cleaned = cleaned[:-len(suffix)].strip()

        # Use LLM for unknown companies
        if llm and len(company) > 3:  # Skip very short names
            canonical = await self._discover_canonical_company(company, llm)

            # Cache it
            self.session_cache["companies"][company_lower] = canonical
            self.company_mappings[company_lower] = canonical
            self._save_lookup("companies.json", self.company_mappings)

            logging.info(f"Learned new company mapping: '{company}' → '{canonical}'")
            return canonical

        return cleaned.title()

    async def _discover_canonical_company(self, company: str, llm) -> str:
        """Use LLM to discover canonical company name."""
        prompt = f"""You are a company name normalizer. Return the official/canonical company name.

Rules:
- Remove legal suffixes (Inc, LLC, Corp, etc.)
- Use official brand names (e.g., "Meta" not "Facebook Inc")
- Correct casing (e.g., "Google" not "google")
- Keep it concise

Examples:
- "Google Inc" → "Google"
- "facebook" → "Meta"
- "Amazon.com Inc" → "Amazon"
- "microsoft corporation" → "Microsoft"

Company: "{company}"

Return ONLY the canonical name, nothing else."""

        response = await llm.ainvoke(prompt)
        canonical = response.content.strip().strip('"')
        return canonical

    async def normalize_location(self, location: str, llm=None) -> Dict[str, any]:
        """
        Normalize location to structured format.

        Returns:
            {
                "canonical": "New York, NY, USA",
                "city": "New York",
                "state": "NY",
                "country": "USA",
                "is_remote": False
            }
        """
        location_lower = location.strip().lower()

        # Check for remote
        if "remote" in location_lower:
            return {
                "canonical": "Remote",
                "city": None,
                "state": None,
                "country": None,
                "is_remote": True
            }

        # Check lookup
        if location_lower in self.location_mappings:
            canonical = self.location_mappings[location_lower]
            return self._parse_canonical_location(canonical)

        # Check session cache
        if location_lower in self.session_cache["locations"]:
            canonical = self.session_cache["locations"][location_lower]
            return self._parse_canonical_location(canonical)

        # Use LLM for unknown locations
        if llm:
            canonical = await self._discover_canonical_location(location, llm)

            # Cache it
            self.session_cache["locations"][location_lower] = canonical
            self.location_mappings[location_lower] = canonical
            self._save_lookup("locations.json", self.location_mappings)

            logging.info(f"Learned new location mapping: '{location}' → '{canonical}'")
            return self._parse_canonical_location(canonical)

        # Fallback
        return {
            "canonical": location,
            "city": location,
            "state": None,
            "country": "USA",
            "is_remote": False
        }

    async def _discover_canonical_location(self, location: str, llm) -> str:
        """Use LLM to discover canonical location format."""
        prompt = f"""You are a location normalizer. Return location in format: "City, State, Country"

Rules:
- Expand abbreviations (NYC → New York)
- Use full state names or abbreviations consistently (NY)
- Include country
- Format: "City, State, Country" or "City, Country" if no state

Examples:
- "NYC" → "New York, NY, USA"
- "SF" → "San Francisco, CA, USA"
- "London" → "London, UK"
- "Bangalore" → "Bangalore, Karnataka, India"

Location: "{location}"

Return ONLY the canonical location, nothing else."""

        response = await llm.ainvoke(prompt)
        canonical = response.content.strip().strip('"')
        return canonical

    def _parse_canonical_location(self, canonical: str) -> Dict[str, any]:
        """Parse canonical location string into components."""
        if canonical == "Remote":
            return {
                "canonical": "Remote",
                "city": None,
                "state": None,
                "country": None,
                "is_remote": True
            }

        parts = [p.strip() for p in canonical.split(",")]

        return {
            "canonical": canonical,
            "city": parts[0] if len(parts) > 0 else None,
            "state": parts[1] if len(parts) > 1 else None,
            "country": parts[2] if len(parts) > 2 else parts[-1],
            "is_remote": False
        }

    async def normalize_job_role(self, role: str, llm=None) -> Dict[str, str]:
        """
        Normalize job role and extract metadata.

        Returns:
            {
                "canonical": "Software Engineer",
                "level": "Senior",
                "category": "Engineering"
            }
        """
        role_lower = role.strip().lower()

        # Check lookup
        base_role = role_lower
        for level_keyword in ["intern", "junior", "mid", "senior", "lead", "staff", "principal"]:
            base_role = base_role.replace(level_keyword, "").strip()

        if base_role in self.job_role_mappings:
            canonical = self.job_role_mappings[base_role]
        elif llm:
            canonical = await self._discover_canonical_role(base_role, llm)
            self.job_role_mappings[base_role] = canonical
            self._save_lookup("job_roles.json", self.job_role_mappings)
            logging.info(f"Learned new role mapping: '{base_role}' → '{canonical}'")
        else:
            canonical = base_role.title()

        # Extract level
        level = self._extract_seniority_level(role)

        # Categorize
        category = self._categorize_role(canonical)

        return {
            "canonical": canonical,
            "level": level,
            "category": category
        }

    async def _discover_canonical_role(self, role: str, llm) -> str:
        """Use LLM to discover canonical job role."""
        prompt = f"""You are a job role normalizer. Return the standard job title.

Rules:
- Remove seniority levels (Senior, Junior, etc.)
- Use official titles (e.g., "Software Engineer" not "Programmer")
- Be consistent with industry standards

Examples:
- "swe" → "Software Engineer"
- "full stack dev" → "Full Stack Developer"
- "devops engineer" → "DevOps Engineer"

Role: "{role}"

Return ONLY the canonical role, nothing else."""

        response = await llm.ainvoke(prompt)
        canonical = response.content.strip().strip('"')
        return canonical

    def _extract_seniority_level(self, role: str) -> Optional[str]:
        """Extract seniority level from role title."""
        role_lower = role.lower()

        levels = {
            "intern": "Intern",
            "junior": "Junior",
            "mid": "Mid-Level",
            "senior": "Senior",
            "lead": "Lead",
            "staff": "Staff",
            "principal": "Principal",
            "architect": "Architect",
            "chief": "Executive",
        }

        for keyword, level in levels.items():
            if keyword in role_lower:
                return level

        return None

    def _categorize_role(self, role: str) -> str:
        """Categorize job role."""
        role_lower = role.lower()

        categories = {
            "Engineering": ["engineer", "developer", "programmer", "devops", "sre"],
            "Data Science": ["data scientist", "data analyst", "ml engineer", "ai"],
            "Product": ["product manager", "program manager"],
            "Design": ["designer", "ux", "ui"],
            "Management": ["manager", "director", "vp", "cto", "ceo"],
            "QA": ["qa", "test", "quality assurance"],
            "Sales": ["sales", "account"],
            "Marketing": ["marketing", "growth"],
        }

        for category, keywords in categories.items():
            if any(keyword in role_lower for keyword in keywords):
                return category

        return "Other"

    def calculate_experience_duration(self, experiences: List[Dict]) -> Dict[str, any]:
        """
        Calculate total experience in months, separated by type.

        Returns:
            {
                "total_months": 48,
                "total_years": "4 years",
                "fulltime_months": 42,
                "internship_months": 6,
                "contract_months": 0,
                "by_company": {...}
            }
        """
        from dateutil.relativedelta import relativedelta

        total_months = 0
        by_type = {"Full-time": 0, "Internship": 0, "Contract": 0, "Part-time": 0}
        by_company = {}

        for exp in experiences:
            # Parse dates
            try:
                start_year = int(exp.get("start_date", "0"))
                end_date_str = exp.get("end_date", "Present")

                if end_date_str.lower() in ["present", "current", "now"]:
                    end_year = datetime.now().year
                else:
                    end_year = int(end_date_str)

                # Calculate months (simplified: years * 12)
                months = (end_year - start_year) * 12

                # Determine experience type
                exp_type = self._determine_experience_type(exp.get("description", ""))

                total_months += months
                by_type[exp_type] = by_type.get(exp_type, 0) + months

                # Track by company
                company = exp.get("company", "Unknown")
                by_company[company] = by_company.get(company, 0) + months

            except (ValueError, TypeError) as e:
                logging.warning(f"Could not parse experience dates: {e}")
                continue

        years = total_months // 12
        remaining_months = total_months % 12

        years_str = f"{years} years"
        if remaining_months > 0:
            years_str += f" {remaining_months} months"

        return {
            "total_months": total_months,
            "total_years": years_str,
            "fulltime_months": by_type.get("Full-time", 0),
            "internship_months": by_type.get("Internship", 0),
            "contract_months": by_type.get("Contract", 0),
            "parttime_months": by_type.get("Part-time", 0),
            "by_type": by_type,
            "by_company": by_company
        }

    def _determine_experience_type(self, description: str) -> str:
        """Determine experience type from description."""
        desc_lower = description.lower()

        if "intern" in desc_lower:
            return "Internship"
        elif "contract" in desc_lower or "freelance" in desc_lower:
            return "Contract"
        elif "part-time" in desc_lower or "part time" in desc_lower:
            return "Part-time"
        else:
            return "Full-time"

    async def normalize_institution(self, institution: str, llm=None) -> Dict[str, str]:
        """
        Normalize institution name.

        Returns:
            {
                "canonical": "KIIT University",
                "type": "University",
                "location": "Bhubaneswar, India"
            }
        """
        institution_lower = institution.strip().lower()

        # Check lookup
        if institution_lower in self.institution_mappings:
            canonical = self.institution_mappings[institution_lower]
        elif institution_lower in self.session_cache["institutions"]:
            canonical = self.session_cache["institutions"][institution_lower]
        elif llm:
            canonical = await self._discover_canonical_institution(institution, llm)
            self.session_cache["institutions"][institution_lower] = canonical
            self.institution_mappings[institution_lower] = canonical
            self._save_lookup("institutions.json", self.institution_mappings)
            logging.info(f"Learned new institution mapping: '{institution}' → '{canonical}'")
        else:
            canonical = institution.title()

        # Determine institution type
        inst_type = self._determine_institution_type(canonical)

        return {
            "canonical": canonical,
            "type": inst_type
        }

    async def _discover_canonical_institution(self, institution: str, llm) -> str:
        """Use LLM to discover canonical institution name."""
        prompt = f"""You are an educational institution normalizer. Return the official institution name.

Rules:
- Use official names (e.g., "KIIT University" not "KIIT")
- Expand abbreviations when appropriate
- Keep well-known institutions consistent
- Correct casing

Examples:
- "kiit" → "KIIT University"
- "iit bombay" → "IIT Bombay"
- "mit" → "Massachusetts Institute of Technology"
- "harvard" → "Harvard University"

Institution: "{institution}"

Return ONLY the canonical name, nothing else."""

        response = await llm.ainvoke(prompt)
        canonical = response.content.strip().strip('"')
        return canonical

    def _determine_institution_type(self, institution: str) -> str:
        """Determine institution type from name."""
        inst_lower = institution.lower()

        if any(word in inst_lower for word in ["university", "iit", "nit", "iiit"]):
            return "University"
        elif any(word in inst_lower for word in ["college", "institute of technology"]):
            return "College"
        elif any(word in inst_lower for word in ["school", "high school", "secondary"]):
            return "School"
        else:
            return "Institute"

    async def normalize_candidate_data(self, raw_data: Dict, llm=None) -> Dict:
        """
        Complete normalization pipeline for candidate data.

        Args:
            raw_data: Raw extracted data from LLM
            llm: LLM instance for discovering new mappings

        Returns:
            Fully normalized candidate data
        """
        logging.info(f"Normalizing candidate: {raw_data.get('name', 'Unknown')}")

        normalized = {
            "candidate_id": raw_data.get("candidate_id"),
            "name": raw_data.get("name"),
            "email": raw_data.get("email"),
            "phone": raw_data.get("phone"),
            "summary": raw_data.get("summary"),
        }

        # Normalize skills
        if "skills" in raw_data and raw_data["skills"]:
            normalized["skills"] = await self.normalize_skills(
                raw_data["skills"],
                llm
            )
            logging.info(f"Normalized {len(normalized['skills'])} skills")

        # Normalize location
        if "location" in raw_data:
            normalized["location"] = await self.normalize_location(
                raw_data["location"],
                llm
            )

        # Normalize current role
        if "current_role" in raw_data and raw_data["current_role"]:
            normalized["current_role"] = await self.normalize_job_role(
                raw_data["current_role"],
                llm
            )

        # Normalize experience
        if "experience" in raw_data and raw_data["experience"]:
            normalized["experience"] = []
            for exp in raw_data["experience"]:
                normalized_exp = {
                    "company": await self.normalize_company(exp.get("company", ""), llm),
                    "role": await self.normalize_job_role(exp.get("role", ""), llm),
                    "duration": exp.get("duration"),
                    "description": exp.get("description"),
                    "start_date": exp.get("start_date"),
                    "end_date": exp.get("end_date"),
                }
                normalized["experience"].append(normalized_exp)

            # Calculate experience stats
            normalized["experience_stats"] = self.calculate_experience_duration(
                normalized["experience"]
            )
            logging.info(f"Total experience: {normalized['experience_stats']['total_years']}")

        # Normalize education - normalize institution names
        if "education" in raw_data and raw_data["education"]:
            normalized["education"] = []
            for edu in raw_data["education"]:
                normalized_edu = {
                    "institution": await self.normalize_institution(edu.get("institution", ""), llm),
                    "degree": edu.get("degree"),
                    "field_of_study": edu.get("field_of_study"),
                    "start_date": edu.get("start_date"),
                    "end_date": edu.get("end_date"),
                    "grade": edu.get("grade"),
                }
                normalized["education"].append(normalized_edu)
            logging.info(f"Normalized {len(normalized['education'])} education records")

        # Keep other fields as-is
        normalized["certifications"] = raw_data.get("certifications", [])
        normalized["languages"] = raw_data.get("languages", [])
        normalized["interests"] = raw_data.get("interests", [])

        return normalized


# Singleton instance
_normalizer_instance = None

def get_entity_normalizer() -> EntityNormalizer:
    """Get singleton entity normalizer instance."""
    global _normalizer_instance
    if _normalizer_instance is None:
        _normalizer_instance = EntityNormalizer()
    return _normalizer_instance
