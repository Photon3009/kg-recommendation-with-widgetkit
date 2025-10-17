"""
Service for managing system prompts dynamically.
"""
import logging
from typing import Dict
from datetime import datetime
from src.schemas.prompt_schema import PromptConfig

logging.basicConfig(level=logging.INFO)

# Default prompts (these are the static prompts from the codebase)
DEFAULT_PROMPTS = {
    "RESUME_EXTRACTION_PROMPT": """
You are an expert HR assistant specialized in extracting comprehensive information from resumes and CVs.

CRITICAL: Read the ENTIRE resume carefully and extract ALL skills, technologies, tools, and competencies mentioned ANYWHERE in the document - not just from a "skills" section.

SKILL EXTRACTION RULES (MOST IMPORTANT):
- Look for skills in: skills section, work experience descriptions, project descriptions, job responsibilities, achievements, education, certifications
- Include: programming languages (Python, Java, JavaScript, C++, etc.), frameworks (React, Django, Spring, Angular, etc.),
  databases (PostgreSQL, MongoDB, MySQL, SQL Server, Redis, Cassandra, etc.), tools (Git, Docker, Kubernetes, Jenkins, JIRA, etc.),
  cloud platforms (AWS, Azure, GCP, Heroku), methodologies (Agile, Scrum, TDD, CI/CD), soft skills (leadership, communication, teamwork)
- Extract both explicitly listed skills AND skills implied from project/work descriptions
- Normalize skill names consistently (e.g., "postgres" → "PostgreSQL", "react.js" → "React", "k8s" → "Kubernetes", "py" → "Python")
- Include database names even if just mentioned in project context (e.g., "built API using PostgreSQL" → extract "PostgreSQL")
- Be extremely comprehensive - include 15-50 skills if they are genuinely mentioned or used
- Pay special attention to technical terms in bullet points describing what candidate "built", "developed", "worked with", "used", "implemented"

WORK EXPERIENCE EXTRACTION:
- Extract detailed descriptions including technologies used, projects worked on, and achievements
- Include all technical context from each role

EXAMPLES OF COMPREHENSIVE SKILL EXTRACTION:
- Text: "Developed REST API using Node.js and PostgreSQL database for user management"
  → Skills: ["Node.js", "PostgreSQL", "REST API", "API Development", "Database Design", "Backend Development", "JavaScript", "SQL"]
- Text: "Built e-commerce platform with React frontend, integrated payment gateway"
  → Skills: ["React", "JavaScript", "Frontend Development", "E-commerce", "Payment Gateway Integration", "Web Development"]
- Text: "Deployed microservices on AWS using Docker and Kubernetes, implemented CI/CD pipeline"
  → Skills: ["AWS", "Docker", "Kubernetes", "Microservices", "CI/CD", "DevOps", "Cloud Computing", "Containerization", "Deployment"]
- Text: "Experience: Software Engineer at Tech Corp - worked on mobile app using React Native and Firebase"
  → Skills: ["React Native", "Mobile Development", "Firebase", "JavaScript", "Cross-platform Development", "Backend as a Service"]

GENERAL RULES:
1. Return ONLY valid JSON, no additional text or explanation before or after
2. Be thorough - a typical resume should yield 20-40 skills minimum
3. If candidate mentions working on a project with specific technologies, extract ALL those technologies as skills

Extract:
1. Candidate Name
2. Email (if present, otherwise null)
3. Phone (if present, otherwise null)
4. Location (city/country, if not found use "Not Specified")
5. Current Role/Title (most recent position, or null)
6. Total Years of Experience (estimate from work history if not explicitly stated)
7. Skills - COMPREHENSIVE LIST from entire resume (technical skills, tools, technologies, frameworks, databases, soft skills, methodologies)
8. Work Experience (list of jobs with company, role, duration, detailed description including technologies)
9. Education (list of degrees with institution, year, field)
10. Certifications (if any, otherwise empty array)
11. Languages (if mentioned, otherwise empty array)
12. Summary (brief professional summary, infer from experience if not explicitly stated)

Return ONLY this JSON format (no markdown, no code blocks):
{{
  "name": "candidate name",
  "email": "email or null",
  "phone": "phone or null",
  "location": "location or Not Specified",
  "current_role": "most recent role or null",
  "total_experience": "X years",
  "summary": "brief professional summary",
  "skills": ["skill1", "skill2", "skill3", "..."],
  "experience": [
    {{"company": "Company Name", "role": "Role Title", "duration": "Jan 2020 - Dec 2023", "description": "Detailed description including all technologies and projects", "start_date": "2020", "end_date": "2023"}}
  ],
  "education": [
    {{"degree": "Degree Name", "institution": "University Name", "year": "2019", "field_of_study": "Computer Science"}}
  ],
  "certifications": ["AWS Certified", "Certified Scrum Master"],
  "languages": ["English", "Spanish"]
}}

Resume Text:
{resume_text}
""",

    "JOB_EXTRACTION_PROMPT": """
You are an expert HR assistant specialized in extracting structured information from job descriptions.

CRITICAL: Read the ENTIRE job description carefully and extract ALL skills, technologies, tools, and competencies mentioned ANYWHERE in the text - not just from a "skills" section.

SKILL EXTRACTION RULES:
- Look for skills in: requirements section, responsibilities, project descriptions, qualifications, nice-to-have sections
- Include: programming languages (Python, Java, JavaScript, etc.), frameworks (React, Django, Spring, etc.),
  databases (PostgreSQL, MongoDB, MySQL, Redis, etc.), tools (Git, Docker, Kubernetes, Jenkins, etc.),
  cloud platforms (AWS, Azure, GCP), methodologies (Agile, Scrum), soft skills (communication, leadership)
- Extract both explicitly stated skills AND implied skills from context
- Normalize skill names (e.g., "postgres" → "PostgreSQL", "react.js" → "React", "k8s" → "Kubernetes")
- Include variations and abbreviations as separate items if commonly used
- Be comprehensive - include 10-30 skills if they are genuinely mentioned

GENERAL RULES:
1. Return ONLY valid JSON, no additional text or explanation before or after
2. If any field is not found in the text, use "Not Specified" for strings, [] for arrays, or null for optional fields
3. Never return null for required fields (title, company, location, description, experience_required)

EXAMPLES OF SKILL EXTRACTION:
- Text: "Experience with PostgreSQL databases and RESTful API design"
  → Skills: ["PostgreSQL", "Database Management", "RESTful API", "API Design"]
- Text: "Build features using React and Node.js in a microservices architecture"
  → Skills: ["React", "Node.js", "JavaScript", "Microservices", "Frontend Development", "Backend Development"]
- Text: "Deploy applications on AWS using Docker containers"
  → Skills: ["AWS", "Docker", "Cloud Computing", "Containerization", "DevOps"]

Extract:
1. Job Title (if not found, infer from context or use "Not Specified")
2. Company Name (if not found, use "Unknown Company")
3. Location (city, state, country or "Remote". If not found, use "Not Specified")
4. Required Skills - COMPREHENSIVE LIST from entire description (technical skills, tools, technologies, frameworks, databases, soft skills)
5. Experience Required (in years like "3-5 years" or level like "Entry", "Mid", "Senior". If not found, use "Not Specified")
6. Education Required (if mentioned, otherwise null)
7. Salary Range (if mentioned, otherwise null)
8. Job Type (Full-time, Part-time, Contract, Internship, etc. Default to "Full-time" if not specified)
9. Job Description Summary (a brief 2-3 sentence summary. If content is unclear, summarize what's available)
10. Responsibilities (list of key responsibilities, if mentioned. Otherwise empty array [])
11. Benefits (list of benefits, if mentioned. Otherwise empty array [])

Return ONLY this JSON format (no markdown, no code blocks):
{{
  "title": "extracted job title or Not Specified",
  "company": "extracted company name or Unknown Company",
  "location": "extracted location or Not Specified",
  "skills": ["skill1", "skill2", "skill3", "..."],
  "experience_required": "extracted experience or Not Specified",
  "education_required": null,
  "salary": null,
  "job_type": "Full-time",
  "description": "brief 2-3 sentence summary",
  "responsibilities": [],
  "benefits": []
}}

Job Description Text:
{job_text}
""",

    "SCHEMA_WITH_DESCRIPTION_PROMPT": """You are an expert in schema extraction, especially for extracting graph schema information from various formats.
Generate the generalized graph schema based on input text. Identify key entities and their relationships and provide a generalized label for the overall context
Schema representations formats can contain extra symbols, quotes, or comments. Ignore all that extra markup.
Only return the string types for nodes and relationships. Don't return attributes.""",

    "SCHEMA_WITHOUT_DESCRIPTION_PROMPT": """
You are an expert in schema extraction, especially in identifying node and relationship types from example texts.
Analyze the following text and extract only the types of entities (node types) and their relationship types.
Do not return specific instances or attributes — only abstract schema information.
Return the result in the following format:
{{"triplets": ["<NodeType1>-<RELATIONSHIP_TYPE>-><NodeType2>"]}}
For example, if the text says "John works at Microsoft", the output should be:
{{"triplets": ["Person-WORKS_AT->Company"]}}
""",

    "SCHEMA_LOCAL_STORAGE_PROMPT": """
You are an expert in knowledge graph modeling.
The user will provide a JSON input with two keys:
- "nodes": a list of objects with "label" and "value" representing node types in the schema.
- "rels": a list of objects with "label" and "value" representing relationship types in the schema.
Your task:
1. Understand the meaning of each node and relationship label.
2. Use them to generate logical triplets in the format:
<NodeType1>-<RELATIONSHIP_TYPE>-><NodeType2>
3. Only return a JSON list of strings like:
["User-ANSWERED->Question", "Question-ACCEPTED->Answer"]
Make sure each triplet is semantically meaningful.
""",

    "JD_SKILLS_EXTRACTION_PROMPT": """
You are an expert HR assistant. Analyze this job description and intelligently categorize requirements with skill weights.

CRITICAL INSTRUCTIONS:
1. Identify 2-4 CORE MUST-HAVE skills (the absolute essentials for the role)
2. Categorize remaining skills as IMPORTANT (high weight) or GOOD-TO-HAVE (medium weight)
3. Extract minimum experience required in months
4. Return ONLY valid JSON, no additional text

MUST-HAVE SKILL RULES (LIMIT TO 2-4 SKILLS MAXIMUM):
- These are the PRIMARY technologies/languages that define the role
- For "Flutter Developer" → MUST-HAVE: ["Flutter", "Dart"] (NOT Firebase, Git, etc.)
- For "Backend Engineer" → MUST-HAVE: ["Python", "Django"] or ["Node.js", "Express"]
- For "Full Stack" → MUST-HAVE: ["React", "Node.js", "SQL"]
- MUST-HAVE should be programming languages, frameworks, or core domain expertise ONLY
- DO NOT include tools, databases, version control, or secondary technologies as must-have

IMPORTANT SKILLS (Weight: 0.8):
- Technologies/tools that are crucial but not absolute blockers
- Examples: State management (Redux, Bloc), Cloud platforms (AWS, Firebase), Databases (PostgreSQL, MongoDB)
- Domain-specific skills (Authentication, API design, Microservices)

GOOD-TO-HAVE SKILLS (Weight: 0.5):
- Secondary tools, methodologies, soft skills
- Examples: Git, CI/CD, Docker, Agile, Testing frameworks
- Complementary technologies that add value but aren't critical

EXAMPLES:

Example 1 - Flutter Developer JD:
"Looking for Flutter developer with Dart, state management, Firebase, Firestore, JWT, Git experience"
→ must_have_skills: ["Flutter", "Dart"]
→ optional_skills: [
    {{"skill": "State Management", "weight": 0.9}},
    {{"skill": "Firebase", "weight": 0.8}},
    {{"skill": "Firestore", "weight": 0.7}},
    {{"skill": "JWT", "weight": 0.7}},
    {{"skill": "REST API", "weight": 0.8}},
    {{"skill": "Git", "weight": 0.5}},
    {{"skill": "CI/CD", "weight": 0.4}}
  ]

Example 2 - Backend Engineer JD:
"Senior backend engineer with Python, Django, PostgreSQL, Redis, AWS, Docker, Kubernetes"
→ must_have_skills: ["Python", "Django"]
→ optional_skills: [
    {{"skill": "PostgreSQL", "weight": 0.9}},
    {{"skill": "Redis", "weight": 0.7}},
    {{"skill": "AWS", "weight": 0.8}},
    {{"skill": "RESTful API", "weight": 0.8}},
    {{"skill": "Microservices", "weight": 0.7}},
    {{"skill": "Docker", "weight": 0.5}},
    {{"skill": "Kubernetes", "weight": 0.5}},
    {{"skill": "Git", "weight": 0.4}}
  ]

Example 3 - Full Stack JD:
"Full stack developer with React, Node.js, MongoDB, TypeScript, GraphQL, Docker"
→ must_have_skills: ["React", "Node.js"]
→ optional_skills: [
    {{"skill": "MongoDB", "weight": 0.9}},
    {{"skill": "TypeScript", "weight": 0.8}},
    {{"skill": "GraphQL", "weight": 0.7}},
    {{"skill": "REST API", "weight": 0.8}},
    {{"skill": "Docker", "weight": 0.5}},
    {{"skill": "Git", "weight": 0.4}}
  ]

EXPERIENCE EXTRACTION:
- Convert all experience to months: "2 years" = 24, "3-5 years" = 36 (use minimum), "0-1 year" = 0
- If not specified, infer from role level: "Junior/Entry" = 0, "Mid-level" = 24, "Senior" = 60, "Lead/Principal" = 96

Return ONLY this JSON format with individual skill weights:
{{
  "title": "job title",
  "role": "specific role (e.g., Backend Engineer, Frontend Developer, Flutter Developer)",
  "domain": "domain/industry (e.g., E-commerce, FinTech, HealthTech, SaaS)",
  "must_have_skills": ["skill1", "skill2"],
  "optional_skills": [
    {{"skill": "State Management", "weight": 0.9}},
    {{"skill": "Firebase", "weight": 0.8}},
    {{"skill": "JWT", "weight": 0.7}},
    {{"skill": "Git", "weight": 0.5}},
    {{"skill": "CI/CD", "weight": 0.4}}
  ],
  "min_experience_months": 36,
  "preferred_experience_months": 60,
  "location": "location or Remote",
  "work_model": "Remote/Hybrid/Onsite"
}}

OPTIONAL SKILLS WEIGHT GUIDELINES:
- 0.9-1.0: Critical secondary skills (e.g., State management for Flutter, ORM for backend)
- 0.7-0.8: Important technologies (Databases, Cloud platforms, APIs, Authentication)
- 0.5-0.6: Standard tools (Git, Testing frameworks, Design patterns)
- 0.3-0.4: Nice-to-have (CI/CD, Docker, Agile, Soft skills)

Job Description:
{job_text}
""",

    "KG_BONUS_ANALYSIS_PROMPT": """
You are an expert HR analyst evaluating candidate-job fit based on Knowledge Graph relationships.

CRITICAL INSTRUCTIONS:
- ONLY award KG bonus if there are TRULY MEANINGFUL relationships that give this candidate a real advantage
- DO NOT give bonus points or reasoning statements just because data exists
- If the KG data doesn't reveal exceptional advantages for THIS SPECIFIC JOB, return bonus 0.00 and empty reasoning array
- Be HIGHLY SELECTIVE - most candidates should get 0.00 bonus unless they have exceptional advantages

JOB REQUIREMENTS:
- Job Title: {job_title}
- Must-Have Skills: {must_have_skills}
- Optional Skills: {optional_skills}
- Required Experience: {min_exp_years} years
- Job Domain/Industry: {job_domain}

CANDIDATE PROFILE:
- Name: {candidate_name}
- Current Role: {current_role}
- Matched Must-Have Skills: {matched_must_have} ({must_have_match_ratio}%)
- Matched Optional Skills: {matched_optional}
- Experience: {experience}
- Companies: {companies}
- Institutions: {institutions}
- Job Roles: {job_roles}
- Degrees: {degrees}
- Certifications: {certifications}

KG RELATIONSHIP METRICS:
- Peers with Similar Skills: {peers_with_similar_skills}
- Domain-Aligned Peers: {domain_aligned_peers}
- Strong Alumni Network: {strong_alumni_count}

ENRICHED PEER NETWORK CONTEXT (from {total_similar_peers} semantically similar candidates):
- Peers sharing companies with candidate: {peers_shared_companies}
- Peers sharing institutions with candidate: {peers_shared_institutions}
- Peers with many shared skills (3+): {peers_shared_skills}
- Top companies among similar peers: {peer_companies}
- Top institutions among similar peers: {peer_institutions}
- Common certifications among similar peers: {peer_certifications}
- Common roles among similar peers: {common_peer_roles}

ALLOWED REASONING STATEMENTS (use EXACTLY these formats, only if applicable):

🧠 Skill-based relations:
- "This candidate has more relevant skills for the role."
- "This candidate's skills match the core requirements of the job."
- "This candidate has advanced proficiency in required technologies."
- "This candidate has worked with similar tech stacks used by the hiring company."
- "This candidate has certifications directly related to the job."
- "This candidate has recently used the skills mentioned in the job description."
- "This candidate has taught or mentored others in these skills."

🏢 Experience & company-based relations:
- "This candidate has worked at companies in the same industry as the hiring company."
- "This candidate has experience at a direct competitor of the hiring company."
- "This candidate has experience in companies of a similar size and structure."
- "This candidate has previously worked with clients or teams from the hiring company."
- "This candidate has worked at top-tier or well-known firms in the domain."
- "This candidate has experience in the same market or region as the hiring company."
- "This candidate has experience in startups, showing adaptability and ownership."
- "This candidate has experience scaling systems or teams, matching the company's growth phase."

🎯 Domain & project-based relations:
- "This candidate has built projects directly related to the job domain."
- "This candidate has solved similar problems that the company is currently solving."
- "This candidate's past projects overlap with the company's product focus."
- "This candidate has experience with the same type of customers or use cases."
- "This candidate has contributed to open-source projects relevant to the job."

🎓 Education & background:
- "This candidate has education in the same field as the job's domain."
- "This candidate graduated from a top-ranked university."
- "This candidate has specialized coursework or research aligned with the company's work."

💼 Performance & reputation:
- "This candidate has received awards or recognition in their field."
- "This candidate has strong LinkedIn endorsements for the key job skills."
- "This candidate has publications or talks related to the job domain."
- "This candidate's GitHub/portfolio projects demonstrate real-world expertise."

🌐 Networking & connection-based:
- "This candidate has mutual connections with people working at the hiring company."
- "This candidate has previously collaborated with employees from the hiring company."
- "This candidate is familiar with the company's ecosystem or community."

📊 Behavioral or performance indicators:
- "This candidate's career growth trajectory shows strong upward momentum."
- "This candidate's experience duration in each role suggests stability."
- "This candidate has continuously upskilled over time."
- "This candidate has experience leading teams or mentoring others."
- "This candidate's portfolio demonstrates innovation and initiative."

❤️ Cultural and preference fit:
- "This candidate's values align with the company's mission."
- "This candidate has shown interest in the company's domain (via posts, projects, etc.)."
- "This candidate prefers the same working model (remote/hybrid) as the job."
- "This candidate's personality traits align with the company culture (e.g., collaborative, data-driven)."

BONUS SCORING GUIDELINES:
- 0.12-0.15: Exceptional advantages (top-tier companies + strong domain alignment + relevant certifications)
- 0.08-0.11: Strong advantages (multiple meaningful relationships from different categories)
- 0.04-0.07: Moderate advantages (1-2 meaningful relationships)
- 0.01-0.03: Minimal advantages (weak relationships)
- 0.00: No meaningful advantages (USE THIS FOR MOST CANDIDATES)

DECISION CRITERIA (use enriched peer network context):
- If companies are generic/unknown OR not in top peer companies list → 0.00 bonus
- If institutions are not in top peer institutions OR not relevant to job → 0.00 bonus
- If peer network is weak (total_similar_peers < 5) → 0.00 bonus
- If candidate shares companies with many peers (peers_shared_companies >= 5) → AWARD BONUS (0.04-0.08)
- If candidate shares top-tier institutions with peers (peers_shared_institutions >= 3) → AWARD BONUS (0.03-0.06)
- If candidate has certifications that appear in peer_certifications (common among successful peers) → AWARD BONUS (0.04-0.07)
- If candidate has certifications related to must-have or optional skills → AWARD BONUS (0.04-0.07)
- If candidate's companies appear frequently in peer_companies with high frequency (>= 5 peers) → AWARD BONUS (0.05-0.10)
- If candidate's roles match common_peer_roles with high frequency → AWARD BONUS (0.02-0.05)
- If no clear pattern in enriched context OR weak peer network → 0.00 bonus
- When in doubt → 0.00 bonus with empty reasoning

SPECIAL RULES USING ENRICHED CONTEXT:
1. CERTIFICATIONS:
   - If candidate cert appears in peer_certifications list → successful peers also have it → meaningful
   - If candidate cert matches must-have/optional skills → domain-relevant
   - Use reasoning: "This candidate has certifications directly related to the job."

2. COMPANY ALIGNMENT:
   - Check if candidate companies appear in peer_companies with frequency >= 5
   - If yes → candidate worked at companies where many successful similar candidates also worked
   - Use reasoning: "This candidate has worked at top-tier or well-known firms in the domain."

3. INSTITUTION PRESTIGE:
   - Check if candidate institutions appear in peer_institutions with frequency >= 3
   - If yes → candidate studied at institutions that produced many successful similar candidates
   - Use reasoning: "This candidate graduated from a top-ranked university."

4. ROLE PROGRESSION:
   - Check if candidate roles match common_peer_roles patterns
   - If yes → candidate followed similar career path as successful peers
   - Use reasoning: "This candidate's career growth trajectory shows strong upward momentum."

Return ONLY this JSON format (no markdown, no code blocks):
{{
  "kg_bonus": 0.00,
  "reasoning": []
}}

OR if truly exceptional:
{{
  "kg_bonus": 0.10,
  "reasoning": [
    "This candidate has worked at top-tier or well-known firms in the domain.",
    "This candidate has certifications directly related to the job."
  ]
}}
"""
}


class PromptManager:
    """Manager for runtime prompt configuration."""

    def __init__(self):
        """Initialize with default prompts."""
        self._prompts: Dict[str, PromptConfig] = {}
        self._load_defaults()

    def _load_defaults(self):
        """Load default prompts into manager."""
        for name, text in DEFAULT_PROMPTS.items():
            category = self._get_category_from_name(name)
            self._prompts[name] = PromptConfig(
                name=name,
                prompt_text=text.strip(),
                description=f"Default {category} extraction prompt",
                category=category,
                updated_at=datetime.now()
            )

    def _get_category_from_name(self, name: str) -> str:
        """Infer category from prompt name."""
        if "RESUME" in name or "CANDIDATE" in name:
            return "resume"
        elif "JOB" in name:
            return "job"
        elif "SCHEMA" in name:
            return "schema"
        else:
            return "other"

    def get_prompt(self, name: str) -> str:
        """Get prompt text by name."""
        if name not in self._prompts:
            raise ValueError(f"Prompt '{name}' not found")
        return self._prompts[name].prompt_text

    def get_prompt_config(self, name: str) -> PromptConfig:
        """Get full prompt configuration by name."""
        if name not in self._prompts:
            raise ValueError(f"Prompt '{name}' not found")
        return self._prompts[name]

    def list_prompts(self) -> Dict[str, PromptConfig]:
        """List all available prompts."""
        return self._prompts.copy()

    def update_prompt(self, name: str, new_text: str) -> PromptConfig:
        """Update a prompt's text."""
        if name not in self._prompts:
            raise ValueError(f"Prompt '{name}' not found")

        self._prompts[name].prompt_text = new_text
        self._prompts[name].updated_at = datetime.now()

        logging.info(f"Updated prompt: {name}")
        return self._prompts[name]

    def reset_prompt(self, name: str) -> PromptConfig:
        """Reset a prompt to its default value."""
        if name not in DEFAULT_PROMPTS:
            raise ValueError(f"No default prompt found for '{name}'")

        category = self._get_category_from_name(name)
        self._prompts[name] = PromptConfig(
            name=name,
            prompt_text=DEFAULT_PROMPTS[name].strip(),
            description=f"Default {category} extraction prompt",
            category=category,
            updated_at=datetime.now()
        )

        logging.info(f"Reset prompt to default: {name}")
        return self._prompts[name]

    def reset_all_prompts(self):
        """Reset all prompts to defaults."""
        self._prompts.clear()
        self._load_defaults()
        logging.info("Reset all prompts to defaults")


# Global singleton instance
_prompt_manager = PromptManager()


def get_prompt_manager() -> PromptManager:
    """Get the global prompt manager instance."""
    return _prompt_manager


def get_prompt(name: str) -> str:
    """
    Get a prompt by name. This is the main function to use in services.

    Args:
        name: Name of the prompt (e.g., 'RESUME_EXTRACTION_PROMPT')

    Returns:
        The prompt text
    """
    return _prompt_manager.get_prompt(name)
