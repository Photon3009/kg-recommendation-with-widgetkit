"""
Cypher queries for job recommendation system.
"""

# Query to create a Job node
CREATE_JOB_NODE = """
MERGE (j:Job {id: $job_id})
SET j.title = $title,
    j.company = $company,
    j.location = $location,
    j.experienceRequired = $experience_required,
    j.salary = $salary,
    j.description = $description,
    j.jobType = $job_type,
    j.educationRequired = $education_required,
    j.status = $status,
    j.fileName = $file_name,
    j.fileSize = $file_size,
    j.fileSource = $file_source,
    j.url = $url,
    j.createdAt = $created_at,
    j.updatedAt = $updated_at,
    j.model = $model,
    j.nodeCount = $node_count,
    j.relationshipCount = $relationship_count,
    j.embedding = $embedding
RETURN j.id AS job_id
"""

# Query to create a Candidate node
CREATE_CANDIDATE_NODE = """
MERGE (c:Candidate {id: $candidate_id})
SET c.name = $name,
    c.email = $email,
    c.phone = $phone,
    c.location = $location,
    c.currentRole = $current_role,
    c.totalExperience = $total_experience,
    c.summary = $summary,
    c.status = $status,
    c.fileName = $file_name,
    c.fileSize = $file_size,
    c.fileSource = $file_source,
    c.url = $url,
    c.createdAt = $created_at,
    c.updatedAt = $updated_at,
    c.model = $model,
    c.nodeCount = $node_count,
    c.relationshipCount = $relationship_count,
    c.embedding = $embedding
RETURN c.id AS candidate_id
"""

# Query to create or merge a Skill node
CREATE_SKILL_NODE = """
MERGE (s:Skill {name: $skill_name})
ON CREATE SET s.id = $skill_id,
              s.category = $category,
              s.embedding = $embedding,
              s.createdAt = datetime()
RETURN s.id AS skill_id, s.name AS skill_name
"""

# Query to create REQUIRES_SKILL relationship (Job -> Skill)
CREATE_JOB_SKILL_RELATIONSHIP = """
MATCH (j:Job {id: $job_id})
MATCH (s:Skill {name: $skill_name})
MERGE (j)-[r:REQUIRES_SKILL]->(s)
ON CREATE SET r.importance = $importance,
              r.createdAt = datetime()
RETURN r
"""

# Query to create HAS_SKILL relationship (Candidate -> Skill)
CREATE_CANDIDATE_SKILL_RELATIONSHIP = """
MATCH (c:Candidate {id: $candidate_id})
MATCH (s:Skill {name: $skill_name})
MERGE (c)-[r:HAS_SKILL]->(s)
ON CREATE SET r.proficiency = $proficiency,
              r.yearsOfExperience = $years,
              r.createdAt = datetime()
RETURN r
"""

# Query to create Experience node and relationship
CREATE_EXPERIENCE_NODE = """
MATCH (c:Candidate {id: $candidate_id})
CREATE (e:Experience {
    id: $experience_id,
    company: $company,
    role: $role,
    duration: $duration,
    description: $description,
    startDate: $start_date,
    endDate: $end_date
})
MERGE (c)-[r:HAS_EXPERIENCE]->(e)
RETURN e.id AS experience_id
"""

# Query to create Education node and relationship
CREATE_EDUCATION_NODE = """
MATCH (c:Candidate {id: $candidate_id})
CREATE (e:Education {
    id: $education_id,
    degree: $degree,
    institution: $institution,
    year: $year,
    fieldOfStudy: $field_of_study
})
MERGE (c)-[r:HAS_EDUCATION]->(e)
RETURN e.id AS education_id
"""

# Main recommendation query: Find matching jobs for a candidate
GET_JOB_RECOMMENDATIONS = """
MATCH (c:Candidate {id: $candidateId})
MATCH (j:Job)
WHERE j.status = 'Completed' OR j.status = 'New'

// Get candidate skills
OPTIONAL MATCH (c)-[:HAS_SKILL]->(cs:Skill)
WITH c, j, collect(DISTINCT cs.name) AS candidateSkills

// Get job required skills
OPTIONAL MATCH (j)-[:REQUIRES_SKILL]->(js:Skill)
WITH c, j, candidateSkills, collect(DISTINCT js.name) AS jobSkills

// Calculate skill match
WITH c, j, candidateSkills, jobSkills,
     [skill IN candidateSkills WHERE skill IN jobSkills] AS matchedSkills,
     [skill IN jobSkills WHERE NOT skill IN candidateSkills] AS missingSkills,
     CASE
       WHEN size(jobSkills) > 0 THEN toFloat(size([skill IN candidateSkills WHERE skill IN jobSkills])) / size(jobSkills)
       ELSE 0.0
     END AS skillScore

// Calculate experience match
WITH c, j, candidateSkills, jobSkills, matchedSkills, missingSkills, skillScore,
     coalesce(c.totalExperience, '0') AS candExpStr,
     coalesce(j.experienceRequired, '0') AS jobExpStr

// Extract numeric years from experience strings
WITH c, j, candidateSkills, jobSkills, matchedSkills, missingSkills, skillScore, candExpStr, jobExpStr,
     CASE
       WHEN candExpStr =~ '.*[0-9]+.*' THEN toInteger(split(candExpStr, ' ')[0])
       ELSE 0
     END AS candExpYears,
     CASE
       WHEN jobExpStr =~ '.*[0-9]+.*' THEN toInteger(split(jobExpStr, '-')[0])
       WHEN jobExpStr =~ '.*[0-9]+.*' THEN toInteger(split(jobExpStr, ' ')[0])
       ELSE 0
     END AS jobExpYears

WITH c, j, matchedSkills, missingSkills, skillScore, candExpYears, jobExpYears,
     CASE
       WHEN candExpYears >= jobExpYears THEN 1.0
       WHEN candExpYears >= jobExpYears * 0.7 THEN 0.7
       WHEN candExpYears >= jobExpYears * 0.5 THEN 0.5
       ELSE 0.3
     END AS experienceScore,
     CASE
       WHEN candExpYears >= jobExpYears THEN true
       ELSE false
     END AS experienceMatch

// Calculate location match
WITH c, j, matchedSkills, missingSkills, skillScore, experienceScore, experienceMatch, candExpYears, jobExpYears,
     CASE
       WHEN toLower(c.location) = toLower(j.location) OR toLower(j.location) CONTAINS 'remote' THEN 1.0
       WHEN toLower(c.location) CONTAINS toLower(split(j.location, ',')[0]) THEN 0.7
       ELSE 0.0
     END AS locationScore,
     CASE
       WHEN toLower(c.location) = toLower(j.location) OR toLower(j.location) CONTAINS 'remote' THEN true
       ELSE false
     END AS locationMatch

// Calculate overall score (weighted)
WITH j, matchedSkills, missingSkills, skillScore, experienceScore, experienceMatch, locationScore, locationMatch, candExpYears, jobExpYears,
     (skillScore * 0.50 + experienceScore * 0.30 + locationScore * 0.15 + 0.05) AS overallScore

// Filter by minimum score
WHERE overallScore >= $minScore

RETURN
    j.id AS jobId,
    j.title AS title,
    j.company AS company,
    j.location AS location,
    j.experienceRequired AS experienceRequired,
    j.salary AS salary,
    j.jobType AS jobType,
    j.description AS description,
    j.createdAt AS createdAt,
    overallScore,
    matchedSkills,
    missingSkills,
    skillScore,
    experienceMatch,
    experienceScore,
    locationMatch,
    locationScore

ORDER BY overallScore DESC
LIMIT $topK
"""

# Query to find matching candidates for a job (for recruiters)
GET_CANDIDATE_RECOMMENDATIONS = """
MATCH (j:Job {id: $jobId})

// Get job required skills
OPTIONAL MATCH (j)-[:REQUIRES_SKILL]->(js:Skill)
WITH j, collect(DISTINCT js.name) AS jobSkills

// SMART FILTERING: Prefer candidates with matching skills, but include all if no matches
OPTIONAL MATCH (j)-[:REQUIRES_SKILL]->(requiredSkill:Skill)<-[:HAS_SKILL]-(matchedCandidate:Candidate)
WITH j, jobSkills, collect(DISTINCT matchedCandidate) AS matchedCandidates

// If we have skill matches, use them; otherwise get all candidates with skills
WITH j, jobSkills, matchedCandidates,
     CASE WHEN size(matchedCandidates) > 0 THEN matchedCandidates
          ELSE [(c:Candidate)-[:HAS_SKILL]->(:Skill) | c]
     END AS candidates

UNWIND candidates AS c
WITH DISTINCT j, jobSkills, c
WHERE c.name IS NOT NULL

// Get all candidate skills (not just matched ones)
OPTIONAL MATCH (c)-[:HAS_SKILL]->(cs:Skill)
WITH j, c, jobSkills, collect(DISTINCT cs.name) AS candidateSkills

// Get candidate's companies for reasoning
OPTIONAL MATCH (c)-[:WORKED_AT]->(comp:Company)
WITH j, c, jobSkills, candidateSkills, collect(DISTINCT comp.name) AS companies

// Get candidate's institutions for reasoning
OPTIONAL MATCH (c)-[:STUDIED_AT]->(inst:Institution)
WITH j, c, jobSkills, candidateSkills, companies, collect(DISTINCT inst.name) AS institutions

// Get candidate's job roles for reasoning
OPTIONAL MATCH (c)-[:HAS_ROLE]->(jr:JobRole)
WITH j, c, jobSkills, candidateSkills, companies, institutions, collect(DISTINCT jr.name) AS jobRoles

// Get candidate's location details
OPTIONAL MATCH (c)-[:LOCATED_IN]->(loc:Location)
WITH j, c, jobSkills, candidateSkills, companies, institutions, jobRoles,
     COALESCE(loc.name, c.location) AS candidateLocation

// ========== KNOWLEDGE GRAPH RELATIONSHIP INSIGHTS ==========
// 1. Find candidates who worked at SAME companies as others with matching skills
OPTIONAL MATCH (c)-[:WORKED_AT]->(comp:Company)<-[:WORKED_AT]-(peer:Candidate)-[:HAS_SKILL]->(peerSkill:Skill)
WHERE peerSkill.name IN jobSkills AND peer.id <> c.id
WITH j, c, jobSkills, candidateSkills, companies, institutions, jobRoles, candidateLocation,
     collect(DISTINCT {company: comp.name, similarCandidates: count(DISTINCT peer)}) AS companyNetwork

// 2. Find candidates from SAME institution as others with matching skills
OPTIONAL MATCH (c)-[:STUDIED_AT]->(inst:Institution)<-[:STUDIED_AT]-(peer:Candidate)-[:HAS_SKILL]->(peerSkill:Skill)
WHERE peerSkill.name IN jobSkills AND peer.id <> c.id
WITH j, c, jobSkills, candidateSkills, companies, institutions, jobRoles, candidateLocation, companyNetwork,
     collect(DISTINCT {institution: inst.name, similarCandidates: count(DISTINCT peer)}) AS institutionNetwork

// 3. Find companies in SAME industry (candidates with matching skills work there)
OPTIONAL MATCH (c)-[:HAS_SKILL]->(skill:Skill)<-[:HAS_SKILL]-(peer:Candidate)-[:WORKED_AT]->(peerComp:Company)
WHERE skill.name IN jobSkills AND peer.id <> c.id AND peerComp.name <> companies[0]
WITH j, c, jobSkills, candidateSkills, companies, institutions, jobRoles, candidateLocation, companyNetwork, institutionNetwork,
     collect(DISTINCT peerComp.name)[0..3] AS industryCompanies

// 4. Find local talent pool strength (same location + matching skills)
OPTIONAL MATCH (c)-[:LOCATED_IN]->(:Location)<-[:LOCATED_IN]-(peer:Candidate)-[:HAS_SKILL]->(peerSkill:Skill)
WHERE peerSkill.name IN jobSkills AND peer.id <> c.id
WITH j, c, jobSkills, candidateSkills, companies, institutions, jobRoles, candidateLocation, companyNetwork, institutionNetwork, industryCompanies,
     count(DISTINCT peer) AS localTalentPoolSize

// 5. Find role progression path (held roles similar to job requirements)
OPTIONAL MATCH (c)-[:HAS_ROLE]->(role:JobRole)<-[:HAS_ROLE]-(peer:Candidate)-[:HAS_SKILL]->(peerSkill:Skill)
WHERE peerSkill.name IN jobSkills AND peer.id <> c.id
WITH j, c, jobSkills, candidateSkills, companies, institutions, jobRoles, candidateLocation, companyNetwork, institutionNetwork, industryCompanies, localTalentPoolSize,
     count(DISTINCT peer) AS rolePathStrength

// Calculate KG relationship scores and insights
WITH j, c, jobSkills, candidateSkills, companies, institutions, jobRoles, candidateLocation, companyNetwork, institutionNetwork, industryCompanies, localTalentPoolSize, rolePathStrength,
     // Company network strength: worked at companies that produced successful candidates
     CASE
       WHEN size([cn IN companyNetwork WHERE cn.similarCandidates > 2]) > 0 THEN 0.15
       WHEN size([cn IN companyNetwork WHERE cn.similarCandidates > 0]) > 0 THEN 0.10
       ELSE 0.0
     END AS companyNetworkScore,
     // Institution network strength: studied at institutions with strong alumni
     CASE
       WHEN size([isn IN institutionNetwork WHERE isn.similarCandidates > 5]) > 0 THEN 0.10
       WHEN size([isn IN institutionNetwork WHERE isn.similarCandidates > 0]) > 0 THEN 0.05
       ELSE 0.0
     END AS institutionNetworkScore,
     // Industry clustering: similar career trajectory
     CASE WHEN size(industryCompanies) > 0 THEN 0.05 ELSE 0.0 END AS industryClusterScore,
     // Local talent strength: part of strong local network
     CASE
       WHEN localTalentPoolSize > 5 THEN 0.05
       WHEN localTalentPoolSize > 0 THEN 0.03
       ELSE 0.0
     END AS localNetworkScore,
     // Role progression strength
     CASE WHEN rolePathStrength > 0 THEN 0.03 ELSE 0.0 END AS roleProgressionScore,
     // KG insights for reasoning
     [
       CASE WHEN size([cn IN companyNetwork WHERE cn.similarCandidates > 0]) > 0
            THEN 'Worked at ' + [cn IN companyNetwork WHERE cn.similarCandidates > 0][0].company +
                 ' (company with ' + toString([cn IN companyNetwork WHERE cn.similarCandidates > 0][0].similarCandidates) +
                 ' similar successful candidates)'
            ELSE '' END,
       CASE WHEN size([isn IN institutionNetwork WHERE isn.similarCandidates > 0]) > 0
            THEN 'Studied at ' + [isn IN institutionNetwork WHERE isn.similarCandidates > 0][0].institution +
                 ' (institution with strong alumni network in this domain)'
            ELSE '' END,
       CASE WHEN size(industryCompanies) > 0
            THEN 'Career trajectory through companies like: ' + reduce(s = '', c IN industryCompanies | s + c + ', ')
            ELSE '' END,
       CASE WHEN localTalentPoolSize > 3
            THEN 'Part of strong local talent pool (' + toString(localTalentPoolSize) + ' similar candidates in area)'
            ELSE '' END,
       CASE WHEN rolePathStrength > 0
            THEN 'Has role progression similar to ' + toString(rolePathStrength) + ' successful candidates'
            ELSE '' END
     ] AS kgInsights

// Calculate skill match with details
WITH j, c, jobSkills, candidateSkills, companies, institutions, jobRoles, candidateLocation,
     companyNetwork, institutionNetwork, industryCompanies, localTalentPoolSize,
     companyNetworkScore, institutionNetworkScore, industryClusterScore, localNetworkScore, roleProgressionScore,
     [insight IN kgInsights WHERE insight <> ''] AS kgInsights,
     [skill IN candidateSkills WHERE skill IN jobSkills] AS matchedSkills,
     [skill IN candidateSkills WHERE NOT skill IN jobSkills] AS additionalSkills,
     [skill IN jobSkills WHERE NOT skill IN candidateSkills] AS missingSkills,
     CASE
       WHEN size(jobSkills) > 0 THEN toFloat(size([skill IN candidateSkills WHERE skill IN jobSkills])) / size(jobSkills)
       ELSE 0.0
     END AS skillScore

// Calculate experience match using new experience fields
WITH j, c, matchedSkills, additionalSkills, missingSkills, skillScore, companies, institutions, jobRoles, candidateLocation,
     COALESCE(c.totalExperienceMonths, 0) AS candExpMonths,
     COALESCE(c.fulltimeExperienceMonths, 0) AS fulltimeExpMonths,
     COALESCE(c.internshipExperienceMonths, 0) AS internshipExpMonths,
     coalesce(j.experienceRequired, '0') AS jobExpStr

WITH j, c, matchedSkills, additionalSkills, missingSkills, skillScore, companies, institutions, jobRoles, candidateLocation,
     candExpMonths, fulltimeExpMonths, internshipExpMonths,
     CASE
       WHEN jobExpStr =~ '.*[0-9]+.*' THEN toInteger(split(jobExpStr, '-')[0]) * 12
       ELSE 0
     END AS jobExpMonths

WITH j, c, matchedSkills, additionalSkills, missingSkills, skillScore, companies, institutions, jobRoles, candidateLocation,
     candExpMonths, fulltimeExpMonths, internshipExpMonths, jobExpMonths,
     CASE
       WHEN fulltimeExpMonths >= jobExpMonths THEN 1.0
       WHEN fulltimeExpMonths >= jobExpMonths * 0.7 THEN 0.8
       WHEN fulltimeExpMonths >= jobExpMonths * 0.5 THEN 0.6
       WHEN (fulltimeExpMonths + internshipExpMonths) >= jobExpMonths THEN 0.5
       ELSE 0.3
     END AS experienceScore,
     CASE
       WHEN fulltimeExpMonths >= jobExpMonths THEN true
       ELSE false
     END AS experienceMatch

// Calculate location match using hierarchical locations
WITH j, c, matchedSkills, additionalSkills, missingSkills, skillScore, companies, institutions, jobRoles,
     candidateLocation, experienceScore, experienceMatch, candExpMonths, fulltimeExpMonths,
     CASE
       WHEN toLower(candidateLocation) = toLower(j.location) THEN 1.0
       WHEN toLower(j.location) CONTAINS 'remote' OR toLower(candidateLocation) = 'remote' THEN 0.9
       WHEN toLower(candidateLocation) CONTAINS toLower(split(j.location, ',')[0]) THEN 0.7
       WHEN toLower(split(candidateLocation, ',')[0]) = toLower(split(j.location, ',')[0]) THEN 0.6
       ELSE 0.2
     END AS locationScore,
     CASE
       WHEN toLower(candidateLocation) = toLower(j.location) OR toLower(j.location) CONTAINS 'remote' THEN true
       ELSE false
     END AS locationMatch

// Build reasoning for why candidate is a good match (including KG insights)
WITH c, matchedSkills, additionalSkills, missingSkills, skillScore, experienceScore, experienceMatch,
     locationScore, locationMatch, companies, institutions, jobRoles, candidateLocation,
     candExpMonths, fulltimeExpMonths, kgInsights,
     companyNetworkScore, institutionNetworkScore, industryClusterScore, localNetworkScore, roleProgressionScore,
     // Calculate total KG relationship bonus
     (companyNetworkScore + institutionNetworkScore + industryClusterScore + localNetworkScore + roleProgressionScore) AS kgRelationshipBonus,
     // New overall score with KG relationships (max 38% bonus from KG)
     (skillScore * 0.40 + experienceScore * 0.25 + locationScore * 0.10 +
      companyNetworkScore + institutionNetworkScore + industryClusterScore + localNetworkScore + roleProgressionScore + 0.05) AS overallScore,
     [
       CASE WHEN size(matchedSkills) > 0
            THEN 'Has ' + toString(size(matchedSkills)) + '/' + toString(size(matchedSkills) + size(missingSkills)) + ' required skills: ' +
                 reduce(s = '', skill IN matchedSkills[0..3] | s + skill + ', ')
            ELSE '' END,
       CASE WHEN experienceMatch
            THEN 'Has ' + toString(fulltimeExpMonths / 12) + '+ years experience (meets requirement)'
            WHEN fulltimeExpMonths > 0
            THEN 'Has ' + toString(fulltimeExpMonths / 12) + ' years experience'
            ELSE '' END,
       CASE WHEN locationMatch
            THEN 'Located in ' + candidateLocation + ' (matches job location)'
            WHEN candidateLocation IS NOT NULL
            THEN 'Located in ' + candidateLocation
            ELSE '' END,
       CASE WHEN size(companies) > 0
            THEN 'Previously worked at: ' + companies[0]
            ELSE '' END,
       CASE WHEN size(institutions) > 0
            THEN 'Studied at: ' + institutions[0]
            ELSE '' END,
       CASE WHEN size(additionalSkills) > 0
            THEN 'Additional skills: ' + reduce(s = '', skill IN additionalSkills[0..3] | s + skill + ', ')
            ELSE '' END
     ] AS basicReasons

// Filter by minimum score
WHERE overallScore >= $minScore

RETURN
    c.id AS candidateId,
    c.name AS name,
    c.currentRole AS currentRole,
    candidateLocation AS location,
    CASE
      WHEN fulltimeExpMonths >= 12 THEN toString(fulltimeExpMonths / 12) + ' years'
      ELSE toString(fulltimeExpMonths) + ' months'
    END AS totalExperience,
    c.email AS email,
    overallScore,
    matchedSkills,
    additionalSkills,
    missingSkills,
    skillScore,
    experienceMatch,
    experienceScore,
    locationMatch,
    locationScore,
    companies,
    institutions,
    jobRoles,
    // Combine basic reasons + KG insights
    [reason IN basicReasons WHERE reason <> ''] + kgInsights AS reasons,
    // KG relationship scores for breakdown
    companyNetworkScore,
    institutionNetworkScore,
    industryClusterScore,
    localNetworkScore,
    roleProgressionScore,
    kgRelationshipBonus

ORDER BY overallScore DESC, size(matchedSkills) DESC
LIMIT $topK
"""

# Query to get all jobs
GET_ALL_JOBS = """
MATCH (j:Job)
WHERE j.status IS NOT NULL
OPTIONAL MATCH (j)-[:REQUIRES_SKILL]->(s:Skill)
WITH j, collect(DISTINCT s.name) AS skills
RETURN
    j.id AS id,
    j.title AS title,
    j.company AS company,
    j.location AS location,
    j.experienceRequired AS experienceRequired,
    j.salary AS salary,
    j.jobType AS jobType,
    j.description AS description,
    j.status AS status,
    j.createdAt AS createdAt,
    j.updatedAt AS updatedAt,
    j.nodeCount AS nodeCount,
    j.relationshipCount AS relationshipCount,
    skills
ORDER BY j.createdAt DESC
SKIP $skip
LIMIT $limit
"""

# Query to get a single job by ID
GET_JOB_BY_ID = """
MATCH (j:Job {id: $jobId})
OPTIONAL MATCH (j)-[:REQUIRES_SKILL]->(s:Skill)
WITH j, collect(DISTINCT s.name) AS skills
RETURN
    j.id AS id,
    j.title AS title,
    j.company AS company,
    j.location AS location,
    j.experienceRequired AS experienceRequired,
    j.salary AS salary,
    j.jobType AS jobType,
    j.description AS description,
    j.status AS status,
    j.fileName AS fileName,
    j.fileSize AS fileSize,
    j.fileSource AS fileSource,
    j.createdAt AS createdAt,
    j.updatedAt AS updatedAt,
    j.nodeCount AS nodeCount,
    j.relationshipCount AS relationshipCount,
    skills
"""

# Query to get a single candidate by ID
GET_CANDIDATE_BY_ID = """
MATCH (c:Candidate {id: $candidateId})
OPTIONAL MATCH (c)-[:HAS_SKILL]->(s:Skill)
OPTIONAL MATCH (c)-[:WORKED_AT]->(comp:Company)
OPTIONAL MATCH (c)-[:STUDIED_AT]->(inst:Institution)
OPTIONAL MATCH (c)-[:LOCATED_IN]->(loc:Location)
WITH c,
     collect(DISTINCT s.name) AS skills,
     collect(DISTINCT {company: comp.name, role: '', duration: '', description: ''}) AS experience,
     collect(DISTINCT {degree: '', institution: inst.name, year: '', fieldOfStudy: ''}) AS education,
     COALESCE(loc.name, c.location) AS location
RETURN
    c.id AS id,
    c.name AS name,
    c.email AS email,
    c.phone AS phone,
    location AS location,
    c.currentRole AS currentRole,
    CASE
      WHEN c.totalExperienceMonths >= 12 THEN toString(c.totalExperienceMonths / 12) + ' years'
      WHEN c.totalExperienceMonths > 0 THEN toString(c.totalExperienceMonths) + ' months'
      ELSE '0 years'
    END AS totalExperience,
    c.summary AS summary,
    'Completed' AS status,
    '' AS fileName,
    0 AS fileSize,
    'KG' AS fileSource,
    c.createdAt AS createdAt,
    c.updatedAt AS updatedAt,
    1 AS nodeCount,
    size(skills) AS relationshipCount,
    skills,
    experience,
    education
"""

# Query to get all candidates
GET_ALL_CANDIDATES = """
MATCH (c:Candidate)
WHERE c.name IS NOT NULL
OPTIONAL MATCH (c)-[:HAS_SKILL]->(s:Skill)
WITH c, collect(DISTINCT s.name) AS skills
OPTIONAL MATCH (c)-[:LOCATED_IN]->(loc:Location)
WITH c, skills, COALESCE(loc.name, c.location) AS location
RETURN
    c.id AS id,
    c.name AS name,
    c.email AS email,
    c.phone AS phone,
    location AS location,
    c.currentRole AS currentRole,
    CASE
      WHEN c.totalExperienceMonths >= 12 THEN toString(c.totalExperienceMonths / 12) + ' years'
      WHEN c.totalExperienceMonths > 0 THEN toString(c.totalExperienceMonths) + ' months'
      ELSE c.totalExperience
    END AS totalExperience,
    'Completed' AS status,
    c.createdAt AS createdAt,
    c.updatedAt AS updatedAt,
    1 AS nodeCount,
    size(skills) AS relationshipCount,
    skills
ORDER BY c.updatedAt DESC
SKIP $skip
LIMIT $limit
"""

# Query to count total jobs
COUNT_JOBS = """
MATCH (j:Job)
RETURN count(j) AS total
"""

# Query to count total candidates
COUNT_CANDIDATES = """
MATCH (c:Candidate)
RETURN count(c) AS total
"""

# Query to delete a job
DELETE_JOB = """
MATCH (j:Job {id: $jobId})
OPTIONAL MATCH (j)-[r]-()
DELETE r, j
"""

# Query to delete a candidate
DELETE_CANDIDATE = """
MATCH (c:Candidate {id: $candidateId})
OPTIONAL MATCH (c)-[r]-()
DELETE r, c
"""

# Query to get recommendation statistics
GET_RECOMMENDATION_STATS = """
MATCH (j:Job)
WITH count(j) AS totalJobs

MATCH (c:Candidate)
WITH totalJobs, count(c) AS totalCandidates

MATCH (s:Skill)
WITH totalJobs, totalCandidates, count(s) AS totalSkills

MATCH (j:Job)-[:REQUIRES_SKILL]->(s:Skill)
WITH totalJobs, totalCandidates, totalSkills,
     toFloat(count(s)) / totalJobs AS avgSkillsPerJob

MATCH (c:Candidate)-[:HAS_SKILL]->(s:Skill)
WITH totalJobs, totalCandidates, totalSkills, avgSkillsPerJob,
     toFloat(count(s)) / totalCandidates AS avgSkillsPerCandidate

// Get top demanded skills
MATCH (j:Job)-[:REQUIRES_SKILL]->(s:Skill)
WITH totalJobs, totalCandidates, totalSkills, avgSkillsPerJob, avgSkillsPerCandidate,
     s.name AS skill, count(j) AS jobCount
ORDER BY jobCount DESC
LIMIT 10
WITH totalJobs, totalCandidates, totalSkills, avgSkillsPerJob, avgSkillsPerCandidate,
     collect({skill: skill, count: jobCount}) AS topSkills

// Get top locations
MATCH (j:Job)
WITH totalJobs, totalCandidates, totalSkills, avgSkillsPerJob, avgSkillsPerCandidate, topSkills,
     j.location AS location, count(j) AS jobCount
ORDER BY jobCount DESC
LIMIT 10

RETURN
    totalJobs,
    totalCandidates,
    totalSkills,
    round(avgSkillsPerJob * 100) / 100 AS avgSkillsPerJob,
    round(avgSkillsPerCandidate * 100) / 100 AS avgSkillsPerCandidate,
    topSkills AS topDemandedSkills,
    collect({location: location, count: jobCount}) AS topLocations
"""
