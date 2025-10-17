"""
Intelligent recommendation queries with rule-based filtering and comprehensive KG relationship analysis.
"""

# New intelligent candidate recommendation query
GET_INTELLIGENT_CANDIDATE_RECOMMENDATIONS = """
// ========== STEP 1: GET JOB REQUIREMENTS ==========
MATCH (j:Job {id: $jobId})

// Get job's must-have and optional skills
OPTIONAL MATCH (j)-[:REQUIRES_SKILL {importance: 'must_have'}]->(mustHaveSkill:Skill)
WITH j, collect(DISTINCT mustHaveSkill.name) AS mustHaveSkills

OPTIONAL MATCH (j)-[:REQUIRES_SKILL {importance: 'optional'}]->(optionalSkill:Skill)
WITH j, mustHaveSkills, collect(DISTINCT optionalSkill.name) AS optionalSkills

// Combine all job skills for broader matching
WITH j, mustHaveSkills, optionalSkills,
     mustHaveSkills + optionalSkills AS allJobSkills,
     COALESCE(j.minExperienceMonths, 0) AS minExpRequired

// ========== STEP 2: FILTER CANDIDATES (RULE-BASED) ==========
// RULE 1: Must have at least 70% of must-have skills OR 50% if they have strong optional skills
MATCH (c:Candidate)
WHERE c.name IS NOT NULL

// Get candidate's skills
OPTIONAL MATCH (c)-[:HAS_SKILL]->(cs:Skill)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c,
     collect(DISTINCT cs.name) AS candidateSkills

// Calculate must-have skill match
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     [skill IN candidateSkills WHERE skill IN mustHaveSkills] AS matchedMustHave,
     [skill IN candidateSkills WHERE skill IN optionalSkills] AS matchedOptional,
     CASE
       WHEN size(mustHaveSkills) > 0 THEN toFloat(size([skill IN candidateSkills WHERE skill IN mustHaveSkills])) / size(mustHaveSkills)
       ELSE 1.0
     END AS mustHaveMatchRatio,
     CASE
       WHEN size(optionalSkills) > 0 THEN toFloat(size([skill IN candidateSkills WHERE skill IN optionalSkills])) / size(optionalSkills)
       ELSE 0.0
     END AS optionalMatchRatio

// RULE 2: Check experience requirement (must be at least 60% of required)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio,
     COALESCE(c.fulltimeExperienceMonths, c.totalExperienceMonths, 0) AS candExpMonths

// FILTER: Apply rules
WHERE (mustHaveMatchRatio >= 0.70 OR (mustHaveMatchRatio >= 0.50 AND optionalMatchRatio >= 0.40))
  AND (candExpMonths >= (minExpRequired * 0.6))

// ========== STEP 3: COLLECT CANDIDATE CONTEXT ==========
// Get candidate's companies
OPTIONAL MATCH (c)-[:WORKED_AT]->(comp:Company)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     collect(DISTINCT comp.name) AS candidateCompanies

// Get candidate's institutions
OPTIONAL MATCH (c)-[:STUDIED_AT]->(inst:Institution)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, collect(DISTINCT inst.name) AS candidateInstitutions

// Get candidate's job roles
OPTIONAL MATCH (c)-[:HAS_ROLE]->(jr:JobRole)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, collect(DISTINCT jr.name) AS candidateRoles

// Get candidate's degrees
OPTIONAL MATCH (c)-[:HAS_DEGREE]->(deg:Degree)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles,
     collect(DISTINCT deg.name) AS candidateDegrees

// Get candidate's location
OPTIONAL MATCH (c)-[:LOCATED_IN]->(loc:Location)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees,
     COALESCE(loc.name, c.location) AS candidateLocation

// ========== STEP 4: KG RELATIONSHIP ANALYSIS ==========

// 🧠 1. SKILL-BASED RELATIONS
// 1.1: Advanced proficiency - has certifications for required skills
OPTIONAL MATCH (c)-[:HAS_CERTIFICATION]->(cert:Certification)
WHERE cert.name IN allJobSkills OR ANY(skill IN allJobSkills WHERE toLower(cert.name) CONTAINS toLower(skill))
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     count(DISTINCT cert) AS relevantCertifications

// 1.2: Similar tech stack - worked at companies using similar skills
OPTIONAL MATCH (c)-[:WORKED_AT]->(comp:Company)<-[:WORKED_AT]-(peer:Candidate)-[:HAS_SKILL]->(peerSkill:Skill)
WHERE peerSkill.name IN allJobSkills AND peer.id <> c.id
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications,
     count(DISTINCT peer) AS peersWithSimilarSkills,
     collect(DISTINCT {company: comp.name, peers: count(DISTINCT peer)})[0..3] AS techStackCompanies

// 🏢 2. EXPERIENCE & COMPANY-BASED RELATIONS
// 2.1: Same industry experience - count candidates with similar skills from these companies
OPTIONAL MATCH (c)-[:WORKED_AT]->(comp:Company)<-[:WORKED_AT]-(industryPeer:Candidate)-[:HAS_SKILL]->(iPeerSkill:Skill)
WHERE iPeerSkill.name IN allJobSkills AND industryPeer.id <> c.id
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies,
     count(DISTINCT comp) AS sameIndustryCompanies,
     collect(DISTINCT comp.name)[0..3] AS industryCompanyNames

// 2.2: Top-tier companies - check if worked at well-known firms
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies, industryCompanyNames,
     [comp IN candidateCompanies WHERE comp IN ['Google', 'Microsoft', 'Amazon', 'Facebook', 'Meta', 'Apple', 'Netflix', 'Adobe', 'Uber', 'Airbnb', 'Tesla', 'SpaceX']] AS topTierCompanies

// 🎯 3. DOMAIN & PROJECT-BASED RELATIONS
// 3.1: Domain alignment - has same skills as job + similar role
OPTIONAL MATCH (c)-[:HAS_ROLE]->(role:JobRole)<-[:HAS_ROLE]-(domainPeer:Candidate)-[:HAS_SKILL]->(dPeerSkill:Skill)
WHERE dPeerSkill.name IN allJobSkills AND domainPeer.id <> c.id
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies,
     count(DISTINCT domainPeer) AS domainAlignedPeers

// 🎓 4. EDUCATION & BACKGROUND
// 4.1: Top-tier education
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers,
     [inst IN candidateInstitutions WHERE inst IN ['MIT', 'Stanford', 'Harvard', 'IIT', 'IIT Delhi', 'IIT Bombay', 'IIT Madras', 'IIT Kanpur', 'NIT', 'BITS Pilani', 'Carnegie Mellon', 'UC Berkeley']] AS topTierInstitutions

// 4.2: Strong alumni network - institution with many successful candidates
OPTIONAL MATCH (c)-[:STUDIED_AT]->(inst:Institution)<-[:STUDIED_AT]-(alumniPeer:Candidate)-[:HAS_SKILL]->(aPeerSkill:Skill)
WHERE aPeerSkill.name IN allJobSkills AND alumniPeer.id <> c.id
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     count(DISTINCT alumniPeer) AS strongAlumniCount,
     collect(DISTINCT {institution: inst.name, alumni: count(DISTINCT alumniPeer)})[0..2] AS alumniNetworks

// 🌐 5. NETWORKING & CONNECTION-BASED
// 5.1: Shared company connections - worked at same companies as other high-performers
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks,
     peersWithSimilarSkills AS sharedCompanyConnections

// 📊 6. BEHAVIORAL & PERFORMANCE INDICATORS
// 6.1: Career growth trajectory - multiple roles showing progression
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections,
     size(candidateRoles) AS roleProgression,
     size(candidateCompanies) AS companyExperience

// 6.2: Continuous upskilling - has more skills than minimum required
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     size(candidateSkills) AS totalSkillCount,
     size(matchedMustHave) + size(matchedOptional) AS matchedSkillCount

// ========== STEP 5: CALCULATE SCORES & BONUSES ==========

// Base skill scoring
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount,
     // Skill score: must-have skills count 70%, optional 30%
     (mustHaveMatchRatio * 0.70 + optionalMatchRatio * 0.30) AS skillScore

// Experience scoring
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount, skillScore,
     CASE
       WHEN candExpMonths >= minExpRequired * 1.5 THEN 1.0
       WHEN candExpMonths >= minExpRequired THEN 0.9
       WHEN candExpMonths >= minExpRequired * 0.8 THEN 0.7
       ELSE 0.5
     END AS experienceScore,
     CASE
       WHEN candExpMonths >= minExpRequired THEN true
       ELSE false
     END AS experienceMatch

// Location scoring (conditional based on $includeLocationScore parameter)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount, skillScore, experienceScore, experienceMatch,
     CASE
       WHEN $includeLocationScore = false THEN 0.0
       WHEN toLower(candidateLocation) = toLower(j.location) THEN 1.0
       WHEN toLower(j.location) CONTAINS 'remote' OR toLower(j.workModel) CONTAINS 'remote' THEN 0.9
       WHEN toLower(candidateLocation) CONTAINS toLower(split(j.location, ',')[0]) THEN 0.7
       ELSE 0.3
     END AS locationScore,
     CASE
       WHEN $includeLocationScore = false THEN false
       WHEN toLower(candidateLocation) = toLower(j.location) OR toLower(j.location) CONTAINS 'remote' THEN true
       ELSE false
     END AS locationMatch

// ========== KG RELATIONSHIP BONUSES ==========

// 🧠 Skill-based bonuses (max 15%)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, mustHaveMatchRatio, optionalMatchRatio, candExpMonths,
     candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount, skillScore, experienceScore, experienceMatch, locationScore, locationMatch,
     // Certification bonus
     CASE WHEN relevantCertifications > 0 THEN 0.05 ELSE 0.0 END AS certificationBonus,
     // Tech stack similarity bonus
     CASE
       WHEN peersWithSimilarSkills > 10 THEN 0.05
       WHEN peersWithSimilarSkills > 5 THEN 0.03
       ELSE 0.0
     END AS techStackBonus,
     // High skill count bonus
     CASE WHEN totalSkillCount > 25 THEN 0.05 ELSE 0.0 END AS skillDiversityBonus

// 🏢 Experience & company-based bonuses (max 20%)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, candExpMonths, candidateCompanies, candidateInstitutions,
     candidateRoles, candidateDegrees, candidateLocation, skillScore, experienceScore, experienceMatch,
     locationScore, locationMatch, certificationBonus, techStackBonus, skillDiversityBonus,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount,
     // Industry experience bonus
     CASE
       WHEN sameIndustryCompanies >= 3 THEN 0.08
       WHEN sameIndustryCompanies >= 2 THEN 0.05
       WHEN sameIndustryCompanies >= 1 THEN 0.03
       ELSE 0.0
     END AS industryExperienceBonus,
     // Top-tier company bonus
     CASE
       WHEN size(topTierCompanies) >= 2 THEN 0.07
       WHEN size(topTierCompanies) >= 1 THEN 0.05
       ELSE 0.0
     END AS topTierCompanyBonus,
     // Company diversity bonus
     CASE
       WHEN companyExperience >= 4 THEN 0.05
       WHEN companyExperience >= 3 THEN 0.03
       ELSE 0.0
     END AS companyDiversityBonus

// 🎯 Domain & project-based bonuses (max 10%)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, candExpMonths, candidateCompanies, candidateInstitutions,
     candidateRoles, candidateDegrees, candidateLocation, skillScore, experienceScore, experienceMatch,
     locationScore, locationMatch, certificationBonus, techStackBonus, skillDiversityBonus,
     industryExperienceBonus, topTierCompanyBonus, companyDiversityBonus,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount,
     // Domain alignment bonus
     CASE
       WHEN domainAlignedPeers > 5 THEN 0.10
       WHEN domainAlignedPeers > 2 THEN 0.06
       ELSE 0.0
     END AS domainAlignmentBonus

// 🎓 Education bonuses (max 8%)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, candExpMonths, candidateCompanies, candidateInstitutions,
     candidateRoles, candidateDegrees, candidateLocation, skillScore, experienceScore, experienceMatch,
     locationScore, locationMatch, certificationBonus, techStackBonus, skillDiversityBonus,
     industryExperienceBonus, topTierCompanyBonus, companyDiversityBonus, domainAlignmentBonus,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount,
     // Top institution bonus
     CASE
       WHEN size(topTierInstitutions) >= 1 THEN 0.05
       ELSE 0.0
     END AS topInstitutionBonus,
     // Alumni network bonus
     CASE
       WHEN strongAlumniCount > 10 THEN 0.03
       WHEN strongAlumniCount > 5 THEN 0.02
       ELSE 0.0
     END AS alumniNetworkBonus

// 🌐 Network bonuses (max 7%)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, candExpMonths, candidateCompanies, candidateInstitutions,
     candidateRoles, candidateDegrees, candidateLocation, skillScore, experienceScore, experienceMatch,
     locationScore, locationMatch, certificationBonus, techStackBonus, skillDiversityBonus,
     industryExperienceBonus, topTierCompanyBonus, companyDiversityBonus, domainAlignmentBonus,
     topInstitutionBonus, alumniNetworkBonus,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount,
     // Shared connections bonus
     CASE
       WHEN sharedCompanyConnections > 8 THEN 0.07
       WHEN sharedCompanyConnections > 4 THEN 0.04
       ELSE 0.0
     END AS networkConnectionBonus

// 📊 Performance indicator bonuses (max 10%)
WITH j, mustHaveSkills, optionalSkills, allJobSkills, minExpRequired, c, candidateSkills,
     matchedMustHave, matchedOptional, candExpMonths, candidateCompanies, candidateInstitutions,
     candidateRoles, candidateDegrees, candidateLocation, skillScore, experienceScore, experienceMatch,
     locationScore, locationMatch, certificationBonus, techStackBonus, skillDiversityBonus,
     industryExperienceBonus, topTierCompanyBonus, companyDiversityBonus, domainAlignmentBonus,
     topInstitutionBonus, alumniNetworkBonus, networkConnectionBonus,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount,
     // Career progression bonus
     CASE
       WHEN roleProgression >= 4 THEN 0.05
       WHEN roleProgression >= 3 THEN 0.03
       ELSE 0.0
     END AS careerProgressionBonus,
     // Continuous upskilling bonus
     CASE WHEN totalSkillCount > matchedSkillCount * 1.5 THEN 0.05 ELSE 0.0 END AS upskillingBonus

// ========== STEP 6: GENERATE REASONING ==========

// Build comprehensive reasoning based on KG insights
WITH j, c, mustHaveSkills, optionalSkills, matchedMustHave, matchedOptional, candidateSkills,
     candExpMonths, candidateCompanies, candidateInstitutions, candidateRoles, candidateDegrees, candidateLocation,
     skillScore, experienceScore, experienceMatch, locationScore, locationMatch,
     certificationBonus, techStackBonus, skillDiversityBonus, industryExperienceBonus,
     topTierCompanyBonus, companyDiversityBonus, domainAlignmentBonus, topInstitutionBonus,
     alumniNetworkBonus, networkConnectionBonus, careerProgressionBonus, upskillingBonus,
     relevantCertifications, peersWithSimilarSkills, techStackCompanies, sameIndustryCompanies,
     industryCompanyNames, topTierCompanies, domainAlignedPeers, topTierInstitutions,
     strongAlumniCount, alumniNetworks, sharedCompanyConnections, roleProgression, companyExperience,
     totalSkillCount, matchedSkillCount,
     // Calculate total bonus
     (certificationBonus + techStackBonus + skillDiversityBonus + industryExperienceBonus +
      topTierCompanyBonus + companyDiversityBonus + domainAlignmentBonus + topInstitutionBonus +
      alumniNetworkBonus + networkConnectionBonus + careerProgressionBonus + upskillingBonus) AS totalKGBonus,
     // Calculate overall score: skills 50%, experience 25%, location 10%, KG bonuses up to 70%, base 5%
     (skillScore * 0.50 + experienceScore * 0.25 + locationScore * 0.10 +
      certificationBonus + techStackBonus + skillDiversityBonus + industryExperienceBonus +
      topTierCompanyBonus + companyDiversityBonus + domainAlignmentBonus + topInstitutionBonus +
      alumniNetworkBonus + networkConnectionBonus + careerProgressionBonus + upskillingBonus + 0.05) AS overallScore,
     // Build reasoning array
     [
       // Core requirements
       CASE WHEN size(matchedMustHave) > 0
            THEN '🧠 Has ' + toString(size(matchedMustHave)) + '/' + toString(size(mustHaveSkills)) + ' must-have skills: ' +
                 reduce(s = '', skill IN matchedMustHave[0..5] | s + skill + ', ')
            ELSE '' END,
       CASE WHEN size(matchedOptional) > 0
            THEN '✨ Has ' + toString(size(matchedOptional)) + ' optional/bonus skills: ' +
                 reduce(s = '', skill IN matchedOptional[0..3] | s + skill + ', ')
            ELSE '' END,
       CASE WHEN experienceMatch
            THEN '⏱️ Has ' + toString(candExpMonths / 12) + '+ years experience (meets requirement)'
            WHEN candExpMonths > 0
            THEN '⏱️ Has ' + toString(candExpMonths / 12) + ' years experience'
            ELSE '' END,
       CASE WHEN locationMatch
            THEN '📍 Located in ' + candidateLocation + ' (matches job location)'
            WHEN candidateLocation IS NOT NULL
            THEN '📍 Located in ' + candidateLocation
            ELSE '' END,

       // 🧠 Skill-based insights
       CASE WHEN relevantCertifications > 0
            THEN '🎓 Has ' + toString(relevantCertifications) + ' relevant certification(s) for this role'
            ELSE '' END,
       CASE WHEN peersWithSimilarSkills > 5
            THEN '🏢 Worked at companies with similar tech stacks (' + toString(peersWithSimilarSkills) + ' peers with matching skills)'
            ELSE '' END,
       CASE WHEN totalSkillCount > 25
            THEN '🌟 Demonstrates diverse skill set with ' + toString(totalSkillCount) + '+ total skills'
            ELSE '' END,

       // 🏢 Company-based insights
       CASE WHEN sameIndustryCompanies >= 2
            THEN '🏭 Experience at ' + toString(sameIndustryCompanies) + ' companies in the same industry: ' +
                 reduce(s = '', comp IN industryCompanyNames[0..2] | s + comp + ', ')
            ELSE '' END,
       CASE WHEN size(topTierCompanies) > 0
            THEN '⭐ Worked at top-tier companies: ' + reduce(s = '', comp IN topTierCompanies[0..2] | s + comp + ', ')
            ELSE '' END,
       CASE WHEN companyExperience >= 3
            THEN '🔄 Diverse experience across ' + toString(companyExperience) + ' different companies'
            ELSE '' END,

       // 🎯 Domain insights
       CASE WHEN domainAlignedPeers > 3
            THEN '🎯 Strong domain alignment (career path similar to ' + toString(domainAlignedPeers) + ' successful candidates)'
            ELSE '' END,

       // 🎓 Education insights
       CASE WHEN size(topTierInstitutions) > 0
            THEN '🏛️ Graduated from top-tier institution: ' + topTierInstitutions[0]
            ELSE '' END,
       CASE WHEN strongAlumniCount > 5
            THEN '🤝 Strong alumni network from institution (' + toString(strongAlumniCount) + ' successful peers)'
            ELSE '' END,

       // 🌐 Network insights
       CASE WHEN sharedCompanyConnections > 4
            THEN '🌐 Part of professional network with ' + toString(sharedCompanyConnections) + ' high-performing peers'
            ELSE '' END,

       // 📊 Performance insights
       CASE WHEN roleProgression >= 3
            THEN '📈 Career growth trajectory shows upward momentum (' + toString(roleProgression) + ' different roles)'
            ELSE '' END,
       CASE WHEN totalSkillCount > matchedSkillCount * 1.5
            THEN '🚀 Continuously upskilling (has ' + toString(totalSkillCount - matchedSkillCount) + ' additional skills beyond requirements)'
            ELSE '' END
     ] AS reasoningList

// Filter by minimum score and return
WHERE overallScore >= $minScore

RETURN
    c.id AS candidateId,
    c.name AS name,
    c.currentRole AS currentRole,
    candidateLocation AS location,
    CASE
      WHEN candExpMonths >= 12 THEN toString(candExpMonths / 12) + ' years'
      ELSE toString(candExpMonths) + ' months'
    END AS totalExperience,
    c.email AS email,
    c.phone AS phone,
    overallScore,
    matchedMustHave AS matchedSkills,
    matchedOptional AS additionalSkills,
    [skill IN mustHaveSkills WHERE NOT skill IN matchedMustHave] AS missingSkills,
    skillScore,
    experienceMatch,
    experienceScore,
    locationMatch,
    locationScore,
    candidateCompanies AS companies,
    candidateInstitutions AS institutions,
    candidateRoles AS jobRoles,
    candidateDegrees AS degrees,
    // KG bonus breakdown
    certificationBonus,
    techStackBonus,
    skillDiversityBonus,
    industryExperienceBonus,
    topTierCompanyBonus,
    companyDiversityBonus,
    domainAlignmentBonus,
    topInstitutionBonus,
    alumniNetworkBonus,
    networkConnectionBonus,
    careerProgressionBonus,
    upskillingBonus,
    totalKGBonus,
    // Reasoning
    [reason IN reasoningList WHERE reason <> ''] AS reasons

ORDER BY overallScore DESC, size(matchedMustHave) DESC
LIMIT $topK
"""
