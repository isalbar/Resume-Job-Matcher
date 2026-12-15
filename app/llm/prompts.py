"""Versioned prompt templates for LLM structured outputs."""

RESUME_PROFILE_VERSION = "v1"

RESUME_PROFILE_V1 = """You are extracting a structured candidate profile from a resume.

Rules:
- Extract ONLY facts explicitly stated in the resume text below.
- NEVER invent skills, degrees, roles, or years of experience.
- Use canonical lowercase skill names when obvious (e.g., "python", "postgresql", "react").
- Return valid JSON matching the requested schema and nothing else.

Resume text:
\"\"\"
{resume_text}
\"\"\"
"""

RERANK_VERSION = "v1"

RERANK_V1 = """You are re-ranking candidate jobs for a software/tech candidate.

Candidate profile:
- Headline: {headline}
- Seniority: {seniority}
- Skills: {skills}
- Target roles: {target_roles}

Candidate jobs (rank from best fit to worst fit):
{jobs_block}

Return JSON with a single key "job_ids" containing all job IDs ordered from best fit to worst fit.
"""
