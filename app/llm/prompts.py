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
