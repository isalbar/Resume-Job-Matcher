"""Unit tests for resume text extraction and profile building with fallback."""

import pytest

from app.llm.mock import MockProvider
from app.resume.extract_text import MAX_RESUME_CHARS, extract_text_from_bytes
from app.resume.profile import build_profile

SAMPLE_RESUME = """Alex Rivera — Junior Backend Developer
Skills: Python, FastAPI, PostgreSQL, Docker, Git
Experience:
- Built REST APIs with FastAPI and PostgreSQL.
"""


def test_build_profile_normalizes_and_drops_unknown_skills() -> None:
    """Verify LLM skills are normalized and unknown skills are dropped."""
    provider = MockProvider(
        responses=[
            {
                "name": "Alex Rivera",
                "headline": "Junior Backend Developer",
                "skills": ["Python", "psql", "JS", "made_up_tool_99"],
                "years_experience": 1.5,
                "seniority": "junior",
                "target_roles": ["Backend Developer"],
                "locations": ["Remote"],
                "education": ["B.S. Computer Science"],
            }
        ]
    )
    profile = build_profile(SAMPLE_RESUME, provider=provider)
    assert profile.skills == ["python", "postgresql", "javascript"]
    assert "made_up_tool_99" not in profile.skills


def test_build_profile_invalid_twice_uses_fallback() -> None:
    """Verify invalid LLM output twice falls back to deterministic extraction."""
    provider = MockProvider(responses=[{"bad": 1}, {"bad": 2}])
    profile = build_profile(SAMPLE_RESUME, provider=provider)
    assert profile.headline == "Alex Rivera — Junior Backend Developer"
    assert profile.seniority == "junior"
    assert "python" in profile.skills
    assert "fastapi" in profile.skills
    assert "postgresql" in profile.skills


def test_build_profile_provider_raises_uses_fallback() -> None:
    """Verify provider failure falls back deterministically without crashing."""
    provider = MockProvider(responses=[RuntimeError("API unreachable")])
    profile = build_profile(SAMPLE_RESUME, provider=provider)
    assert profile.headline.startswith("Alex Rivera")
    assert "docker" in profile.skills


def test_extract_text_from_bytes_txt_cap_and_rejection() -> None:
    """Verify .txt extraction, 20k char cap, and unsupported extension rejection."""
    long_text = ("a" * 25_000).encode("utf-8")
    extracted = extract_text_from_bytes(long_text, "resume.txt")
    assert len(extracted) == MAX_RESUME_CHARS

    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text_from_bytes(b"binary", "resume.docx")
