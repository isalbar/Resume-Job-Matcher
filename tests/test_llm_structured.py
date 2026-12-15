"""Unit tests for generate_structured() using MockProvider."""

from app.llm.base import generate_structured
from app.llm.mock import MockProvider
from app.models import ResumeProfile


def test_generate_structured_valid_first_try() -> None:
    """Verify valid JSON passes on the first call."""
    provider = MockProvider()
    result = generate_structured(provider, "Extract profile", ResumeProfile)
    assert isinstance(result, ResumeProfile)
    assert result.headline == "Software Engineer"
    assert provider.calls == 1


def test_generate_structured_invalid_then_valid_retries() -> None:
    """Verify ValidationError triggers one retry with the error appended."""
    invalid = {"skills": ["python"]}  # missing required 'headline'
    valid = {
        "headline": "Backend Developer",
        "skills": ["python", "fastapi"],
        "years_experience": 3,
        "seniority": "mid",
    }
    provider = MockProvider(responses=[invalid, valid])
    result = generate_structured(provider, "Extract profile", ResumeProfile, retries=1)
    assert isinstance(result, ResumeProfile)
    assert result.headline == "Backend Developer"
    assert provider.calls == 2
    assert "Your previous output failed validation:" in provider.prompts[1]


def test_generate_structured_invalid_twice_returns_none() -> None:
    """Verify repeated validation failure returns None instead of raising."""
    invalid = {"years_experience": -5}  # missing headline + negative years
    provider = MockProvider(responses=[invalid, invalid])
    result = generate_structured(provider, "Extract profile", ResumeProfile, retries=1)
    assert result is None
    assert provider.calls == 2


def test_generate_structured_provider_exception_returns_none() -> None:
    """Verify provider exceptions or timeouts return None cleanly."""
    provider = MockProvider(responses=[TimeoutError("LLM request timed out")])
    result = generate_structured(provider, "Extract profile", ResumeProfile, retries=1)
    assert result is None
    assert provider.calls == 1
