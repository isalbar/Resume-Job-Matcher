"""Smoke tests for Phase 0 configuration and setup."""

from app.config import Settings, get_settings


def test_settings_load_defaults() -> None:
    """Verify Settings loads with expected default values."""
    settings = Settings(_env_file=None)
    assert settings.database_url.startswith("postgresql://")
    assert settings.llm_model == "gemini-2.5-flash"
    assert settings.retrieve_k == 200
    assert abs(
        settings.w_semantic + settings.w_skills + settings.w_seniority + settings.w_recency - 1.0
    ) < 1e-9


def test_get_settings_returns_instance() -> None:
    """Verify get_settings returns a Settings instance."""
    settings = get_settings()
    assert isinstance(settings, Settings)
