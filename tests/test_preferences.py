"""Unit tests for natural-language preference parsing, merging, and API endpoint."""

from fastapi.testclient import TestClient

from app.api.main import app
from app.api.routes import get_db, get_llm_provider
from app.llm.mock import MockProvider
from app.matching.preferences import merge_preferences, parse_preference_update
from app.models import Preferences, PreferenceUpdate, ResumeProfile


def test_parse_preference_update_with_mock_and_fallback() -> None:
    """Verify parse_preference_update parses valid output and returns None on failure."""
    parsed = parse_preference_update(
        "remote only, no sales, at least junior",
        provider=MockProvider(),
    )
    assert isinstance(parsed, PreferenceUpdate)
    assert parsed.remote_only is True
    assert "sales" in parsed.add_never_keywords
    assert parsed.min_seniority == "junior"

    assert parse_preference_update("anything", provider=None) is None
    assert (
        parse_preference_update("anything", provider=MockProvider(responses=[RuntimeError("err")]))
        is None
    )


def test_merge_preferences_deduplicates_case_insensitively() -> None:
    """Verify merge_preferences appends new entries without case-insensitive duplicates."""
    current = Preferences(
        resume_id=1,
        remote_only=False,
        locations=["USA"],
        never_keywords=["Sales"],
        never_companies=["BadCo"],
    )
    update = PreferenceUpdate(
        remote_only=True,
        add_locations=["usa", "India"],
        add_never_keywords=["sales", "unpaid"],
        add_never_companies=["badco", "OtherCo"],
        min_seniority="junior",
    )
    merged = merge_preferences(current, update)
    assert merged.remote_only is True
    assert merged.locations == ["USA", "India"]
    assert merged.never_keywords == ["Sales", "unpaid"]
    assert merged.never_companies == ["BadCo", "OtherCo"]
    assert merged.min_seniority == "junior"
    assert merged.max_seniority is None


def test_natural_preferences_endpoint_applied_and_fallback(monkeypatch) -> None:
    """Verify POST /api/resumes/{id}/preferences/natural with MockProvider and no-key fallback."""
    saved_prefs = Preferences(resume_id=1, locations=["Worldwide"])
    profile = ResumeProfile(headline="Backend Engineer", skills=["python"])

    monkeypatch.setattr(
        "app.api.routes.get_resume_data",
        lambda conn, rid: ("text", "hash", profile, [0.0] * 384, saved_prefs) if rid == 1 else None,
    )

    def fake_update(conn, rid: int, prefs: Preferences) -> Preferences:
        nonlocal saved_prefs
        saved_prefs = prefs.model_copy(update={"resume_id": rid})
        return saved_prefs

    monkeypatch.setattr("app.api.routes.update_preferences", fake_update)
    app.dependency_overrides[get_db] = lambda: object()

    try:
        client = TestClient(app)

        # Fallback when no provider is configured
        app.dependency_overrides[get_llm_provider] = lambda: None
        res_no_key = client.post(
            "/api/resumes/1/preferences/natural",
            json={"text": "remote only, no sales"},
        )
        assert res_no_key.status_code == 200
        assert res_no_key.json()["applied"] is False

        # Applied when MockProvider is configured
        app.dependency_overrides[get_llm_provider] = lambda: MockProvider()
        res_ok = client.post(
            "/api/resumes/1/preferences/natural",
            json={"text": "remote only, no sales"},
        )
        assert res_ok.status_code == 200
        body = res_ok.json()
        assert body["applied"] is True
        assert body["preferences"]["remote_only"] is True
        assert "sales" in body["preferences"]["never_keywords"]
    finally:
        app.dependency_overrides.clear()
