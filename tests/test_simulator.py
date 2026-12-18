"""Unit and API tests for Phase 12 Career Simulator."""

import numpy as np
from fastapi.testclient import TestClient

from app.api.main import app
from app.api.routes import get_db, get_llm_provider
from app.matching.simulator import simulate_growth
from app.models import Job, Preferences, ResumeProfile, SimulationRequest


def _sample_job() -> Job:
    return Job(
        id=10,
        source="seed",
        source_id="seed-010",
        title="Backend Python Engineer",
        company="Acme",
        seniority="mid",
        skills=["python", "fastapi", "kubernetes"],
        description="Build APIs with Python and FastAPI. Deploy on Kubernetes.",
        content_hash="job-hash-10",
    )


def test_simulate_growth_improves_score_without_mutating_real_profile(monkeypatch) -> None:
    """Verify simulation computes score delta and keeps real profile untouched."""
    monkeypatch.setattr(
        "app.matching.simulator.embed",
        lambda texts: np.ones((len(texts), 384), dtype=np.float32),
    )

    job = _sample_job()
    profile = ResumeProfile(
        headline="Backend Developer",
        skills=["python", "fastapi"],
        seniority="mid",
    )
    original_skills = list(profile.skills)

    result = simulate_growth(
        conn=None,
        job=job,
        profile=profile,
        resume_text="Built APIs with Python and FastAPI.",
        resume_hash="rhash-1",
        request=SimulationRequest(
            job_id=10,
            added_skills=["kubernetes"],
            completed_project="Deployed FastAPI service on Kubernetes",
        ),
        provider=None,
    )

    assert result.is_simulated is True
    assert result.simulated_skills == ["kubernetes"]
    assert result.after_score.skills > result.before_score.skills
    assert result.after_score.total > result.before_score.total
    assert abs(result.score_delta - (result.after_score.total - result.before_score.total)) < 1e-6
    assert len(result.improved_requirements) == 1
    delta = result.improved_requirements[0]
    assert delta.before_status == "unverified"
    assert delta.after_status == "supported"
    assert delta.is_simulated is True

    # Real profile must remain completely unchanged.
    assert profile.skills == original_skills


def test_simulate_endpoint_with_test_client(monkeypatch) -> None:
    """Verify POST /api/resumes/{id}/simulate returns SimulationResult."""
    monkeypatch.setattr(
        "app.matching.simulator.embed",
        lambda texts: np.ones((len(texts), 384), dtype=np.float32),
    )
    monkeypatch.setattr("app.matching.simulator.get_job_embedding", lambda *args: None)
    monkeypatch.setattr(
        "app.matching.simulator.get_feedback_skill_sets",
        lambda *args: ((), ()),
    )
    monkeypatch.setattr("app.matching.evidence.get_cached_evidence_map", lambda *args: None)
    monkeypatch.setattr("app.matching.evidence.save_cached_evidence_map", lambda *args: None)

    job = _sample_job()
    profile = ResumeProfile(headline="Backend Dev", skills=["python"], seniority="mid")
    monkeypatch.setattr(
        "app.api.routes.get_resume_data",
        lambda conn, rid: (
            "Built APIs in Python.",
            "rhash-1",
            profile,
            [0.05] * 384,
            Preferences(resume_id=1),
        )
        if rid == 1
        else None,
    )
    monkeypatch.setattr(
        "app.api.routes.get_job_by_id",
        lambda conn, jid: job if jid == 10 else None,
    )

    app.dependency_overrides[get_db] = lambda: object()
    app.dependency_overrides[get_llm_provider] = lambda: None
    try:
        client = TestClient(app)
        res = client.post(
            "/api/resumes/1/simulate",
            json={"job_id": 10, "added_skills": ["fastapi", "kubernetes"]},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["is_simulated"] is True
        assert body["score_delta"] > 0
        assert body["simulated_skills"] == ["fastapi", "kubernetes"]
        assert all(item["is_simulated"] is True for item in body["improved_requirements"])
    finally:
        app.dependency_overrides.clear()
