"""Unit and API tests for Phase 13 Personalized Project Planner."""

from fastapi.testclient import TestClient

from app.api.main import app
from app.api.routes import get_db, get_llm_provider
from app.llm.mock import MockProvider
from app.matching.planner import build_project_plan
from app.models import Job, Preferences, ResumeProfile


def _sample_job() -> Job:
    return Job(
        id=10,
        source="seed",
        source_id="seed-010",
        title="Platform Backend Engineer",
        company="Acme",
        skills=["python", "fastapi", "kubernetes", "terraform"],
        description="Build Python FastAPI services and deploy with Kubernetes and Terraform.",
        content_hash="job-hash-10",
    )


def test_build_project_plan_deterministic_fallback() -> None:
    """Verify no-key fallback recommends concrete projects targeting unverified skills."""
    job = _sample_job()
    profile = ResumeProfile(headline="Backend Dev", skills=["python", "fastapi"])
    plan = build_project_plan(
        conn=None,
        resume_id=1,
        jobs=[job],
        profile=profile,
        resume_text="Built REST APIs with Python and FastAPI.",
        resume_hash="rhash-1",
        provider=None,
    )
    assert "kubernetes" in plan.unverified_skills
    assert "terraform" in plan.unverified_skills
    assert len(plan.projects) >= 1
    proj = plan.projects[0]
    assert proj.fallback is True
    assert len(proj.deliverables) >= 3
    assert proj.estimated_effort
    assert 10 in proj.target_job_ids
    assert set(proj.target_skills) & {"kubernetes", "terraform"}


def test_build_project_plan_with_mock_provider_and_error_fallback() -> None:
    """Verify MockProvider project plan normalization and fallback on LLM failure."""
    job = _sample_job()
    profile = ResumeProfile(headline="Backend Dev", skills=["python", "fastapi"])

    # MockProvider handles EvidenceMap first (or empty fallback), then ProjectPlan
    provider = MockProvider(
        responses=[
            {
                "job_id": 10,
                "resume_hash": "rhash-1",
                "requirements": [
                    {
                        "requirement": "Deploy services on Kubernetes",
                        "status": "unverified",
                        "resume_quote": None,
                        "job_quote": "Kubernetes",
                        "skills": ["kubernetes"],
                    }
                ],
            },
            {
                "resume_id": 1,
                "unverified_skills": ["kubernetes"],
                "projects": [
                    {
                        "title": "K8s FastAPI Deployment",
                        "summary": "Deploy a FastAPI service to Kubernetes.",
                        "target_skills": ["k8s", "unknown_xyz"],
                        "addresses_requirements": ["Deploy services on Kubernetes"],
                        "target_job_ids": [10, 999],
                        "deliverables": ["Dockerfile", "Helm chart", "CI workflow"],
                        "estimated_effort": "1 week",
                    }
                ],
            },
        ]
    )
    plan = build_project_plan(
        conn=None,
        resume_id=1,
        jobs=[job],
        profile=profile,
        resume_text="Built Python APIs.",
        resume_hash="rhash-1",
        provider=provider,
    )
    assert len(plan.projects) == 1
    proj = plan.projects[0]
    assert proj.fallback is False
    assert proj.target_skills == ["kubernetes"]
    assert proj.target_job_ids == [10]

    # Error on ProjectPlan falls back cleanly
    err_provider = MockProvider(responses=[RuntimeError("fail"), RuntimeError("fail")])
    fb_plan = build_project_plan(
        conn=None,
        resume_id=1,
        jobs=[job],
        profile=profile,
        resume_text="Built Python APIs.",
        resume_hash="rhash-1",
        provider=err_provider,
    )
    assert fb_plan.projects and fb_plan.projects[0].fallback is True


def test_project_plan_endpoint_with_test_client(monkeypatch) -> None:
    """Verify POST /api/resumes/{id}/projects/plan returns ProjectPlan."""
    job = _sample_job()
    profile = ResumeProfile(headline="Backend Dev", skills=["python", "fastapi"])

    monkeypatch.setattr(
        "app.api.routes.get_resume_data",
        lambda conn, rid: (
            "Built Python and FastAPI services.",
            "rhash-1",
            profile,
            [0.0] * 384,
            Preferences(resume_id=1),
        )
        if rid == 1
        else None,
    )
    monkeypatch.setattr(
        "app.api.routes.get_job_by_id",
        lambda conn, jid: job if jid == 10 else None,
    )
    monkeypatch.setattr("app.matching.evidence.get_cached_evidence_map", lambda *args: None)
    monkeypatch.setattr("app.matching.evidence.save_cached_evidence_map", lambda *args: None)

    app.dependency_overrides[get_db] = lambda: object()
    app.dependency_overrides[get_llm_provider] = lambda: None
    try:
        client = TestClient(app)
        res = client.post("/api/resumes/1/projects/plan", json={"job_id": 10})
        assert res.status_code == 200
        body = res.json()
        assert body["resume_id"] == 1
        assert "kubernetes" in body["unverified_skills"]
        assert len(body["projects"]) >= 1
    finally:
        app.dependency_overrides.clear()
