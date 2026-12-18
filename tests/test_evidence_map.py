"""Unit and API tests for Phase 11 requirement-to-resume evidence mapping."""

from fastapi.testclient import TestClient

from app.api.main import app
from app.api.routes import get_db, get_llm_provider
from app.llm.mock import MockProvider
from app.matching.evidence import build_evidence_map, verify_evidence_map
from app.models import (
    EvidenceMap,
    Job,
    Preferences,
    RequirementEvidence,
    ResumeProfile,
)


def _sample_job() -> Job:
    return Job(
        id=10,
        source="seed",
        source_id="seed-010",
        title="Backend Python Engineer",
        company="Acme",
        skills=["python", "fastapi", "kubernetes"],
        description="Build REST APIs with Python and FastAPI. Deploy on Kubernetes.",
        content_hash="job-hash-10",
    )


def test_verify_evidence_map_downgrades_ungrounded_quotes() -> None:
    """Verify fabricated resume quotes are cleared and downgraded to unverified."""
    job_text = "Build REST APIs with Python and FastAPI. Deploy on Kubernetes."
    resume_text = "Built microservices in Python and FastAPI for 3 years."

    raw = EvidenceMap(
        job_id=10,
        resume_hash="rhash",
        requirements=[
            RequirementEvidence(
                requirement="Python & FastAPI APIs",
                status="supported",
                resume_quote="Built microservices in Python and FastAPI",
                job_quote="Python and FastAPI",
                skills=["python", "fastapi"],
            ),
            RequirementEvidence(
                requirement="Kubernetes operations",
                status="supported",
                resume_quote="Managed 50 Kubernetes clusters in production",  # fabricated
                job_quote="Deploy on Kubernetes",
                skills=["kubernetes"],
            ),
        ],
    )
    checked = verify_evidence_map(raw, job_text, resume_text)
    assert checked.grounded is False
    assert checked.requirements[0].status == "supported"
    assert checked.requirements[0].resume_quote == "Built microservices in Python and FastAPI"
    assert checked.requirements[1].status == "unverified"
    assert checked.requirements[1].resume_quote is None


def test_build_evidence_map_deterministic_fallback() -> None:
    """Verify no-key fallback links matched skills to resume lines and marks gaps unverified."""
    job = _sample_job()
    profile = ResumeProfile(headline="Backend Dev", skills=["python", "fastapi"])
    resume_text = "Alex Rivera\nBuilt REST APIs using Python and FastAPI.\n"

    ev = build_evidence_map(
        conn=None,
        job=job,
        profile=profile,
        resume_text=resume_text,
        resume_hash="rhash",
        provider=None,
    )
    assert ev.fallback is True
    assert ev.grounded is True
    by_skill = {req.skills[0]: req for req in ev.requirements if req.skills}
    assert by_skill["python"].status == "supported"
    assert "Python" in (by_skill["python"].resume_quote or "")
    assert by_skill["kubernetes"].status == "unverified"
    assert by_skill["kubernetes"].resume_quote is None


def test_build_evidence_map_cache_hit_avoids_second_llm_call(monkeypatch) -> None:
    """Verify cached EvidenceMap is returned without calling the LLM provider again."""
    cache: dict[tuple[str, int, str], EvidenceMap] = {}

    def fake_get(conn, resume_hash: str, job_id: int, version: str):
        return cache.get((resume_hash, job_id, version))

    def fake_save(conn, resume_hash: str, job_id: int, version: str, ev: EvidenceMap) -> None:
        cache[(resume_hash, job_id, version)] = ev

    monkeypatch.setattr("app.matching.evidence.get_cached_evidence_map", fake_get)
    monkeypatch.setattr("app.matching.evidence.save_cached_evidence_map", fake_save)

    provider = MockProvider(
        responses=[
            {
                "job_id": 10,
                "resume_hash": "rhash-1",
                "requirements": [
                    {
                        "requirement": "Python API development",
                        "status": "supported",
                        "resume_quote": "Built APIs in Python",
                        "job_quote": "Python and FastAPI",
                        "skills": ["python"],
                        "rationale": "Direct match.",
                    }
                ],
            }
        ]
    )
    job = _sample_job()
    profile = ResumeProfile(headline="Backend Dev", skills=["python"])

    first = build_evidence_map(
        conn=object(),  # type: ignore[arg-type]
        job=job,
        profile=profile,
        resume_text="Built APIs in Python",
        resume_hash="rhash-1",
        provider=provider,
    )
    second = build_evidence_map(
        conn=object(),  # type: ignore[arg-type]
        job=job,
        profile=profile,
        resume_text="Built APIs in Python",
        resume_hash="rhash-1",
        provider=provider,
    )
    assert provider.calls == 1
    assert first.requirements[0].status == "supported"
    assert second.requirements[0].status == "supported"


def test_evidence_endpoint_with_test_client(monkeypatch) -> None:
    """Verify GET /api/resumes/{id}/jobs/{job_id}/evidence returns grounded EvidenceMap."""
    job = _sample_job()
    profile = ResumeProfile(headline="Backend Dev", skills=["python", "fastapi"])

    monkeypatch.setattr(
        "app.api.routes.get_resume_data",
        lambda conn, rid: (
            "Built REST APIs with Python and FastAPI.",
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
        res = client.get("/api/resumes/1/jobs/10/evidence")
        assert res.status_code == 200
        body = res.json()
        assert body["job_id"] == 10
        statuses = {r["status"] for r in body["requirements"]}
        assert "supported" in statuses
        assert "unverified" in statuses
    finally:
        app.dependency_overrides.clear()
