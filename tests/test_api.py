"""FastAPI endpoint tests using TestClient, in-memory repository fakes, and MockProvider."""

from contextlib import contextmanager

import numpy as np
from fastapi.testclient import TestClient

from app.api.main import app
from app.api.routes import get_db, get_llm_provider
from app.llm.mock import MockProvider
from app.models import (
    Explanation,
    Job,
    Match,
    Preferences,
    Reason,
    ResumeProfile,
    ScoreBreakdown,
)


class _FakeHealthCursor:
    def __enter__(self) -> "_FakeHealthCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: object = None) -> None:
        return None

    def fetchone(self) -> tuple[int]:
        return (1,)


class _FakeConn:
    def cursor(self) -> _FakeHealthCursor:
        return _FakeHealthCursor()


def test_api_end_to_end_with_mock_provider(monkeypatch) -> None:
    """Verify health, resume upload, preferences, matches, feedback, and job endpoints."""
    store: dict[str, object] = {
        "resumes": {},
        "prefs": {},
        "feedback": [],
    }
    sample_job = Job(
        id=10,
        source="seed",
        source_id="seed-010",
        title="Backend Python Engineer",
        company="Acme",
        location="Worldwide",
        is_remote=True,
        seniority="mid",
        skills=["python", "fastapi", "postgresql"],
        description="Build APIs using Python, FastAPI, and PostgreSQL.",
        content_hash="job-hash-10",
    )

    def fake_save_resume(conn, raw_text: str, profile: ResumeProfile, embedding=None) -> int:
        resumes = store["resumes"]
        assert isinstance(resumes, dict)
        rid = 1
        resumes[rid] = (raw_text, "rhash-1", profile, [0.1] * 384)
        prefs = store["prefs"]
        assert isinstance(prefs, dict)
        prefs.setdefault(rid, Preferences(resume_id=rid))
        return rid

    def fake_get_resume_data(conn, resume_id: int):
        resumes = store["resumes"]
        prefs = store["prefs"]
        assert isinstance(resumes, dict) and isinstance(prefs, dict)
        if resume_id not in resumes:
            return None
        raw_text, rhash, profile, emb = resumes[resume_id]
        return raw_text, rhash, profile, emb, prefs[resume_id]

    def fake_update_preferences(conn, resume_id: int, new_prefs: Preferences) -> Preferences:
        prefs = store["prefs"]
        assert isinstance(prefs, dict)
        saved = new_prefs.model_copy(update={"resume_id": resume_id})
        prefs[resume_id] = saved
        return saved

    def fake_match(conn, resume_id: int, explain: bool = False, provider=None):
        if resume_id not in store["resumes"]:  # type: ignore[operator]
            raise ValueError("not found")
        exp = (
            Explanation(
                fit_score=88,
                reasons=[
                    Reason(
                        claim="Matches Python and FastAPI.",
                        evidence="Python, FastAPI, and PostgreSQL",
                        source="job",
                    )
                ],
                missing_skills=[],
                concerns=[],
            )
            if explain
            else None
        )
        return [
            Match(
                job=sample_job,
                score=ScoreBreakdown(
                    semantic=0.9, skills=1.0, seniority=1.0, recency=1.0, total=0.95
                ),
                matched_skills=["python", "fastapi", "postgresql"],
                missing_skills=[],
                explanation=exp,
            )
        ]

    def fake_record_feedback(conn, resume_id: int, job_id: int, signal: str) -> int:
        fb = store["feedback"]
        assert isinstance(fb, list)
        fb.append((resume_id, job_id, signal))
        return len(fb)

    def fake_get_job(conn, job_id: int) -> Job | None:
        return sample_job if job_id == 10 else None

    @contextmanager
    def fake_get_conn():
        yield _FakeConn()

    monkeypatch.setattr("app.api.routes.get_conn", fake_get_conn)
    monkeypatch.setattr("app.api.routes.embed", lambda texts: np.zeros((len(texts), 384)))
    monkeypatch.setattr("app.api.routes.save_resume", fake_save_resume)
    monkeypatch.setattr("app.api.routes.get_resume_data", fake_get_resume_data)
    monkeypatch.setattr("app.api.routes.update_preferences", fake_update_preferences)
    monkeypatch.setattr("app.api.routes.match", fake_match)
    monkeypatch.setattr("app.api.routes.record_feedback", fake_record_feedback)
    monkeypatch.setattr("app.api.routes.get_job_by_id", fake_get_job)

    app.dependency_overrides[get_db] = lambda: _FakeConn()
    app.dependency_overrides[get_llm_provider] = lambda: MockProvider()
    try:
        client = TestClient(app)

        # UI root & health
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "Jobs via" in root_res.text

        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["db"] is True

        # Upload resume
        upload_res = client.post(
            "/api/resumes",
            files={"file": ("resume.txt", b"Python FastAPI PostgreSQL developer", "text/plain")},
        )
        assert upload_res.status_code == 200
        rid = upload_res.json()["resume_id"]
        assert rid == 1

        # Reject invalid extension & >2MB file
        bad_ext = client.post(
            "/api/resumes",
            files={"file": ("resume.docx", b"abc", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400

        too_big = client.post(
            "/api/resumes",
            files={"file": ("big.txt", b"x" * (2 * 1024 * 1024 + 1), "text/plain")},
        )
        assert too_big.status_code == 413

        # Get resume & update preferences
        detail = client.get(f"/api/resumes/{rid}")
        assert detail.status_code == 200
        assert detail.json()["profile"]["headline"] == "Software Engineer"

        put_pref = client.put(
            f"/api/resumes/{rid}/preferences",
            json={"remote_only": True, "never_keywords": ["sales"]},
        )
        assert put_pref.status_code == 200
        assert put_pref.json()["preferences"]["remote_only"] is True

        # Matches with explanations
        matches_res = client.get(f"/api/resumes/{rid}/matches?explain=true")
        assert matches_res.status_code == 200
        matches = matches_res.json()["matches"]
        assert len(matches) == 1
        assert matches[0]["explanation"]["fit_score"] == 88

        # Feedback & job detail
        fb_res = client.post(
            "/api/feedback",
            json={"resume_id": rid, "job_id": 10, "signal": "up"},
        )
        assert fb_res.status_code == 200
        assert fb_res.json()["status"] == "ok"

        job_res = client.get("/api/jobs/10")
        assert job_res.status_code == 200
        assert job_res.json()["title"] == "Backend Python Engineer"
    finally:
        app.dependency_overrides.clear()
