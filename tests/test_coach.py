"""Unit and API tests for Phase 14 Interview Coach."""

from fastapi.testclient import TestClient

from app.api.main import app
from app.api.routes import get_db, get_llm_provider
from app.llm.mock import MockProvider
from app.matching.coach import evaluate_answer, generate_questions
from app.models import (
    AnswerFeedback,
    InterviewQuestion,
    InterviewSession,
    Job,
    Preferences,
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
        description="Build Python FastAPI APIs and deploy on Kubernetes.",
        content_hash="job-hash-10",
    )


def test_generate_questions_fallback_and_grounding_guard() -> None:
    """Verify fallback generates grounded deep-dive + gap questions and strips fake quotes."""
    job = _sample_job()
    profile = ResumeProfile(headline="Backend Dev", skills=["python", "fastapi"])
    resume_text = "Built high-throughput REST APIs in Python and FastAPI."

    qs = generate_questions(
        conn=None,
        job=job,
        profile=profile,
        resume_text=resume_text,
        resume_hash="rhash-1",
        provider=None,
    )
    deep_dives = [q for q in qs if q.focus_type == "evidence_deep_dive"]
    gap_probes = [q for q in qs if q.focus_type == "gap_probe"]
    assert len(deep_dives) >= 1
    assert deep_dives[0].resume_quote is not None
    assert "Python" in deep_dives[0].resume_quote
    assert len(gap_probes) >= 1
    assert all(q.resume_quote is None for q in gap_probes)

    # LLM returning a fabricated quote must have it stripped and downgraded to gap_probe
    provider = MockProvider(
        responses=[
            {
                "job_id": 10,
                "resume_hash": "rhash-1",
                "requirements": [
                    {
                        "requirement": "Python APIs",
                        "status": "supported",
                        "resume_quote": "REST APIs in Python",
                        "job_quote": "Python FastAPI APIs",
                        "skills": ["python"],
                    }
                ],
            },
            {
                "questions": [
                    {
                        "id": "q1",
                        "question": "Tell me about your Kubernetes experience.",
                        "focus_type": "evidence_deep_dive",
                        "job_requirement": "Kubernetes",
                        "resume_quote": "Managed 100 Kubernetes clusters",  # fabricated
                        "rubric_points": ["cluster sizing", "deployments"],
                    }
                ]
            },
        ]
    )
    llm_qs = generate_questions(
        conn=None,
        job=job,
        profile=profile,
        resume_text=resume_text,
        resume_hash="rhash-1",
        provider=provider,
    )
    assert len(llm_qs) == 1
    assert llm_qs[0].resume_quote is None
    assert llm_qs[0].focus_type == "gap_probe"


def test_evaluate_answer_mock_and_fallback() -> None:
    """Verify answer evaluation works with MockProvider and deterministic rubric fallback."""
    q = InterviewQuestion(
        id="q1",
        question="Walk me through your FastAPI caching design.",
        focus_type="evidence_deep_dive",
        job_requirement="FastAPI performance",
        resume_quote="REST APIs in Python and FastAPI",
        rubric_points=["FastAPI middleware or endpoints", "caching trade-offs", "latency impact"],
    )

    fb_llm = evaluate_answer(q, "I used Redis caching in FastAPI.", provider=MockProvider())
    assert fb_llm.fallback is False
    assert fb_llm.score == 78

    strong = evaluate_answer(
        q,
        "In our FastAPI service I added Redis caching with a 60s TTL on read endpoints, "
        "considering invalidation trade-offs, which cut p95 latency by 45% from 220ms to 120ms "
        "under 500 req/s load.",
        provider=None,
    )
    weak = evaluate_answer(q, "I wrote some code.", provider=None)
    assert strong.fallback is True
    assert strong.score > weak.score


def test_interview_endpoints_with_test_client(monkeypatch) -> None:
    """Verify session creation and answer submission endpoints."""
    job = _sample_job()
    profile = ResumeProfile(headline="Backend Dev", skills=["python", "fastapi"])
    sessions: dict[int, InterviewSession] = {}

    monkeypatch.setattr(
        "app.api.routes.get_resume_data",
        lambda conn, rid: (
            "Built REST APIs in Python and FastAPI.",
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

    def fake_create(conn, resume_id: int, job_id: int, questions: list[InterviewQuestion]):
        sess = InterviewSession(
            session_id=5,
            resume_id=resume_id,
            job_id=job_id,
            questions=questions,
            answers=[],
        )
        sessions[5] = sess
        return sess

    def fake_get(conn, session_id: int):
        return sessions.get(session_id)

    def fake_append(conn, session_id: int, fb: AnswerFeedback):
        sess = sessions[session_id]
        updated = sess.model_copy(update={"answers": [*sess.answers, fb]})
        sessions[session_id] = updated
        return updated

    monkeypatch.setattr("app.api.routes.create_interview_session", fake_create)
    monkeypatch.setattr("app.api.routes.get_interview_session", fake_get)
    monkeypatch.setattr("app.api.routes.append_interview_answer", fake_append)

    app.dependency_overrides[get_db] = lambda: object()
    app.dependency_overrides[get_llm_provider] = lambda: None
    try:
        client = TestClient(app)
        start_res = client.post("/api/resumes/1/jobs/10/interview")
        assert start_res.status_code == 200
        sess_data = start_res.json()
        assert sess_data["session_id"] == 5
        qid = sess_data["questions"][0]["id"]

        ans_res = client.post(
            "/api/interview/5/answer",
            json={
                "question_id": qid,
                "answer_text": (
                    "We built FastAPI endpoints with PostgreSQL pooling, reducing p95 latency by "
                    "40% across 10k daily requests."
                ),
            },
        )
        assert ans_res.status_code == 200
        fb = ans_res.json()
        assert fb["question_id"] == qid
        assert 0 <= fb["score"] <= 100
        assert len(sessions[5].answers) == 1
    finally:
        app.dependency_overrides.clear()
