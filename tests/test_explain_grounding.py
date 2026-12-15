"""Unit tests for explanation grounding, fallback, and caching."""

from app.llm.mock import MockProvider
from app.matching.explain import explain_matches, is_grounded, verify_grounding
from app.models import Explanation, Job, Match, Reason, ResumeProfile, ScoreBreakdown


def _sample_match(job_id: int = 1) -> Match:
    job = Job(
        id=job_id,
        source="seed",
        source_id=f"seed-{job_id}",
        title="Backend Python Engineer",
        company="Acme",
        skills=["python", "fastapi", "postgresql"],
        description="Build scalable REST APIs using Python, FastAPI, and PostgreSQL.",
        content_hash="jobhash",
    )
    return Match(
        job=job,
        score=ScoreBreakdown(semantic=0.85, skills=0.67, seniority=1.0, recency=1.0, total=0.83),
        matched_skills=["python", "fastapi"],
        missing_skills=["postgresql"],
    )


def test_is_grounded_accepts_real_quotes_and_rejects_fabricated() -> None:
    """Verify is_grounded normalizes punctuation/whitespace and checks declared source."""
    job_text = "Build scalable REST APIs using Python, FastAPI, and PostgreSQL."
    resume_text = "5 years building microservices with Docker and Kubernetes."

    real_job = Reason(
        claim="Matches API experience.",
        evidence="REST APIs using python fastapi",
        source="job",
    )
    real_resume = Reason(
        claim="Has container experience.",
        evidence="microservices with Docker and Kubernetes",
        source="resume",
    )
    wrong_source = Reason(
        claim="Uses Docker.",
        evidence="microservices with Docker",
        source="job",  # only in resume_text, not job_text
    )
    invented = Reason(
        claim="Requires Rust.",
        evidence="10 years of Rust systems programming",
        source="job",
    )

    assert is_grounded(real_job, job_text, resume_text) is True
    assert is_grounded(real_resume, job_text, resume_text) is True
    assert is_grounded(wrong_source, job_text, resume_text) is False
    assert is_grounded(invented, job_text, resume_text) is False


def test_verify_grounding_drops_ungrounded_reasons() -> None:
    """Verify verify_grounding drops ungrounded reasons and sets grounded=False."""
    exp = Explanation(
        fit_score=85,
        reasons=[
            Reason(claim="Good fit.", evidence="Python, FastAPI", source="job"),
            Reason(claim="Fake fit.", evidence="invented quote not in text", source="job"),
        ],
    )
    checked = verify_grounding(exp, "Python, FastAPI and PostgreSQL", "Backend dev")
    assert checked.grounded is False
    assert len(checked.reasons) == 1
    assert checked.reasons[0].evidence == "Python, FastAPI"


def test_explain_matches_fallback_on_failure_or_ungrounded() -> None:
    """Verify LLM failure or 100% ungrounded output falls back to grounded template."""
    profile = ResumeProfile(headline="Backend Dev", skills=["python", "fastapi"])
    m1 = _sample_match(1)
    m2 = _sample_match(2)

    # Provider fails for m1, returns ungrounded quote for m2
    provider = MockProvider(
        responses=[
            RuntimeError("timeout"),
            {
                "fit_score": 90,
                "reasons": [
                    {"claim": "Fake.", "evidence": "totally fabricated quote", "source": "job"}
                ],
                "missing_skills": [],
                "concerns": [],
            },
        ]
    )
    out = explain_matches(
        conn=None,
        matches=[m1, m2],
        profile=profile,
        resume_text="Python and FastAPI developer",
        resume_hash="rhash",
        provider=provider,
        top_n=2,
    )
    for m in out:
        assert m.explanation is not None
        assert m.explanation.fallback is True
        job_text = f"{m.job.title}\n{m.job.description}"
        for reason in m.explanation.reasons:
            assert is_grounded(reason, job_text, "Python and FastAPI developer")


def test_explain_matches_cache_hit_avoids_second_llm_call(monkeypatch) -> None:
    """Verify cached explanations are returned without calling the LLM provider again."""
    cache_store: dict[tuple[str, int, str], Explanation] = {}

    def fake_get_cached(conn, resume_hash: str, job_ids: list[int], prompt_version: str):
        return {
            jid: cache_store[(resume_hash, jid, prompt_version)]
            for jid in job_ids
            if (resume_hash, jid, prompt_version) in cache_store
        }

    def fake_save_cached(
        conn, resume_hash: str, job_id: int, prompt_version: str, exp: Explanation
    ) -> None:
        cache_store[(resume_hash, job_id, prompt_version)] = exp

    monkeypatch.setattr("app.matching.explain.get_cached_explanations", fake_get_cached)
    monkeypatch.setattr("app.matching.explain.save_cached_explanation", fake_save_cached)

    profile = ResumeProfile(headline="Backend Dev", skills=["python", "fastapi"])
    provider = MockProvider(
        responses=[
            {
                "fit_score": 88,
                "reasons": [
                    {
                        "claim": "Strong Python/FastAPI fit.",
                        "evidence": "Python, FastAPI, and PostgreSQL",
                        "source": "job",
                    }
                ],
                "missing_skills": [],
                "concerns": [],
            }
        ]
    )

    first = explain_matches(
        conn=object(),  # type: ignore[arg-type]
        matches=[_sample_match(42)],
        profile=profile,
        resume_text="Python developer",
        resume_hash="rhash-1",
        provider=provider,
        top_n=1,
    )
    assert provider.calls == 1
    assert first[0].explanation is not None
    assert first[0].explanation.fit_score == 88

    second = explain_matches(
        conn=object(),  # type: ignore[arg-type]
        matches=[_sample_match(42)],
        profile=profile,
        resume_text="Python developer",
        resume_hash="rhash-1",
        provider=provider,
        top_n=1,
    )
    assert provider.calls == 1
    assert second[0].explanation is not None
    assert second[0].explanation.fit_score == 88
