"""Unit tests for hybrid ranking, recency decay, feedback boost, and LLM re-rank."""

from datetime import UTC, datetime, timedelta

import pytest

from app.llm.mock import MockProvider
from app.matching.rank import (
    FeedbackSignals,
    RankingWeights,
    llm_rerank,
    rank_candidates,
    recency_score,
)
from app.models import Job, ResumeProfile


def _make_job(
    job_id: int,
    title: str,
    skills: list[str],
    seniority: str = "mid",
    posted_at: datetime | None = None,
) -> Job:
    return Job(
        id=job_id,
        source="seed",
        source_id=f"seed-{job_id}",
        title=title,
        company=f"Co{job_id}",
        seniority=seniority,  # type: ignore[arg-type]
        skills=skills,
        description=f"{title} using {', '.join(skills)}",
        posted_at=posted_at,
        content_hash=f"hash-{job_id}",
    )


def test_recency_score_curve() -> None:
    """Verify recency_score handles recent, decaying, old, and unknown timestamps."""
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    assert recency_score(None, now=now) == 0.5
    assert recency_score(now - timedelta(days=3), now=now) == 1.0
    assert recency_score(now - timedelta(days=7), now=now) == 1.0
    assert recency_score(now - timedelta(days=60), now=now) == 0.0
    assert recency_score(now - timedelta(days=90), now=now) == 0.0
    mid = recency_score(now - timedelta(days=33.5), now=now)
    assert abs(mid - 0.5) < 1e-6


def test_ranking_weights_must_sum_to_one() -> None:
    """Verify RankingWeights.validate rejects weights that do not sum to 1.0."""
    bad = RankingWeights(semantic=0.5, skills=0.5, seniority=0.1, recency=0.0)
    with pytest.raises(ValueError, match="sum to 1.0"):
        bad.validate()


def test_rank_candidates_maths_and_deterministic_order() -> None:
    """Verify hybrid score breakdown and deterministic descending sort."""
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    profile = ResumeProfile(
        headline="Python Backend Engineer",
        skills=["python", "fastapi", "postgresql"],
        seniority="mid",
    )
    j1 = _make_job(1, "Backend Engineer", ["python", "fastapi"], "mid", now - timedelta(days=2))
    j2 = _make_job(2, "Senior ML Engineer", ["pytorch", "aws"], "senior", now - timedelta(days=60))

    matches = rank_candidates(profile, [(j2, 0.9), (j1, 0.8)], now=now)
    assert [m.job.id for m in matches] == [1, 2]

    top = matches[0]
    assert top.matched_skills == ["python", "fastapi"]
    assert top.missing_skills == []
    # 0.55*0.8 + 0.25*1.0 + 0.10*1.0 + 0.10*1.0 = 0.89
    assert abs(top.score.total - 0.89) < 1e-6


def test_rank_candidates_feedback_boost_hook() -> None:
    """Verify +0.05 / -0.05 boost when sharing >= 2 skills with up/down feedback jobs."""
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    profile = ResumeProfile(headline="Dev", skills=["python", "fastapi"], seniority="mid")
    j_up = _make_job(1, "Python Role", ["python", "fastapi", "docker"], "mid", now)
    j_down = _make_job(2, "PHP Role", ["php", "laravel", "mysql"], "mid", now)

    fb = FeedbackSignals(
        up_skill_sets=(frozenset({"python", "fastapi"}),),
        down_skill_sets=(frozenset({"php", "laravel"}),),
    )
    baseline = {
        m.job.id: m.score.total
        for m in rank_candidates(profile, [(j_up, 0.7), (j_down, 0.7)], now=now)
    }
    boosted = {
        m.job.id: m.score.total
        for m in rank_candidates(profile, [(j_up, 0.7), (j_down, 0.7)], feedback=fb, now=now)
    }

    assert abs((boosted[1] - baseline[1]) - 0.05) < 1e-6
    assert abs((boosted[2] - baseline[2]) + 0.05) < 1e-6


def test_llm_rerank_and_fallback() -> None:
    """Verify llm_rerank reorders matches and falls back on provider failure."""
    profile = ResumeProfile(headline="Backend Dev", skills=["python"], seniority="mid")
    j1 = _make_job(10, "Job A", ["python"])
    j2 = _make_job(20, "Job B", ["python"])
    j3 = _make_job(30, "Job C", ["python"])
    hybrid = rank_candidates(profile, [(j1, 0.9), (j2, 0.8), (j3, 0.7)])

    reranked = llm_rerank(profile, hybrid, MockProvider(responses=[{"job_ids": [30, 10]}]))
    assert [m.job.id for m in reranked] == [30, 10, 20]

    fallback = llm_rerank(profile, hybrid, MockProvider(responses=[RuntimeError("timeout")]))
    assert [m.job.id for m in fallback] == [10, 20, 30]
