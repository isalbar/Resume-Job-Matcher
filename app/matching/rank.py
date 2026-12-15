"""Hybrid ranking, feedback boost hook, and optional LLM re-ranking."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from app.config import Settings, get_settings
from app.llm.base import LLMProvider, generate_structured
from app.llm.prompts import RERANK_V1
from app.models import Job, Match, RerankResult, ResumeProfile, ScoreBreakdown
from app.nlp.seniority import seniority_fit
from app.nlp.skills import skill_overlap

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RankingWeights:
    """Weights for the four hybrid ranking components (must sum to 1.0)."""

    semantic: float = 0.55
    skills: float = 0.25
    seniority: float = 0.10
    recency: float = 0.10

    def validate(self) -> None:
        """Raise ValueError if component weights do not sum to 1.0."""
        total = self.semantic + self.skills + self.seniority + self.recency
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Ranking weights must sum to 1.0, got {total:.6f}")

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RankingWeights":
        """Build RankingWeights from application settings."""
        cfg = settings or get_settings()
        weights = cls(
            semantic=cfg.w_semantic,
            skills=cfg.w_skills,
            seniority=cfg.w_seniority,
            recency=cfg.w_recency,
        )
        weights.validate()
        return weights


@dataclass(frozen=True)
class FeedbackSignals:
    """Skill sets from jobs the user previously marked 'up' or 'down'."""

    up_skill_sets: tuple[frozenset[str], ...] = ()
    down_skill_sets: tuple[frozenset[str], ...] = ()


def recency_score(posted_at: datetime | None, now: datetime | None = None) -> float:
    """Score job freshness: 1.0 if <= 7 days, linear decay to 0.0 at 60 days, 0.5 if unknown."""
    if posted_at is None:
        return 0.5
    ref_now = now or datetime.now(UTC)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=UTC)
    posted_dt = posted_at if posted_at.tzinfo is not None else posted_at.replace(tzinfo=UTC)

    age_days = max(0.0, (ref_now - posted_dt).total_seconds() / 86400.0)
    if age_days <= 7.0:
        return 1.0
    if age_days >= 60.0:
        return 0.0
    return 1.0 - (age_days - 7.0) / 53.0


def _feedback_boost(job_skills: Sequence[str], feedback: FeedbackSignals | None) -> float:
    """Return +0.05 / -0.05 adjustment when sharing >= 2 skills with up/down feedback jobs."""
    if feedback is None:
        return 0.0
    job_set = {s.strip().lower() for s in job_skills if s.strip()}
    if not job_set:
        return 0.0
    boost = 0.0
    if any(len(job_set & up_set) >= 2 for up_set in feedback.up_skill_sets):
        boost += 0.05
    if any(len(job_set & down_set) >= 2 for down_set in feedback.down_skill_sets):
        boost -= 0.05
    return boost


def rank_candidates(
    profile: ResumeProfile,
    candidates: Sequence[tuple[Job, float]],
    weights: RankingWeights | None = None,
    feedback: FeedbackSignals | None = None,
    now: datetime | None = None,
) -> list[Match]:
    """Compute hybrid scores and return Match objects sorted descending."""
    active_weights = weights or RankingWeights()
    active_weights.validate()

    matches: list[Match] = []
    for job, raw_sim in candidates:
        sem_score = max(0.0, min(1.0, float(raw_sim)))
        skill_score, matched, missing = skill_overlap(profile.skills, job.skills)
        sen_score = seniority_fit(profile.seniority, job.seniority)
        rec_score = recency_score(job.posted_at, now=now)
        boost = _feedback_boost(job.skills, feedback)

        total = (
            active_weights.semantic * sem_score
            + active_weights.skills * skill_score
            + active_weights.seniority * sen_score
            + active_weights.recency * rec_score
            + boost
        )
        matches.append(
            Match(
                job=job,
                score=ScoreBreakdown(
                    semantic=round(sem_score, 6),
                    skills=round(skill_score, 6),
                    seniority=round(sen_score, 6),
                    recency=round(rec_score, 6),
                    total=round(total, 6),
                ),
                matched_skills=matched,
                missing_skills=missing,
            )
        )

    matches.sort(key=lambda m: (-m.score.total, -m.score.semantic, m.job.id or 0, m.job.source_id))
    return matches


def llm_rerank(
    profile: ResumeProfile,
    matches: Sequence[Match],
    provider: LLMProvider,
) -> list[Match]:
    """Re-order the top 20 matches using an LLM, falling back to hybrid order on failure."""
    if not matches:
        return []

    top = list(matches[:20])
    tail = list(matches[20:])
    by_id = {m.job.id: m for m in top if m.job.id is not None}
    if not by_id:
        return list(matches)

    jobs_lines = [
        f"- ID={m.job.id}: {m.job.title} | {m.job.company} | {m.job.description[:600]}"
        for m in top
        if m.job.id is not None
    ]
    prompt = RERANK_V1.format(
        headline=profile.headline,
        seniority=profile.seniority,
        skills=", ".join(profile.skills) or "none",
        target_roles=", ".join(profile.target_roles) or "none",
        jobs_block="\n".join(jobs_lines),
    )

    result = generate_structured(provider, prompt, RerankResult, retries=1)
    if result is None or not result.job_ids:
        logger.info("LLM re-rank unavailable or empty; keeping hybrid order.")
        return list(matches)

    reordered: list[Match] = []
    seen_ids: set[int] = set()
    for job_id in result.job_ids:
        if job_id in by_id and job_id not in seen_ids:
            seen_ids.add(job_id)
            reordered.append(by_id[job_id])

    for m in top:
        if m.job.id is None or m.job.id not in seen_ids:
            reordered.append(m)

    return reordered + tail
