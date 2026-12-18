"""Career simulator: estimate score and requirement impact of simulated skills/projects."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from app.config import Settings, get_settings
from app.llm.base import LLMProvider
from app.matching.evidence import build_evidence_map
from app.matching.rank import FeedbackSignals, RankingWeights, rank_candidates
from app.models import (
    Job,
    ResumeProfile,
    SimulatedRequirementDelta,
    SimulationRequest,
    SimulationResult,
)
from app.nlp.embeddings import embed, job_embedding_text
from app.nlp.skills import extract_skills
from app.repository import get_feedback_skill_sets, get_job_embedding
from app.resume.profile import normalize_profile_skills, resume_embedding_text

if TYPE_CHECKING:
    import psycopg

logger = logging.getLogger(__name__)


def _safe_embed(text: str) -> list[float]:
    """Compute embedding, falling back to a unit vector if sentence-transformers cannot load."""
    try:
        return embed([text])[0].tolist()
    except (ImportError, OSError) as exc:
        logger.warning("Embedding model unavailable (%s); using unit fallback vector.", exc)
        val = 1.0 / np.sqrt(384.0)
        return [float(val)] * 384


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity in [0.0, 1.0] safely."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(0.0, min(1.0, sim))


def simulate_growth(
    conn: psycopg.Connection | None,
    job: Job,
    profile: ResumeProfile,
    resume_text: str,
    resume_hash: str,
    request: SimulationRequest,
    resume_id: int | None = None,
    resume_embedding: Sequence[float] | None = None,
    job_embedding: Sequence[float] | None = None,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> SimulationResult:
    """Simulate adding skills or a project in-memory without mutating real resume data."""
    cfg = settings or get_settings()
    weights = RankingWeights.from_settings(cfg)

    raw_additions = list(request.added_skills)
    if request.completed_project:
        raw_additions.extend(extract_skills(request.completed_project))

    added_canonical, _ = normalize_profile_skills(raw_additions)
    real_skills_set = {s.strip().lower() for s in profile.skills if s.strip()}
    newly_added = [s for s in added_canonical if s not in real_skills_set]

    sim_skills = list(dict.fromkeys([*profile.skills, *newly_added]))
    sim_target_roles = list(profile.target_roles)
    if request.completed_project and request.completed_project.strip():
        sim_headline = f"{profile.headline} ({request.completed_project.strip()[:80]})"
    else:
        sim_headline = profile.headline

    sim_profile = profile.model_copy(
        update={
            "headline": sim_headline,
            "skills": sim_skills,
            "target_roles": sim_target_roles,
        }
    )

    # Resolve embeddings (reuse stored vectors when available).
    job_vec: Sequence[float] | None = job_embedding or (
        get_job_embedding(conn, job.id) if (conn is not None and job.id is not None) else None
    )
    if job_vec is None:
        job_vec = _safe_embed(job_embedding_text(job.title, job.description))

    real_vec: Sequence[float] = (
        resume_embedding
        if resume_embedding is not None
        else _safe_embed(resume_embedding_text(profile))
    )
    sim_vec: Sequence[float] = (
        _safe_embed(resume_embedding_text(sim_profile))
        if newly_added or request.completed_project
        else real_vec
    )

    before_sem = _cosine_similarity(real_vec, job_vec)
    after_sem = _cosine_similarity(sim_vec, job_vec)

    feedback: FeedbackSignals | None = None
    if conn is not None and resume_id is not None:
        up_sets, down_sets = get_feedback_skill_sets(conn, resume_id)
        feedback = FeedbackSignals(up_skill_sets=up_sets, down_skill_sets=down_sets)

    before_match = rank_candidates(
        profile, [(job, before_sem)], weights=weights, feedback=feedback
    )[0]
    after_match = rank_candidates(
        sim_profile, [(job, after_sem)], weights=weights, feedback=feedback
    )[0]
    score_delta = round(after_match.score.total - before_match.score.total, 6)

    # Diff against real EvidenceMap without mutating cached real evidence.
    evidence_map = build_evidence_map(
        conn,
        job=job,
        profile=profile,
        resume_text=resume_text,
        resume_hash=resume_hash,
        provider=provider,
        settings=cfg,
    )
    added_set = set(newly_added)
    improved: list[SimulatedRequirementDelta] = []
    for req in evidence_map.requirements:
        if req.status == "supported":
            continue
        req_skills = {s.strip().lower() for s in req.skills if s.strip()}
        if req_skills & added_set:
            improved.append(
                SimulatedRequirementDelta(
                    requirement=req.requirement,
                    before_status=req.status,
                    after_status="supported",
                    is_simulated=True,
                )
            )

    delta_pct = round(score_delta * 100, 1)
    sign = "+" if delta_pct >= 0 else ""
    explanation = (
        f"Simulated adding {len(newly_added)} skill(s) ({', '.join(newly_added) or 'none'}): "
        f"estimated fit changes by {sign}{delta_pct} pts "
        f"({before_match.score.total:.3f} -> {after_match.score.total:.3f}), "
        f"covering {len(improved)} additional requirement(s)."
    )

    return SimulationResult(
        job_id=job.id or request.job_id,
        before_score=before_match.score,
        after_score=after_match.score,
        score_delta=score_delta,
        improved_requirements=improved,
        simulated_skills=newly_added,
        explanation=explanation,
        is_simulated=True,
    )
