"""Grounded LLM match explanations with evidence verification, caching, and fallback."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from app.config import Settings, get_settings
from app.llm.base import LLMProvider, generate_structured
from app.llm.gemini import GeminiProvider
from app.llm.prompts import EXPLAIN_MATCH_V1, EXPLAIN_MATCH_VERSION
from app.models import Explanation, Match, Reason, ResumeProfile
from app.repository import get_cached_explanations, save_cached_explanation

if TYPE_CHECKING:
    import psycopg

logger = logging.getLogger(__name__)


def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for grounding checks."""
    no_punct = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(no_punct.split())


def is_grounded(reason: Reason, job_text: str, resume_text: str) -> bool:
    """Return True iff `reason.evidence` appears in the declared source text."""
    evidence_norm = _normalize_text(reason.evidence)
    if not evidence_norm:
        return False
    source_text = job_text if reason.source == "job" else resume_text
    source_norm = _normalize_text(source_text)
    return evidence_norm in source_norm


def verify_grounding(explanation: Explanation, job_text: str, resume_text: str) -> Explanation:
    """Drop any ungrounded reasons and set `grounded=False` if any were removed."""
    kept = [r for r in explanation.reasons if is_grounded(r, job_text, resume_text)]
    dropped_any = len(kept) < len(explanation.reasons)
    return explanation.model_copy(update={"reasons": kept, "grounded": not dropped_any})


def template_fallback(
    match: Match,
    job_text: str = "",
    resume_text: str = "",
) -> Explanation:
    """Build a deterministic template explanation from matched skills."""
    effective_job_text = job_text or f"{match.job.title}\n{match.job.description}"
    fit_score = max(0, min(100, round(match.score.total * 100)))

    reasons: list[Reason] = []
    if match.matched_skills:
        skills_display = ", ".join(match.matched_skills[:5])
        claim = f"Uses {skills_display}, which appear in your resume."
        job_norm = _normalize_text(effective_job_text)
        for skill in match.matched_skills:
            if _normalize_text(skill) in job_norm:
                reasons.append(Reason(claim=claim, evidence=skill, source="job"))
                break

    return Explanation(
        fit_score=fit_score,
        reasons=reasons,
        missing_skills=list(match.missing_skills),
        concerns=[],
        grounded=True,
        fallback=True,
    )


def explain_one(
    match: Match,
    profile: ResumeProfile,
    resume_text: str,
    provider: LLMProvider | None,
    timeout: float,
) -> Explanation:
    """Generate and grounding-check an Explanation for a single Match."""
    job_text = f"{match.job.title}\n{match.job.description}"
    if provider is None:
        return template_fallback(match, job_text, resume_text)

    prompt = EXPLAIN_MATCH_V1.format(
        headline=profile.headline,
        seniority=profile.seniority,
        skills=", ".join(profile.skills) or "none",
        resume_text=resume_text[:6000],
        title=match.job.title,
        company=match.job.company,
        job_text=job_text[:6000],
    )
    raw = generate_structured(provider, prompt, Explanation, retries=1, timeout=timeout)
    if raw is None:
        return template_fallback(match, job_text, resume_text)

    checked = verify_grounding(raw, job_text, resume_text)
    if not checked.reasons:
        fb = template_fallback(match, job_text, resume_text)
        return fb.model_copy(update={"grounded": checked.grounded})
    return checked


def explain_matches(
    conn: psycopg.Connection | None,
    matches: Sequence[Match],
    profile: ResumeProfile,
    resume_text: str,
    resume_hash: str,
    provider: LLMProvider | None = None,
    top_n: int | None = None,
    settings: Settings | None = None,
) -> list[Match]:
    """Attach grounded explanations (cached or concurrent) to the top `top_n` matches."""
    cfg = settings or get_settings()
    n = top_n if top_n is not None else cfg.explain_top_n
    result_matches = list(matches)
    target_matches = result_matches[:n]
    if not target_matches:
        return result_matches

    active_provider = provider
    if active_provider is None and cfg.has_llm_key and cfg.llm_provider == "gemini":
        active_provider = GeminiProvider()

    target_ids = [m.job.id for m in target_matches if m.job.id is not None]
    cached: dict[int, Explanation] = {}
    if conn is not None and target_ids:
        cached = get_cached_explanations(conn, resume_hash, target_ids, EXPLAIN_MATCH_VERSION)

    uncached: list[Match] = []
    for m in target_matches:
        if m.job.id is not None and m.job.id in cached:
            m.explanation = cached[m.job.id]
        else:
            uncached.append(m)

    if uncached:
        timeout = float(cfg.llm_timeout_seconds)
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [
                executor.submit(explain_one, m, profile, resume_text, active_provider, timeout)
                for m in uncached
            ]
            for m, fut in zip(uncached, futures, strict=True):
                exp = fut.result()
                m.explanation = exp
                if conn is not None and m.job.id is not None:
                    save_cached_explanation(
                        conn,
                        resume_hash,
                        m.job.id,
                        EXPLAIN_MATCH_VERSION,
                        exp,
                    )

    return result_matches
