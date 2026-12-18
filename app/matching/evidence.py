"""Requirement-to-resume evidence mapping with grounding verification and caching."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.config import Settings, get_settings
from app.llm.base import LLMProvider, generate_structured
from app.llm.gemini import GeminiProvider
from app.llm.prompts import EVIDENCE_MAP_V1, EVIDENCE_MAP_VERSION
from app.matching.explain import _normalize_text
from app.models import EvidenceMap, Job, RequirementEvidence, ResumeProfile
from app.nlp.skills import extract_skills, normalize
from app.repository import get_cached_evidence_map, save_cached_evidence_map

if TYPE_CHECKING:
    import psycopg

logger = logging.getLogger(__name__)


def _quote_in_text(quote: str | None, source_text: str) -> bool:
    """Return True if `quote` is non-empty and appears in normalized `source_text`."""
    if not quote:
        return False
    quote_norm = _normalize_text(quote)
    if not quote_norm:
        return False
    return quote_norm in _normalize_text(source_text)


def verify_evidence_map(
    evidence_map: EvidenceMap,
    job_text: str,
    resume_text: str,
) -> EvidenceMap:
    """Verify every quote in `evidence_map` and downgrade ungrounded items to unverified."""
    all_grounded = True
    verified_items: list[RequirementEvidence] = []

    for item in evidence_map.requirements:
        job_quote = item.job_quote
        if job_quote and not _quote_in_text(job_quote, job_text):
            job_quote = None
            all_grounded = False

        resume_quote = item.resume_quote
        status = item.status
        rationale = item.rationale

        if resume_quote and not _quote_in_text(resume_quote, resume_text):
            resume_quote = None
            status = "unverified"
            all_grounded = False
            rationale = (rationale + " (ungrounded quote removed)").strip()
        elif status in ("supported", "partially_supported") and not resume_quote:
            status = "unverified"
            all_grounded = False

        canon_skills = [s for raw in item.skills if (s := normalize(raw)) is not None]
        verified_items.append(
            item.model_copy(
                update={
                    "status": status,
                    "resume_quote": resume_quote,
                    "job_quote": job_quote,
                    "skills": list(dict.fromkeys(canon_skills or item.skills)),
                    "rationale": rationale,
                }
            )
        )

    return evidence_map.model_copy(
        update={
            "requirements": verified_items,
            "grounded": all_grounded,
        }
    )


def _find_matching_line(lines: list[str], tokens: list[str]) -> str | None:
    """Return the first line containing any normalized token, truncated to 180 chars."""
    for line in lines:
        line_norm = _normalize_text(line)
        for token in tokens:
            tok_norm = _normalize_text(token)
            if tok_norm and tok_norm in line_norm:
                return line[:180]
    return None


def fallback_evidence_map(
    job: Job,
    profile: ResumeProfile,
    resume_text: str,
    resume_hash: str,
) -> EvidenceMap:
    """Build a deterministic EvidenceMap from job skills/lines and exact resume quotes."""
    job_text = f"{job.title}\n{job.description}"
    resume_lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    job_lines = [line.strip() for line in job_text.splitlines() if line.strip()]

    cand_skills = {s.strip().lower() for s in profile.skills if s.strip()}
    cand_skills.update(extract_skills(resume_text))
    job_skills = job.skills or extract_skills(job_text)

    requirements: list[RequirementEvidence] = []
    for skill in job_skills[:8]:
        resume_quote = _find_matching_line(resume_lines, [skill])
        job_quote = _find_matching_line(job_lines, [skill])
        if skill in cand_skills and resume_quote:
            requirements.append(
                RequirementEvidence(
                    requirement=f"Experience with {skill}",
                    status="supported",
                    resume_quote=resume_quote,
                    job_quote=job_quote,
                    skills=[skill],
                    rationale=f"Resume explicitly mentions {skill}.",
                )
            )
        elif resume_quote:
            requirements.append(
                RequirementEvidence(
                    requirement=f"Experience with {skill}",
                    status="partially_supported",
                    resume_quote=resume_quote,
                    job_quote=job_quote,
                    skills=[skill],
                    rationale=f"Resume references {skill} in context.",
                )
            )
        else:
            requirements.append(
                RequirementEvidence(
                    requirement=f"Experience with {skill}",
                    status="unverified",
                    resume_quote=None,
                    job_quote=job_quote,
                    skills=[skill],
                    rationale=f"No direct mention of {skill} found in resume text.",
                )
            )

    if not requirements and job_lines:
        requirements.append(
            RequirementEvidence(
                requirement=job.title,
                status="unverified",
                resume_quote=None,
                job_quote=job_lines[0][:180],
                skills=[],
                rationale="No overlapping canonical skills detected.",
            )
        )

    return EvidenceMap(
        job_id=job.id or 0,
        resume_hash=resume_hash,
        requirements=requirements,
        grounded=True,
        fallback=True,
    )


def build_evidence_map(
    conn: psycopg.Connection | None,
    job: Job,
    profile: ResumeProfile,
    resume_text: str,
    resume_hash: str,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> EvidenceMap:
    """Build (or load cached) grounded EvidenceMap linking job requirements to resume quotes."""
    cfg = settings or get_settings()
    if conn is not None and job.id is not None:
        cached = get_cached_evidence_map(conn, resume_hash, job.id, EVIDENCE_MAP_VERSION)
        if cached is not None:
            return cached

    active_provider = provider
    if active_provider is None and cfg.has_llm_key and cfg.llm_provider == "gemini":
        active_provider = GeminiProvider()

    job_text = f"{job.title}\n{job.description}"
    result: EvidenceMap | None = None

    if active_provider is not None:
        prompt = EVIDENCE_MAP_V1.format(
            job_id=job.id or 0,
            resume_hash=resume_hash,
            resume_text=resume_text[:6000],
            title=job.title,
            company=job.company,
            job_text=job_text[:6000],
        )
        raw = generate_structured(
            active_provider,
            prompt,
            EvidenceMap,
            retries=1,
            timeout=float(cfg.llm_timeout_seconds),
        )
        if raw is not None and raw.requirements:
            checked = verify_evidence_map(raw, job_text, resume_text)
            result = checked.model_copy(
                update={
                    "job_id": job.id or raw.job_id,
                    "resume_hash": resume_hash,
                    "fallback": False,
                }
            )

    if result is None:
        result = fallback_evidence_map(job, profile, resume_text, resume_hash)

    if conn is not None and job.id is not None:
        save_cached_evidence_map(conn, resume_hash, job.id, EVIDENCE_MAP_VERSION, result)

    return result
