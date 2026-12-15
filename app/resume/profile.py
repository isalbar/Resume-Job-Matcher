"""Build a validated ResumeProfile from resume text with deterministic fallback."""

import argparse
import hashlib
import logging
import re

from app.config import get_settings
from app.llm.base import LLMProvider, generate_structured
from app.llm.gemini import GeminiProvider
from app.llm.prompts import RESUME_PROFILE_V1
from app.models import ResumeProfile, Seniority
from app.nlp.seniority import from_title
from app.nlp.skills import extract_skills, normalize
from app.resume.extract_text import extract_text

logger = logging.getLogger(__name__)


def resume_content_hash(raw_text: str) -> str:
    """Compute a deterministic SHA-256 hex digest for resume text."""
    return hashlib.sha256(raw_text.strip().encode("utf-8")).hexdigest()


def resume_embedding_text(profile: ResumeProfile) -> str:
    """Format headline, skills, and target roles for resume embedding."""
    parts = [
        profile.headline.strip(),
        ", ".join(profile.skills),
        ", ".join(profile.target_roles),
    ]
    return "\n".join(part for part in parts if part)


def normalize_profile_skills(skills: list[str]) -> tuple[list[str], list[str]]:
    """Normalize skills to canonical names, returning (canonical, dropped_unknowns)."""
    canonical: list[str] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for raw in skills:
        norm = normalize(raw)
        if norm is None:
            if raw.strip():
                dropped.append(raw.strip())
        elif norm not in seen:
            seen.add(norm)
            canonical.append(norm)
    return canonical, dropped


def _infer_seniority_from_text(text: str) -> Seniority:
    """Infer candidate seniority from resume keywords as a deterministic fallback."""
    head = "\n".join(text.splitlines()[:15])
    level = from_title(head)
    if level != "mid":
        return level
    lower = text.lower()
    if re.search(r"\b(intern|internship)\b", lower):
        return "intern"
    if re.search(r"\b(junior|entry[\s-]?level)\b", lower):
        return "junior"
    if re.search(r"\b(principal|staff engineer|tech lead)\b", lower):
        return "lead"
    if re.search(r"\b(senior)\b", lower):
        return "senior"
    return "mid"


def _fallback_profile(text: str) -> ResumeProfile:
    """Deterministic profile extraction when no LLM key is set or LLM fails."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    headline = lines[0][:120] if lines else "Candidate"
    skills = extract_skills(text)
    seniority = _infer_seniority_from_text(text)
    return ResumeProfile(
        headline=headline,
        skills=skills,
        seniority=seniority,
    )


def build_profile(text: str, provider: LLMProvider | None = None) -> ResumeProfile:
    """Build a validated ResumeProfile via LLM, falling back deterministically on failure."""
    active_provider = provider
    if active_provider is None:
        settings = get_settings()
        if settings.has_llm_key and settings.llm_provider == "gemini":
            active_provider = GeminiProvider()

    if active_provider is not None:
        prompt = RESUME_PROFILE_V1.format(resume_text=text[:20_000])
        profile = generate_structured(active_provider, prompt, ResumeProfile)
        if profile is not None:
            canonical, dropped = normalize_profile_skills(profile.skills)
            if dropped:
                logger.info("Dropped unrecognized resume skills: %s", dropped)
            profile.skills = canonical
            return profile

    logger.info("Using deterministic fallback for resume profile extraction.")
    return _fallback_profile(text)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: `python -m app.resume.profile path/to/resume.pdf`."""
    parser = argparse.ArgumentParser(description="Extract a ResumeProfile JSON from a resume file.")
    parser.add_argument("path", help="Path to a .pdf or .txt resume file.")
    args = parser.parse_args(argv)

    text = extract_text(args.path)
    profile = build_profile(text)
    print(profile.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
