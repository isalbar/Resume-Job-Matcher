"""Skill normalization, extraction from text, and overlap scoring."""

import json
import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

SKILLS_PATH = Path(__file__).resolve().parents[2] / "data" / "skills.json"


@lru_cache(maxsize=1)
def _load_skill_maps() -> tuple[dict[str, str], list[tuple[re.Pattern[str], str]]]:
    """Load canonical skills and compile boundary-safe regex patterns."""
    raw: dict[str, list[str]] = json.loads(SKILLS_PATH.read_text(encoding="utf-8"))
    alias_to_canonical: dict[str, str] = {}
    for canonical, aliases in raw.items():
        canon_norm = canonical.strip().lower()
        alias_to_canonical[canon_norm] = canon_norm
        for alias in aliases:
            alias_norm = alias.strip().lower()
            if alias_norm:
                alias_to_canonical[alias_norm] = canon_norm

    # Match longer tokens first so multi-word skills (e.g. "react native") precede shorter ones.
    sorted_aliases = sorted(alias_to_canonical.keys(), key=len, reverse=True)
    patterns: list[tuple[re.Pattern[str], str]] = []
    for token in sorted_aliases:
        escaped = re.escape(token)
        if len(token) == 1:
            pattern = re.compile(rf"(?<![a-z0-9_+#./]){escaped}(?![a-z0-9_+#.])", re.IGNORECASE)
        else:
            pattern = re.compile(rf"(?<![a-z0-9_+#.]){escaped}(?![a-z0-9_+#])", re.IGNORECASE)
        patterns.append((pattern, alias_to_canonical[token]))
    return alias_to_canonical, patterns


def normalize(skill: str) -> str | None:
    """Normalize a raw skill string to its canonical name, or None if unknown."""
    if not skill:
        return None
    cleaned = skill.strip().lower().strip(",;:()[]{}'\"")
    if not cleaned:
        return None
    alias_to_canonical, _ = _load_skill_maps()
    return alias_to_canonical.get(cleaned)


def extract_skills(text: str) -> list[str]:
    """Extract sorted, deduplicated canonical skills mentioned in `text`."""
    if not text:
        return []
    _, patterns = _load_skill_maps()
    found: set[str] = set()
    for pattern, canonical in patterns:
        if pattern.search(text):
            found.add(canonical)
    return sorted(found)


def skill_overlap(
    candidate: Sequence[str],
    job: Sequence[str],
) -> tuple[float, list[str], list[str]]:
    """Compute (score, matched, missing) where score = |matched| / |job skills|."""
    job_unique = list(dict.fromkeys(s.strip().lower() for s in job if s.strip()))
    if not job_unique:
        return (0.0, [], [])
    cand_set = {s.strip().lower() for s in candidate if s.strip()}
    matched = [s for s in job_unique if s in cand_set]
    missing = [s for s in job_unique if s not in cand_set]
    score = len(matched) / len(job_unique)
    return (score, matched, missing)
