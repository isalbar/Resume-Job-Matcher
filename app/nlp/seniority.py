"""Seniority inference from job titles and candidate-job seniority fit scoring."""

import re

from app.models import Seniority

_LEVEL_RANK: dict[Seniority, int] = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "lead": 4,
    "unknown": -1,
}

_RULES: list[tuple[re.Pattern[str], Seniority]] = [
    (re.compile(r"\b(intern|internship|trainee)\b", re.IGNORECASE), "intern"),
    (
        re.compile(r"\b(junior|jr\.?|graduate|entry[\s-]?level|associate)\b", re.IGNORECASE),
        "junior",
    ),
    (re.compile(r"\b(lead|principal|staff|head)\b", re.IGNORECASE), "lead"),
    (re.compile(r"\b(senior|sr\.?)\b", re.IGNORECASE), "senior"),
]


def from_title(title: str) -> Seniority:
    """Infer a job's seniority level from its title using ordered regex rules."""
    if not title:
        return "mid"
    for pattern, level in _RULES:
        if pattern.search(title):
            return level
    return "mid"


def seniority_fit(candidate: Seniority, job: Seniority) -> float:
    """Score seniority alignment between candidate and job in [0.0, 1.0]."""
    if candidate == "unknown" or job == "unknown":
        return 0.5
    diff = abs(_LEVEL_RANK[candidate] - _LEVEL_RANK[job])
    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.6
    if diff == 2:
        return 0.2
    return 0.0
