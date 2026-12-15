"""Core Pydantic models for jobs and matching."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]


class Job(BaseModel):
    """Normalized job posting stored in PostgreSQL."""

    id: int | None = None
    source: str
    source_id: str
    title: str
    company: str
    location: str | None = None
    is_remote: bool = True
    seniority: Seniority = "unknown"
    skills: list[str] = []
    description: str
    url: str | None = None
    posted_at: datetime | None = None
    content_hash: str


class ResumeProfile(BaseModel):
    """Structured candidate profile extracted from a resume."""

    name: str | None = None
    headline: str = Field(description="One-line summary of the candidate")
    skills: list[str] = Field(default_factory=list)
    years_experience: float = Field(ge=0, le=50, default=0)
    seniority: Seniority = "unknown"
    target_roles: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)


class Preferences(BaseModel):
    """Hard filters and user preferences for job retrieval."""

    resume_id: int | None = None
    remote_only: bool = False
    locations: list[str] = Field(default_factory=list)
    never_keywords: list[str] = Field(default_factory=list)
    never_companies: list[str] = Field(default_factory=list)
    min_seniority: Seniority | None = None
    max_seniority: Seniority | None = None
