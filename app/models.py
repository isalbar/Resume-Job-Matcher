"""Core Pydantic models for jobs and matching."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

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
