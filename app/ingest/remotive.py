"""Fetch remote job postings from the Remotive public API."""

from datetime import datetime
from typing import Any

import httpx

from app.ingest.clean import content_hash, html_to_text
from app.models import Job

REMOTIVE_API_URL = "https://remotive.com/api/remote-jobs"


def _parse_datetime(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string if valid, otherwise return None."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _to_job(raw: dict[str, Any]) -> Job:
    """Map a single Remotive API job record into a Job model."""
    title = str(raw.get("title", "")).strip()
    company = str(raw.get("company_name", "")).strip()
    description = html_to_text(str(raw.get("description", "")))
    location = raw.get("candidate_required_location")
    return Job(
        source="remotive",
        source_id=str(raw["id"]),
        title=title,
        company=company,
        location=str(location).strip() if location else None,
        is_remote=True,
        description=description,
        url=raw.get("url"),
        posted_at=_parse_datetime(raw.get("publication_date")),
        content_hash=content_hash(title, company, description),
    )


def fetch_jobs(limit: int = 300, client: httpx.Client | None = None) -> list[Job]:
    """Fetch up to `limit` jobs from Remotive with a 30s timeout and one retry."""
    params = {"limit": limit}
    own_client = client is None
    http = client or httpx.Client(timeout=30.0)
    try:
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                response = http.get(REMOTIVE_API_URL, params=params)
                response.raise_for_status()
                payload = response.json()
                raw_jobs = payload.get("jobs", [])
                return [_to_job(item) for item in raw_jobs]
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt == 1:
                    break
        assert last_exc is not None
        raise last_exc
    finally:
        if own_client:
            http.close()
