"""Load synthetic seed job postings from data/seed_jobs.json."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.ingest.clean import content_hash, html_to_text
from app.models import Job

SEED_PATH = Path(__file__).resolve().parents[2] / "data" / "seed_jobs.json"


def _parse_datetime(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string if present."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _to_job(raw: dict[str, Any]) -> Job:
    """Convert a synthetic seed record into a Job model."""
    title = str(raw["title"]).strip()
    company = str(raw["company"]).strip()
    description = html_to_text(str(raw["description"]))
    return Job(
        source="seed",
        source_id=str(raw["source_id"]),
        title=title,
        company=company,
        location=raw.get("location"),
        is_remote=bool(raw.get("is_remote", True)),
        description=description,
        url=raw.get("url"),
        posted_at=_parse_datetime(raw.get("posted_at")),
        content_hash=content_hash(title, company, description),
    )


def load_seed_jobs(path: Path = SEED_PATH) -> list[Job]:
    """Load synthetic job postings from a JSON seed file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_jobs = data["jobs"] if isinstance(data, dict) else data
    return [_to_job(item) for item in raw_jobs]
