"""Unit tests for HTML cleaning, content hashing, seed loading, and Remotive mapping."""

import httpx
import pytest

from app.ingest.clean import content_hash, html_to_text
from app.ingest.remotive import fetch_jobs
from app.ingest.seed import load_seed_jobs


def test_html_to_text_strips_tags_and_preserves_list_items() -> None:
    """Verify HTML tags and scripts are stripped while list items stay on separate lines."""
    raw = (
        "<div><h1>Backend   Engineer</h1>"
        "<script>alert('xss')</script>"
        "<p>We use   <strong>Python &amp; FastAPI</strong>.</p>"
        "<ul><li>Build APIs</li><li>Write   tests</li></ul></div>"
    )
    cleaned = html_to_text(raw)
    assert "alert" not in cleaned
    assert "Backend Engineer" in cleaned
    assert "We use Python & FastAPI." in cleaned
    assert "- Build APIs" in cleaned
    assert "- Write tests" in cleaned
    lines = cleaned.splitlines()
    assert len(lines) == 4


def test_html_to_text_empty() -> None:
    """Verify empty HTML returns an empty string."""
    assert html_to_text("") == ""


def test_content_hash_stability() -> None:
    """Verify content_hash is deterministic and ignores surrounding whitespace."""
    h1 = content_hash("Python Dev", "Acme", "Build APIs")
    h2 = content_hash("  Python Dev ", "Acme\n", " Build APIs  ")
    h3 = content_hash("Python Dev", "OtherCo", "Build APIs")
    assert h1 == h2
    assert len(h1) == 64
    assert h1 != h3


def test_load_seed_jobs() -> None:
    """Verify data/seed_jobs.json loads ~60 valid synthetic Job objects."""
    jobs = load_seed_jobs()
    assert len(jobs) == 60
    assert all(j.source == "seed" for j in jobs)
    assert all(j.title and j.company and j.description and j.content_hash for j in jobs)


def test_remotive_fetch_jobs_with_retry() -> None:
    """Verify Remotive field mapping and single-retry behavior using MockTransport."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": "temporary"})
        payload = {
            "jobs": [
                {
                    "id": 42,
                    "title": "Senior Python Engineer",
                    "company_name": "RemoteCo",
                    "candidate_required_location": "Worldwide",
                    "publication_date": "2026-12-01T10:00:00",
                    "url": "https://remotive.com/remote-jobs/42",
                    "description": (
                        "<p>Build <b>FastAPI</b> services.</p><ul><li>PostgreSQL</li></ul>"
                    ),
                }
            ]
        }
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_jobs(limit=10, client=client)

    assert attempts == 2
    assert len(jobs) == 1
    job = jobs[0]
    assert job.source == "remotive"
    assert job.source_id == "42"
    assert job.company == "RemoteCo"
    assert job.is_remote is True
    assert "Build FastAPI services." in job.description
    assert "- PostgreSQL" in job.description


def test_remotive_fetch_jobs_raises_after_retry() -> None:
    """Verify Remotive fetch raises after exhausting its single retry."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={"error": "down"})

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        fetch_jobs(limit=5, client=client)

    assert attempts == 2
