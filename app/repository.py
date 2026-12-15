"""Database repository functions for jobs and matching."""

from collections.abc import Sequence

import psycopg

from app.models import Job

_UPSERT_JOB_SQL = """
INSERT INTO jobs (
    source, source_id, title, company, location, is_remote,
    seniority, skills, description, url, posted_at, content_hash, is_active
)
VALUES (
    %(source)s, %(source_id)s, %(title)s, %(company)s, %(location)s, %(is_remote)s,
    %(seniority)s, %(skills)s, %(description)s, %(url)s, %(posted_at)s, %(content_hash)s, TRUE
)
ON CONFLICT (source, source_id) DO UPDATE SET
    title = EXCLUDED.title,
    company = EXCLUDED.company,
    location = EXCLUDED.location,
    is_remote = EXCLUDED.is_remote,
    seniority = EXCLUDED.seniority,
    skills = EXCLUDED.skills,
    description = EXCLUDED.description,
    url = EXCLUDED.url,
    posted_at = EXCLUDED.posted_at,
    content_hash = EXCLUDED.content_hash,
    embedding = NULL,
    is_active = TRUE,
    updated_at = now()
WHERE jobs.content_hash IS DISTINCT FROM EXCLUDED.content_hash
RETURNING (xmax = 0) AS inserted;
"""


def upsert_jobs(conn: psycopg.Connection, jobs: Sequence[Job]) -> tuple[int, int, int]:
    """Insert or update jobs idempotently, returning (inserted, updated, unchanged)."""
    if not jobs:
        return (0, 0, 0)

    inserted = 0
    updated = 0
    with conn.cursor() as cur:
        for job in jobs:
            cur.execute(
                _UPSERT_JOB_SQL,
                {
                    "source": job.source,
                    "source_id": job.source_id,
                    "title": job.title,
                    "company": job.company,
                    "location": job.location,
                    "is_remote": job.is_remote,
                    "seniority": job.seniority,
                    "skills": job.skills,
                    "description": job.description,
                    "url": job.url,
                    "posted_at": job.posted_at,
                    "content_hash": job.content_hash,
                },
            )
            row = cur.fetchone()
            if row is not None:
                if row[0]:
                    inserted += 1
                else:
                    updated += 1
    conn.commit()
    unchanged = len(jobs) - inserted - updated
    return (inserted, updated, unchanged)


def deactivate_missing(conn: psycopg.Connection, source: str, seen_ids: Sequence[str]) -> int:
    """Mark active jobs from `source` whose `source_id` is not in `seen_ids` as inactive."""
    with conn.cursor() as cur:
        if seen_ids:
            cur.execute(
                """
                UPDATE jobs
                SET is_active = FALSE, updated_at = now()
                WHERE source = %s AND is_active = TRUE AND NOT (source_id = ANY(%s));
                """,
                (source, list(seen_ids)),
            )
        else:
            cur.execute(
                """
                UPDATE jobs
                SET is_active = FALSE, updated_at = now()
                WHERE source = %s AND is_active = TRUE;
                """,
                (source,),
            )
        deactivated = cur.rowcount
    conn.commit()
    return deactivated
