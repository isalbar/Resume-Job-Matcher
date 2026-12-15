"""Database repository functions for jobs and matching."""

import json
from collections.abc import Sequence

import psycopg

from app.models import Job, ResumeProfile
from app.resume.profile import resume_content_hash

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


def get_jobs_needing_embedding(conn: psycopg.Connection) -> list[tuple[int, str, str]]:
    """Return (id, title, description) for active jobs missing an embedding."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, title, description
            FROM jobs
            WHERE is_active = TRUE AND embedding IS NULL
            ORDER BY id;
            """
        )
        return [(int(row[0]), str(row[1]), str(row[2])) for row in cur.fetchall()]


def update_job_embeddings(
    conn: psycopg.Connection,
    items: Sequence[tuple[int, Sequence[float]]],
) -> int:
    """Persist computed embeddings for a sequence of (job_id, vector) pairs."""
    if not items:
        return 0
    with conn.cursor() as cur:
        for job_id, vec in items:
            vec_literal = "[" + ",".join(f"{float(x):.8f}" for x in vec) + "]"
            cur.execute(
                "UPDATE jobs SET embedding = %s::vector, updated_at = now() WHERE id = %s;",
                (vec_literal, job_id),
            )
    conn.commit()
    return len(items)


def save_resume(
    conn: psycopg.Connection,
    raw_text: str,
    profile: ResumeProfile,
    embedding: Sequence[float] | None = None,
) -> int:
    """Store or update a resume and ensure a default preferences row exists; return resume_id."""
    content_hash = resume_content_hash(raw_text)
    vec_literal = (
        "[" + ",".join(f"{float(x):.8f}" for x in embedding) + "]"
        if embedding is not None
        else None
    )
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO resumes (content_hash, raw_text, profile, embedding)
            VALUES (%s, %s, %s::jsonb, %s::vector)
            ON CONFLICT (content_hash) DO UPDATE SET
                profile = EXCLUDED.profile,
                embedding = COALESCE(EXCLUDED.embedding, resumes.embedding)
            RETURNING id;
            """,
            (content_hash, raw_text, json.dumps(profile.model_dump()), vec_literal),
        )
        row = cur.fetchone()
        assert row is not None
        resume_id = int(row[0])
        cur.execute(
            """
            INSERT INTO preferences (resume_id)
            VALUES (%s)
            ON CONFLICT (resume_id) DO NOTHING;
            """,
            (resume_id,),
        )
    conn.commit()
    return resume_id

