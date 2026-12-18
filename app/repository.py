"""Database repository functions for jobs and matching."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from app.models import (
    AnswerFeedback,
    EvidenceMap,
    Explanation,
    InterviewQuestion,
    InterviewSession,
    Job,
    Preferences,
    ResumeProfile,
    Seniority,
)
from app.resume.profile import resume_content_hash

if TYPE_CHECKING:
    import psycopg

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


_SENIORITY_ORDER: list[Seniority] = ["intern", "junior", "mid", "senior", "lead"]


def _format_vector(embedding: Sequence[float]) -> str:
    """Format a float sequence as a pgvector literal."""
    return "[" + ",".join(f"{float(x):.8f}" for x in embedding) + "]"


def _allowed_seniorities(
    min_level: Seniority | None,
    max_level: Seniority | None,
) -> list[str] | None:
    """Return allowed seniority strings for a [min, max] range, or None if unconstrained."""
    low = _SENIORITY_ORDER.index(min_level) if min_level in _SENIORITY_ORDER else 0
    high = (
        _SENIORITY_ORDER.index(max_level)
        if max_level in _SENIORITY_ORDER
        else len(_SENIORITY_ORDER) - 1
    )
    if low == 0 and high == len(_SENIORITY_ORDER) - 1:
        return None
    if low > high:
        return []
    return list(_SENIORITY_ORDER[low : high + 1])


def build_search_query(
    embedding: Sequence[float],
    filters: Preferences | None,
    k: int,
    resume_id: int | None = None,
) -> tuple[str, list[Any]]:
    """Build a single SQL query combining hard filters and pgvector cosine distance."""
    vec_literal = _format_vector(embedding)
    where_clauses = ["is_active = TRUE", "embedding IS NOT NULL"]
    where_params: list[Any] = []

    if filters is not None:
        if filters.remote_only:
            where_clauses.append("is_remote = TRUE")

        locs = [loc.strip() for loc in filters.locations if loc.strip()]
        if locs:
            patterns = list(
                dict.fromkeys([f"%{loc}%" for loc in locs] + ["%worldwide%", "%anywhere%"])
            )
            where_clauses.append("location ILIKE ANY(%s)")
            where_params.append(patterns)

        for kw in filters.never_keywords:
            cleaned = kw.strip()
            if cleaned:
                where_clauses.append("NOT (title ILIKE %s OR description ILIKE %s)")
                like = f"%{cleaned}%"
                where_params.extend([like, like])

        companies = [c.strip().lower() for c in filters.never_companies if c.strip()]
        if companies:
            where_clauses.append("NOT (LOWER(company) = ANY(%s))")
            where_params.append(companies)

        allowed = _allowed_seniorities(filters.min_seniority, filters.max_seniority)
        if allowed is not None:
            where_clauses.append("seniority = ANY(%s)")
            where_params.append(allowed)

    effective_resume_id = resume_id if resume_id is not None else (
        filters.resume_id if filters is not None else None
    )
    if effective_resume_id is not None:
        where_clauses.append(
            "NOT EXISTS ("
            "SELECT 1 FROM feedback f "
            "WHERE f.resume_id = %s AND f.job_id = jobs.id AND f.signal = 'never_job'"
            ")"
        )
        where_params.append(effective_resume_id)

    where_sql = " AND ".join(where_clauses)
    sql = f"""
    SELECT
        id, source, source_id, title, company, location, is_remote,
        seniority, skills, description, url, posted_at, content_hash,
        1 - (embedding <=> %s::vector) AS similarity
    FROM jobs
    WHERE {where_sql}
    ORDER BY embedding <=> %s::vector
    LIMIT %s;
    """
    params: list[Any] = [vec_literal, *where_params, vec_literal, k]
    return sql, params


def search_jobs(
    conn: psycopg.Connection,
    embedding: Sequence[float],
    filters: Preferences | None = None,
    k: int = 200,
    resume_id: int | None = None,
) -> list[tuple[Job, float]]:
    """Retrieve up to `k` active jobs matching hard filters, ordered by cosine similarity."""
    sql, params = build_search_query(embedding, filters, k, resume_id=resume_id)
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    results: list[tuple[Job, float]] = []
    for row in rows:
        job = Job(
            id=int(row[0]),
            source=str(row[1]),
            source_id=str(row[2]),
            title=str(row[3]),
            company=str(row[4]),
            location=row[5],
            is_remote=bool(row[6]),
            seniority=row[7],
            skills=list(row[8] or []),
            description=str(row[9]),
            url=row[10],
            posted_at=row[11],
            content_hash=str(row[12]),
        )
        results.append((job, float(row[13])))
    return results


def get_resume_data(
    conn: psycopg.Connection,
    resume_id: int,
) -> tuple[str, str, ResumeProfile, list[float] | None, Preferences] | None:
    """Load resume raw_text, content_hash, profile, embedding, and preferences."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                r.raw_text,
                r.content_hash,
                r.profile,
                r.embedding::text,
                COALESCE(p.remote_only, FALSE),
                COALESCE(p.locations, '{}'),
                COALESCE(p.never_keywords, '{}'),
                COALESCE(p.never_companies, '{}'),
                p.min_seniority,
                p.max_seniority
            FROM resumes r
            LEFT JOIN preferences p ON p.resume_id = r.id
            WHERE r.id = %s;
            """,
            (resume_id,),
        )
        row = cur.fetchone()
    if row is None:
        return None

    profile = ResumeProfile.model_validate(row[2])
    embedding = json.loads(row[3]) if row[3] else None
    prefs = Preferences(
        resume_id=resume_id,
        remote_only=bool(row[4]),
        locations=list(row[5] or []),
        never_keywords=list(row[6] or []),
        never_companies=list(row[7] or []),
        min_seniority=row[8],
        max_seniority=row[9],
    )
    return str(row[0]), str(row[1]), profile, embedding, prefs


def get_feedback_skill_sets(
    conn: psycopg.Connection,
    resume_id: int,
) -> tuple[tuple[frozenset[str], ...], tuple[frozenset[str], ...]]:
    """Return (up_skill_sets, down_skill_sets) from prior feedback for `resume_id`."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT f.signal, j.skills
            FROM feedback f
            JOIN jobs j ON j.id = f.job_id
            WHERE f.resume_id = %s AND f.signal IN ('up', 'down');
            """,
            (resume_id,),
        )
        rows = cur.fetchall()

    up_sets: list[frozenset[str]] = []
    down_sets: list[frozenset[str]] = []
    for signal, skills in rows:
        skill_set = frozenset(s.strip().lower() for s in (skills or []) if s.strip())
        if signal == "up":
            up_sets.append(skill_set)
        elif signal == "down":
            down_sets.append(skill_set)
    return tuple(up_sets), tuple(down_sets)


def get_cached_explanations(
    conn: psycopg.Connection,
    resume_hash: str,
    job_ids: Sequence[int],
    prompt_version: str,
) -> dict[int, Explanation]:
    """Load cached Explanation objects keyed by job_id."""
    if not job_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT job_id, explanation
            FROM explanations
            WHERE resume_hash = %s AND prompt_version = %s AND job_id = ANY(%s);
            """,
            (resume_hash, prompt_version, list(job_ids)),
        )
        rows = cur.fetchall()
    return {int(row[0]): Explanation.model_validate(row[1]) for row in rows}


def save_cached_explanation(
    conn: psycopg.Connection,
    resume_hash: str,
    job_id: int,
    prompt_version: str,
    explanation: Explanation,
) -> None:
    """Persist an Explanation in the explanations cache table."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO explanations (resume_hash, job_id, prompt_version, explanation)
            VALUES (%s, %s, %s, %s::jsonb)
            ON CONFLICT (resume_hash, job_id, prompt_version) DO UPDATE SET
                explanation = EXCLUDED.explanation,
                created_at = now();
            """,
            (resume_hash, job_id, prompt_version, json.dumps(explanation.model_dump())),
        )
    conn.commit()


def update_preferences(
    conn: psycopg.Connection,
    resume_id: int,
    prefs: Preferences,
) -> Preferences:
    """Upsert preferences for `resume_id` and return the saved Preferences."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO preferences (
                resume_id, remote_only, locations, never_keywords,
                never_companies, min_seniority, max_seniority, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, now())
            ON CONFLICT (resume_id) DO UPDATE SET
                remote_only = EXCLUDED.remote_only,
                locations = EXCLUDED.locations,
                never_keywords = EXCLUDED.never_keywords,
                never_companies = EXCLUDED.never_companies,
                min_seniority = EXCLUDED.min_seniority,
                max_seniority = EXCLUDED.max_seniority,
                updated_at = now();
            """,
            (
                resume_id,
                prefs.remote_only,
                prefs.locations,
                prefs.never_keywords,
                prefs.never_companies,
                prefs.min_seniority,
                prefs.max_seniority,
            ),
        )
    conn.commit()
    return prefs.model_copy(update={"resume_id": resume_id})


def update_resume_skills(
    conn: psycopg.Connection,
    resume_id: int,
    skills: list[str],
    embedding: Sequence[float] | None = None,
) -> ResumeProfile | None:
    """Update the skills list inside a resume's JSONB profile and optional embedding."""
    data = get_resume_data(conn, resume_id)
    if data is None:
        return None
    _, _, profile, _, _ = data
    updated = profile.model_copy(update={"skills": skills})
    vec_literal = _format_vector(embedding) if embedding is not None else None
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE resumes
            SET profile = %s::jsonb,
                embedding = COALESCE(%s::vector, embedding)
            WHERE id = %s;
            """,
            (json.dumps(updated.model_dump()), vec_literal, resume_id),
        )
    conn.commit()
    return updated


def record_feedback(
    conn: psycopg.Connection,
    resume_id: int,
    job_id: int,
    signal: str,
) -> int:
    """Persist feedback; for 'never_company', append the job's company to preferences."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO feedback (resume_id, job_id, signal)
            VALUES (%s, %s, %s)
            RETURNING id;
            """,
            (resume_id, job_id, signal),
        )
        row = cur.fetchone()
        assert row is not None
        feedback_id = int(row[0])

        if signal == "never_company":
            cur.execute("SELECT company FROM jobs WHERE id = %s;", (job_id,))
            job_row = cur.fetchone()
            if job_row and job_row[0]:
                company = str(job_row[0]).strip()
                cur.execute(
                    """
                    INSERT INTO preferences (resume_id, never_companies, updated_at)
                    VALUES (%s, ARRAY[%s]::text[], now())
                    ON CONFLICT (resume_id) DO UPDATE SET
                        never_companies = CASE
                            WHEN EXISTS (
                                SELECT 1 FROM unnest(preferences.never_companies) AS c
                                WHERE LOWER(c) = LOWER(%s)
                            )
                            THEN preferences.never_companies
                            ELSE array_append(preferences.never_companies, %s)
                        END,
                        updated_at = now();
                    """,
                    (resume_id, company, company, company),
                )
    conn.commit()
    return feedback_id


def get_job_by_id(conn: psycopg.Connection, job_id: int) -> Job | None:
    """Fetch a single Job by its primary key id."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                id, source, source_id, title, company, location, is_remote,
                seniority, skills, description, url, posted_at, content_hash
            FROM jobs
            WHERE id = %s;
            """,
            (job_id,),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return Job(
        id=int(row[0]),
        source=str(row[1]),
        source_id=str(row[2]),
        title=str(row[3]),
        company=str(row[4]),
        location=row[5],
        is_remote=bool(row[6]),
        seniority=row[7],
        skills=list(row[8] or []),
        description=str(row[9]),
        url=row[10],
        posted_at=row[11],
        content_hash=str(row[12]),
    )


def get_cached_evidence_map(
    conn: psycopg.Connection,
    resume_hash: str,
    job_id: int,
    prompt_version: str,
) -> EvidenceMap | None:
    """Load a cached EvidenceMap by (resume_hash, job_id, prompt_version)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT evidence
            FROM evidence_maps
            WHERE resume_hash = %s AND job_id = %s AND prompt_version = %s;
            """,
            (resume_hash, job_id, prompt_version),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return EvidenceMap.model_validate(row[0])


def save_cached_evidence_map(
    conn: psycopg.Connection,
    resume_hash: str,
    job_id: int,
    prompt_version: str,
    evidence_map: EvidenceMap,
) -> None:
    """Persist an EvidenceMap in the evidence_maps cache table."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO evidence_maps (resume_hash, job_id, prompt_version, evidence)
            VALUES (%s, %s, %s, %s::jsonb)
            ON CONFLICT (resume_hash, job_id, prompt_version) DO UPDATE SET
                evidence = EXCLUDED.evidence,
                created_at = now();
            """,
            (resume_hash, job_id, prompt_version, json.dumps(evidence_map.model_dump())),
        )
    conn.commit()


def get_job_embedding(conn: psycopg.Connection, job_id: int) -> list[float] | None:
    """Return the stored embedding vector for `job_id`, or None if unavailable."""
    with conn.cursor() as cur:
        cur.execute("SELECT embedding::text FROM jobs WHERE id = %s;", (job_id,))
        row = cur.fetchone()
    if row is None or not row[0]:
        return None
    return json.loads(row[0])


def create_interview_session(
    conn: psycopg.Connection,
    resume_id: int,
    job_id: int,
    questions: Sequence[InterviewQuestion],
) -> InterviewSession:
    """Persist a new InterviewSession and return it."""
    q_json = json.dumps([q.model_dump() for q in questions])
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO interview_sessions (resume_id, job_id, questions, answers)
            VALUES (%s, %s, %s::jsonb, '[]'::jsonb)
            RETURNING id;
            """,
            (resume_id, job_id, q_json),
        )
        row = cur.fetchone()
        assert row is not None
        session_id = int(row[0])
    conn.commit()
    return InterviewSession(
        session_id=session_id,
        resume_id=resume_id,
        job_id=job_id,
        questions=list(questions),
        answers=[],
    )


def get_interview_session(
    conn: psycopg.Connection,
    session_id: int,
) -> InterviewSession | None:
    """Load an InterviewSession by id."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, resume_id, job_id, questions, answers
            FROM interview_sessions
            WHERE id = %s;
            """,
            (session_id,),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return InterviewSession(
        session_id=int(row[0]),
        resume_id=int(row[1]),
        job_id=int(row[2]),
        questions=[InterviewQuestion.model_validate(q) for q in (row[3] or [])],
        answers=[AnswerFeedback.model_validate(a) for a in (row[4] or [])],
    )


def append_interview_answer(
    conn: psycopg.Connection,
    session_id: int,
    feedback: AnswerFeedback,
) -> InterviewSession | None:
    """Append an AnswerFeedback entry to an existing interview session."""
    session = get_interview_session(conn, session_id)
    if session is None:
        return None
    updated_answers = [
        a for a in session.answers if a.question_id != feedback.question_id
    ] + [feedback]
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE interview_sessions
            SET answers = %s::jsonb
            WHERE id = %s;
            """,
            (json.dumps([a.model_dump() for a in updated_answers]), session_id),
        )
    conn.commit()
    return session.model_copy(update={"answers": updated_answers})

