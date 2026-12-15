"""Database integration tests (require running PostgreSQL + pgvector)."""

import pytest

from app.config import get_settings
from app.ingest.clean import content_hash
from app.models import Job, Preferences

pytestmark = pytest.mark.db


def _make_job(source_id: str, title: str, description: str) -> Job:
    return Job(
        source="test_phase1",
        source_id=source_id,
        title=title,
        company="TestCorp",
        location="Worldwide",
        is_remote=True,
        description=description,
        content_hash=content_hash(title, "TestCorp", description),
    )


def test_upsert_idempotency_and_deactivate_missing() -> None:
    """Verify upsert_jobs is idempotent on unchanged hashes and deactivate_missing works."""
    import psycopg

    from app.repository import deactivate_missing, upsert_jobs

    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM jobs WHERE source = 'test_phase1';")
        conn.commit()

        try:
            j1 = _make_job("1", "Backend Engineer", "Python and FastAPI")
            j2 = _make_job("2", "Frontend Engineer", "React and TypeScript")

            assert upsert_jobs(conn, [j1, j2]) == (2, 0, 0)
            assert upsert_jobs(conn, [j1, j2]) == (0, 0, 2)

            j1_updated = _make_job("1", "Backend Engineer", "Python, FastAPI, and PostgreSQL")
            assert upsert_jobs(conn, [j1_updated, j2]) == (0, 1, 1)

            deactivated = deactivate_missing(conn, "test_phase1", ["1"])
            assert deactivated == 1

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT source_id, is_active FROM jobs "
                    "WHERE source = 'test_phase1' ORDER BY source_id;"
                )
                rows = cur.fetchall()
            assert rows == [("1", True), ("2", False)]
        finally:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM jobs WHERE source = 'test_phase1';")
            conn.commit()


def test_search_jobs_never_keywords_removes_sales() -> None:
    """Verify never_keywords=['sales'] excludes all sales jobs in SQL."""
    import psycopg

    from app.repository import search_jobs, update_job_embeddings, upsert_jobs

    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM jobs WHERE source = 'test_phase4';")
        conn.commit()

        try:
            sales_job = Job(
                source="test_phase4",
                source_id="sales-1",
                title="Enterprise Sales Executive",
                company="SellCo",
                location="Worldwide",
                is_remote=True,
                description="Drive B2B sales pipeline.",
                content_hash=content_hash(
                    "Enterprise Sales Executive", "SellCo", "Drive B2B sales"
                ),
            )
            eng_job = Job(
                source="test_phase4",
                source_id="eng-1",
                title="Python Backend Engineer",
                company="BuildCo",
                location="Worldwide",
                is_remote=True,
                description="Build FastAPI microservices.",
                content_hash=content_hash("Python Backend Engineer", "BuildCo", "Build FastAPI"),
            )
            upsert_jobs(conn, [sales_job, eng_job])
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM jobs WHERE source = 'test_phase4' ORDER BY source_id;")
                ids = [int(r[0]) for r in cur.fetchall()]
            vec = [0.05] * 384
            update_job_embeddings(conn, [(job_id, vec) for job_id in ids])

            results = search_jobs(
                conn,
                vec,
                filters=Preferences(never_keywords=["sales"]),
                k=50,
            )
            titles = [j.title for j, _ in results if j.source == "test_phase4"]
            assert "Enterprise Sales Executive" not in titles
            assert "Python Backend Engineer" in titles
        finally:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM jobs WHERE source = 'test_phase4';")
            conn.commit()


def test_feedback_never_company_removes_company_from_next_matches() -> None:
    """Verify 'never_company' feedback removes that company from the very next match()."""
    import psycopg

    from app.matching.pipeline import match
    from app.models import ResumeProfile
    from app.repository import record_feedback, save_resume, update_job_embeddings, upsert_jobs

    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM jobs WHERE source = 'test_phase8';")
            cur.execute("DELETE FROM resumes WHERE content_hash = 'phase8_hash_check';")
        conn.commit()

        resume_id: int | None = None
        try:
            j1 = Job(
                source="test_phase8",
                source_id="p8-1",
                title="Python Engineer",
                company="BlockedCo",
                location="Worldwide",
                is_remote=True,
                skills=["python", "fastapi"],
                description="Python and FastAPI backend.",
                content_hash=content_hash("Python Engineer", "BlockedCo", "Python and FastAPI"),
            )
            j2 = Job(
                source="test_phase8",
                source_id="p8-2",
                title="Python Engineer",
                company="GoodCo",
                location="Worldwide",
                is_remote=True,
                skills=["python", "fastapi"],
                description="Python and FastAPI backend.",
                content_hash=content_hash("Python Engineer", "GoodCo", "Python and FastAPI"),
            )
            upsert_jobs(conn, [j1, j2])
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, company FROM jobs WHERE source = 'test_phase8' ORDER BY source_id;"
                )
                rows = cur.fetchall()
            vec = [0.05] * 384
            update_job_embeddings(conn, [(int(r[0]), vec) for r in rows])
            blocked_job_id = int(rows[0][0])

            profile = ResumeProfile(headline="Python Dev", skills=["python", "fastapi"])
            resume_id = save_resume(conn, "phase8 unique resume text", profile, embedding=vec)

            before_companies = [m.job.company for m in match(conn, resume_id)]
            assert "BlockedCo" in before_companies

            record_feedback(conn, resume_id, blocked_job_id, "never_company")
            after_companies = [m.job.company for m in match(conn, resume_id)]
            assert "BlockedCo" not in after_companies
            assert "GoodCo" in after_companies
        finally:
            with conn.cursor() as cur:
                if resume_id is not None:
                    cur.execute("DELETE FROM resumes WHERE id = %s;", (resume_id,))
                cur.execute("DELETE FROM jobs WHERE source = 'test_phase8';")
            conn.commit()
