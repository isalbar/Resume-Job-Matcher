"""Container startup entrypoint: init DB, ingest if empty, and launch Uvicorn."""

import logging

import uvicorn

from app.db import close_pool, get_conn, init_db
from app.ingest.run import run_ingest
from app.logging_config import configure_logging

logger = logging.getLogger(__name__)


def bootstrap_and_serve() -> None:
    """Ensure schema and initial job pool exist, then start the FastAPI server."""
    configure_logging()
    logger.info("Initializing database schema...")
    init_db()

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM jobs;")
        row = cur.fetchone()
        job_count = int(row[0]) if row else 0

    if job_count == 0:
        logger.info("Jobs table is empty; running initial ingestion (--source both)...")
        run_ingest("both")
    else:
        logger.info("Jobs table already contains %d row(s); skipping initial ingest.", job_count)

    close_pool()
    uvicorn.run("app.api.main:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    bootstrap_and_serve()
