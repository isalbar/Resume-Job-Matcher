"""Candidate retrieval wrapping SQL hard filters and pgvector similarity search."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.config import get_settings
from app.models import Job, Preferences
from app.repository import search_jobs

if TYPE_CHECKING:
    import psycopg

logger = logging.getLogger(__name__)


def retrieve_candidates(
    conn: psycopg.Connection,
    embedding: Sequence[float],
    filters: Preferences | None = None,
    k: int | None = None,
    resume_id: int | None = None,
) -> list[tuple[Job, float]]:
    """Retrieve up to `k` candidate jobs and log retrieval latency."""
    limit = k if k is not None else get_settings().retrieve_k
    start = time.perf_counter()
    results = search_jobs(conn, embedding, filters=filters, k=limit, resume_id=resume_id)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info("Retrieved %d candidate(s) in %.1f ms", len(results), elapsed_ms)
    return results
