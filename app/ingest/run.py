"""CLI entrypoint for job ingestion: `python -m app.ingest.run --source remotive|seed|both`."""

import argparse
import sys
from typing import Literal

from app.config import get_settings
from app.db import close_pool, get_conn
from app.ingest.remotive import fetch_jobs
from app.ingest.seed import load_seed_jobs
from app.models import Job
from app.nlp.embeddings import embed, job_embedding_text
from app.nlp.seniority import from_title
from app.nlp.skills import extract_skills
from app.repository import (
    deactivate_missing,
    get_jobs_needing_embedding,
    update_job_embeddings,
    upsert_jobs,
)

SourceOption = Literal["remotive", "seed", "both"]


def _enrich_jobs(jobs: list[Job]) -> list[Job]:
    """Populate canonical skills and inferred seniority on each Job."""
    for job in jobs:
        job.skills = extract_skills(f"{job.title}\n{job.description}")
        job.seniority = from_title(job.title)
    return jobs


def run_ingest(source: SourceOption = "both") -> dict[str, tuple[int, int, int, int]]:
    """Fetch jobs from the requested source(s), enrich, upsert, and embed missing."""
    settings = get_settings()
    batches: dict[str, list[Job]] = {}

    if source in ("remotive", "both"):
        try:
            batches["remotive"] = _enrich_jobs(fetch_jobs(limit=settings.remotive_limit))
        except Exception as exc:
            if source == "remotive":
                raise
            print(
                f"Warning: Remotive fetch failed ({exc}); continuing with seed jobs.",
                file=sys.stderr,
            )

    if source in ("seed", "both"):
        batches["seed"] = _enrich_jobs(load_seed_jobs())

    results: dict[str, tuple[int, int, int, int]] = {}
    with get_conn() as conn:
        for src_name, jobs in batches.items():
            inserted, updated, unchanged = upsert_jobs(conn, jobs)
            deactivated = deactivate_missing(conn, src_name, [j.source_id for j in jobs])
            results[src_name] = (inserted, updated, unchanged, deactivated)
            print(
                f"[{src_name}] fetched={len(jobs)} inserted={inserted} "
                f"updated={updated} unchanged={unchanged} deactivated={deactivated}"
            )

        pending = get_jobs_needing_embedding(conn)
        if pending:
            texts = [job_embedding_text(title, desc) for _, title, desc in pending]
            vectors = embed(texts, batch_size=32)
            items = [
                (job_id, vec.tolist())
                for (job_id, _, _), vec in zip(pending, vectors, strict=True)
            ]
            embedded_count = update_job_embeddings(conn, items)
        else:
            embedded_count = 0
        print(f"Embedded {embedded_count} job(s).")
    return results


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and execute job ingestion."""
    parser = argparse.ArgumentParser(description="Ingest jobs from Remotive and/or seed file.")
    parser.add_argument(
        "--source",
        choices=("remotive", "seed", "both"),
        default="both",
        help="Job source to ingest (default: both).",
    )
    args = parser.parse_args(argv)
    try:
        run_ingest(args.source)
        return 0
    except Exception as exc:
        print(f"Error: ingestion failed: {exc}", file=sys.stderr)
        return 1
    finally:
        close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
