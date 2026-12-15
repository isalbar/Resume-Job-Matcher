"""End-to-end matching pipeline: retrieve -> rank -> optional LLM rerank -> top 20."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import TYPE_CHECKING

from app.config import Settings, get_settings
from app.db import close_pool, get_conn
from app.llm.base import LLMProvider
from app.llm.gemini import GeminiProvider
from app.matching.explain import explain_matches
from app.matching.rank import FeedbackSignals, RankingWeights, llm_rerank, rank_candidates
from app.matching.retrieve import retrieve_candidates
from app.models import Match
from app.nlp.embeddings import embed
from app.repository import get_feedback_skill_sets, get_resume_data
from app.resume.profile import resume_embedding_text

if TYPE_CHECKING:
    import psycopg

logger = logging.getLogger(__name__)


def match(
    conn: psycopg.Connection,
    resume_id: int,
    settings: Settings | None = None,
    use_llm_rerank: bool = False,
    explain: bool = False,
    provider: LLMProvider | None = None,
    weights: RankingWeights | None = None,
) -> list[Match]:
    """Run retrieval, hybrid ranking, and optional re-rank/explanations for `resume_id`."""
    cfg = settings or get_settings()
    active_weights = weights or RankingWeights.from_settings(cfg)

    data = get_resume_data(conn, resume_id)
    if data is None:
        raise ValueError(f"Resume {resume_id} not found.")
    raw_text, resume_hash, profile, embedding, prefs = data

    query_vec = (
        embedding
        if embedding is not None
        else embed([resume_embedding_text(profile)])[0].tolist()
    )
    candidates = retrieve_candidates(
        conn,
        query_vec,
        filters=prefs,
        k=cfg.retrieve_k,
        resume_id=resume_id,
    )
    up_sets, down_sets = get_feedback_skill_sets(conn, resume_id)
    feedback = FeedbackSignals(up_skill_sets=up_sets, down_skill_sets=down_sets)

    rank_start = time.perf_counter()
    ranked = rank_candidates(profile, candidates, weights=active_weights, feedback=feedback)
    rank_ms = (time.perf_counter() - rank_start) * 1000.0
    logger.info("Ranked %d candidate(s) in %.1f ms", len(ranked), rank_ms)

    if use_llm_rerank:
        active_provider = provider
        if active_provider is None and cfg.has_llm_key and cfg.llm_provider == "gemini":
            active_provider = GeminiProvider()
        if active_provider is not None:
            ranked = llm_rerank(profile, ranked, active_provider)

    top_matches = ranked[:20]
    if explain:
        explain_start = time.perf_counter()
        top_matches = explain_matches(
            conn,
            top_matches,
            profile=profile,
            resume_text=raw_text,
            resume_hash=resume_hash,
            provider=provider,
            settings=cfg,
        )
        explain_ms = (time.perf_counter() - explain_start) * 1000.0
        logger.info("Explained top %d match(es) in %.1f ms", len(top_matches), explain_ms)
    return top_matches


def _format_table(matches: list[Match]) -> str:
    """Format matches as a readable terminal table with score components."""
    header = (
        f"{'Rank':<5} {'Title':<32} {'Company':<20} "
        f"{'Total':>6} {'Sem':>6} {'Skill':>6} {'Sen':>6} {'Rec':>6}"
    )
    lines = [header, "-" * len(header)]
    for idx, m in enumerate(matches, start=1):
        lines.append(
            f"{idx:<5} {m.job.title[:31]:<32} {m.job.company[:19]:<20} "
            f"{m.score.total:>6.3f} {m.score.semantic:>6.3f} {m.score.skills:>6.3f} "
            f"{m.score.seniority:>6.3f} {m.score.recency:>6.3f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: `python -m app.matching.pipeline --resume-id 1`."""
    parser = argparse.ArgumentParser(description="Run matching pipeline for a stored resume.")
    parser.add_argument("--resume-id", type=int, required=True, help="Resume ID in Postgres.")
    parser.add_argument(
        "--llm-rerank",
        action="store_true",
        help="Optionally re-rank top 20 candidates with the configured LLM.",
    )
    args = parser.parse_args(argv)

    try:
        with get_conn() as conn:
            matches = match(conn, args.resume_id, use_llm_rerank=args.llm_rerank)
        print(_format_table(matches))
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
