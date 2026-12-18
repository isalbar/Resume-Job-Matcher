# Architecture Guide

Module-by-module overview of **Resume–Job Matcher**.

## Configuration & Database
- `app/config.py`: `Settings` (`pydantic-settings`) loading `.env` and environment variables (`DATABASE_URL`, `GEMINI_API_KEY`, weights, limits).
- `app/schema.sql`: PostgreSQL 16 + `pgvector` DDL (`jobs`, `resumes`, `preferences`, `feedback`, `explanations`) with HNSW cosine index and GIN skills index.
- `app/db.py`: Lazy `psycopg_pool.ConnectionPool` and `init_db()` (`python -m app.db`).
- `app/models.py`: Shared Pydantic v2 schemas (`Job`, `ResumeProfile`, `Preferences`, `PreferenceUpdate`, `Reason`, `Explanation`, `ScoreBreakdown`, `Match`, `RerankResult`).
- `app/repository.py`: Plain SQL data access layer (idempotent job upserts, embedding updates, single-query filtered vector search, resume/preferences/feedback persistence, explanation cache).
- `app/logging_config.py`: Structured single-line JSON log formatter with `request_id` correlation via `contextvars`.

## Offline Ingestion & NLP
- `app/ingest/clean.py`: Stdlib `html.parser` cleaner (`html_to_text`) and SHA-256 `content_hash`.
- `app/ingest/remotive.py`: Single-request `httpx` client for the Remotive public API (30s timeout, 1 retry).
- `app/ingest/seed.py`: Loader for synthetic postings in `data/seed_jobs.json`.
- `app/ingest/run.py`: CLI (`python -m app.ingest.run --source remotive|seed|both`) that enriches skills/seniority, upserts, deactivates missing rows, and embeds only `embedding IS NULL` jobs.
- `app/nlp/skills.py`: Canonical skill normalization (`data/skills.json`), boundary-safe regex extraction, and overlap scoring.
- `app/nlp/seniority.py`: Title-based seniority rules (`intern` → `lead`) and level-distance fit scoring.
- `app/nlp/embeddings.py`: Lazy singleton `SentenceTransformer` (`all-MiniLM-L6-v2`, 384-dim L2-normalized vectors).

## LLM & Resume Profiling
- `app/llm/base.py`: `LLMProvider` protocol and `generate_structured()` with Pydantic validation, single retry with error feedback, and `None` fallback.
- `app/llm/gemini.py`: `GeminiProvider` using `google-genai` structured JSON output.
- `app/llm/mock.py`: `MockProvider` for deterministic unit tests and offline mode.
- `app/llm/prompts.py`: Versioned prompt templates (`RESUME_PROFILE_V1`, `RERANK_V1`, `EXPLAIN_MATCH_V1`, `PREFERENCE_UPDATE_V1`).
- `app/resume/extract_text.py`: `.pdf` (`pypdf`) and `.txt` extraction capped at 20,000 characters.
- `app/resume/profile.py`: `build_profile()` with canonical skill filtering and deterministic fallback.

## Matching, Explanations & Feedback
- `app/matching/retrieve.py`: Timed wrapper around `repository.search_jobs`.
- `app/matching/rank.py`: Hybrid weighted scorer (`semantic`, `skills`, `seniority`, `recency`), `+0.05`/`-0.05` feedback boost, and optional `llm_rerank`.
- `app/matching/explain.py`: Grounding verifier (`is_grounded`, `verify_grounding`), template fallback, DB cache lookup/store, and 5-worker `ThreadPoolExecutor` concurrency.
- `app/matching/evidence.py`: Requirement-to-resume passage mapper (`supported`, `partially_supported`, `unverified`) with quote verification, fallback, and `evidence_maps` caching.
- `app/matching/simulator.py`: Ephemeral in-memory career simulator computing before/after `ScoreBreakdown` deltas via `rank_candidates` without mutating real resume data.
- `app/matching/planner.py`: Portfolio project recommender targeting `unverified` requirements with deliverables, effort estimates, and deterministic domain templates.
- `app/matching/coach.py`: Grounded interview question generator (`evidence_deep_dive` / `gap_probe`) and structured answer evaluator with rubric/STAR fallback.
- `app/matching/preferences.py`: Natural-language `PreferenceUpdate` parser and deduplicating merger.
- `app/matching/pipeline.py`: End-to-end `match()` orchestrator and CLI table printer.
- `app/matching/metrics.py`: Pure `precision_at_k`, `recall_at_k`, `ndcg_at_k`, and `mrr` functions.

## API, UI & Container Entrypoint
- `app/api/routes.py`: FastAPI endpoints (`/health`, `/api/resumes`, `/api/resumes/{id}/preferences`, `/api/resumes/{id}/preferences/natural`, `/api/resumes/{id}/skills`, `/api/resumes/{id}/matches`, `/api/feedback`, `/api/jobs/{id}`).
- `app/api/main.py`: FastAPI app, `X-Request-ID` middleware, and static UI mount.
- `app/static/`: Vanilla HTML/CSS/JS single-page application.
- `app/start.py`: Container startup script (init DB, ingest if empty, launch Uvicorn).

## Evaluation
- `eval/personas/`: 5 synthetic `.txt` resumes.
- `eval/label_tool.py`: Interactive terminal relevance labeller writing `eval/labels.json`.
- `eval/run_eval.py`: Evaluates Configs A, B, and C against `eval/labels.json` and writes `eval/results.md`.
- `eval/copilot_eval.py`: Measures Career Copilot evidence/explanation grounding rates and per-stage p50/p95 latencies (`eval/copilot_results.md`).
- `eval/demo.py`: Reproducible end-to-end CLI demo covering ranking, evidence mapping, simulation, project planning, and interview coaching.
