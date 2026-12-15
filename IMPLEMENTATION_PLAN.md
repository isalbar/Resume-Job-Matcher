# Resume–Job Matcher — Implementation Plan

> **For the Antigravity agent.** This is the single source of truth for this project.
> Implement it **one phase at a time**. For every phase: produce an Implementation Plan and
> Task List first, wait for approval, implement, run that phase's verification commands, show
> their real output, write a walkthrough, then **stop**. Never start the next phase on your own.

---

## 1. What we are building

A small, production-shaped system that takes a person's resume and returns the jobs that fit
them best, **each with a reason grounded in the job's actual text**.

It demonstrates, end to end:

- **LLM structured outputs**: resume → validated JSON profile.
- **Semantic search**: embeddings + `pgvector` over a pool of real job postings.
- **Hybrid ranking**: hard filters in SQL, vector similarity, skill overlap, seniority and recency.
- **Grounded explanations**: an LLM explains each match, and every reason must quote evidence
  that really exists in the job or resume text. Ungrounded reasons are dropped.
- **Feedback and preferences**: "never show me this" and thumbs up/down change future results.
- **Evaluation**: a labelled eval set and ranking metrics (Precision@5, Recall@10, NDCG@10, MRR)
  that compare three configurations.

### Non-goals (do not build these)

- No user accounts, auth, or payments. Single local user.
- No scraping of sites that forbid it. Use the Remotive public API or the seed file only.
- No fine-tuning or model training.
- No heavy frontend framework. One static HTML page with vanilla JavaScript is enough.

---

## 2. Hard rules for the agent (apply in every phase)

1. **One phase per run.** Implement only the phase you were asked for. Stop after it.
2. **Plan first.** Show an Implementation Plan + Task List and wait for approval before editing files.
3. **Never commit secrets.** API keys live only in `.env`, which is git-ignored. Provide `.env.example`.
4. **Never invent numbers.** README metrics must come from real output of `python -m eval.run_eval`.
   If eval has not been run, write "not yet measured".
5. **LLM calls are always behind the `LLMProvider` interface.** Tests use `MockProvider` and never
   call a real API or need a key.
6. **Every LLM output is validated with Pydantic.** On validation failure: retry once with the error
   message appended to the prompt, then use the deterministic fallback. The app must never crash
   because of a bad LLM response, a timeout, or a missing key.
7. **Type hints everywhere**, small functions, docstrings on public functions. Format and lint with `ruff`.
8. **Keep it runnable on Windows and Linux.** Use `python -m ...` commands, `pathlib`, and
   `docker compose`. Do not rely on `make` or bash-only scripts.
9. **Pin dependencies** in `requirements.txt` (and `requirements-dev.txt` for test tools).
10. **Show proof.** At the end of each phase, run the verification commands and paste the real
    output into the walkthrough. If a command fails, fix it before declaring the phase done.
11. **Commit at the end of each phase** with the commit message given for that phase.

---

## 3. Tech stack

| Concern | Choice | Notes |
| --- | --- | --- |
| Language | Python 3.11 | |
| API | FastAPI + Uvicorn | Serves the API and the static UI |
| Validation | Pydantic v2 | All schemas and LLM outputs |
| Database | PostgreSQL 16 + `pgvector` | Docker image `pgvector/pgvector:pg16` |
| DB access | `psycopg` (v3) + `pgvector` Python package | Plain SQL in a `repository` module, no ORM |
| Embeddings | `sentence-transformers`, model `all-MiniLM-L6-v2` | 384 dimensions, runs on CPU, free |
| LLM | Google Gemini via `google-genai`, model `gemini-2.5-flash` | Configurable via env; key from Google AI Studio |
| PDF parsing | `pypdf` | Plain-text resumes also accepted |
| HTTP client | `httpx` | For the Remotive API |
| Tests | `pytest` | Integration tests that need Postgres are marked `@pytest.mark.db` |
| Lint/format | `ruff` | |
| Containers | Docker + `docker compose` | `db` service in Phase 0, `app` service in Phase 10 |
| CI | GitHub Actions | Lint + unit tests; DB tests with a Postgres service |

---

## 4. Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline (ingest command)"]
    A[Remotive API / seed_jobs.json] --> B[Clean + dedupe by content hash]
    B --> C[Extract skills + seniority]
    C --> D[Embed title + description]
    D --> E[(Postgres + pgvector)]
  end
  subgraph Online["Online (per request)"]
    R[Resume upload] --> P[LLM → ResumeProfile JSON]
    P --> F[Hard filters in SQL]
    F --> V[Vector search top 200]
    V --> K[Hybrid rank]
    K --> X[LLM grounded explanations for top N]
    X --> U[Web UI]
    U --> FB[Feedback + preferences]
    FB --> F
  end
  E --> F
```

**Request flow:** upload resume → build profile → filter → retrieve → rank → explain top N → show →
feedback changes the next run.

---

## 5. Repository layout (target state after Phase 10)

```
resume-job-matcher/
├── AGENTS.md                  # agent rules (created by the user)
├── README.md
├── docs/
│   ├── IMPLEMENTATION_PLAN.md # this file
│   └── architecture.md
├── .env.example
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml             # ruff + pytest config
├── data/
│   ├── seed_jobs.json         # ~60 synthetic postings, clearly labelled synthetic
│   └── skills.json            # canonical skills + aliases
├── app/
│   ├── __init__.py
│   ├── config.py              # settings from env (pydantic-settings)
│   ├── db.py                  # connection pool, schema bootstrap
│   ├── schema.sql             # DDL
│   ├── models.py              # Pydantic models (Job, ResumeProfile, Match, Explanation, ...)
│   ├── repository.py          # all SQL lives here
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── remotive.py        # fetch from Remotive public API
│   │   ├── seed.py            # load data/seed_jobs.json
│   │   ├── clean.py           # strip HTML, normalise whitespace, content hash
│   │   └── run.py             # `python -m app.ingest.run`
│   ├── nlp/
│   │   ├── __init__.py
│   │   ├── skills.py          # skill normalisation + extraction
│   │   ├── seniority.py       # title → seniority level
│   │   └── embeddings.py      # sentence-transformers wrapper (lazy singleton)
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py            # LLMProvider protocol + generate_structured()
│   │   ├── gemini.py          # GeminiProvider
│   │   ├── mock.py            # MockProvider for tests/offline
│   │   └── prompts.py         # all prompt templates, versioned
│   ├── resume/
│   │   ├── __init__.py
│   │   ├── extract_text.py    # PDF / txt → text
│   │   └── profile.py         # text → ResumeProfile (LLM + fallback)
│   ├── matching/
│   │   ├── __init__.py
│   │   ├── retrieve.py        # filters + vector search
│   │   ├── rank.py            # hybrid scoring
│   │   ├── explain.py         # grounded explanations + cache
│   │   └── pipeline.py        # match(profile, prefs, config) → list[Match]
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py            # FastAPI app, mounts static UI
│   │   └── routes.py
│   └── static/
│       ├── index.html
│       ├── app.js
│       └── styles.css
├── eval/
│   ├── personas/              # 5 synthetic resumes (.txt), clearly labelled synthetic
│   ├── labels.json            # human relevance labels (created by label_tool)
│   ├── label_tool.py          # CLI to label results
│   └── run_eval.py            # metrics for 3 configs → eval/results.md
├── tests/
│   ├── conftest.py
│   ├── test_clean.py
│   ├── test_skills.py
│   ├── test_seniority.py
│   ├── test_llm_structured.py
│   ├── test_profile.py
│   ├── test_rank.py
│   ├── test_explain_grounding.py
│   ├── test_metrics.py
│   ├── test_api.py
│   └── test_db_integration.py # @pytest.mark.db
└── .github/workflows/ci.yml
```

---

## 6. Data model (`app/schema.sql`)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id              BIGSERIAL PRIMARY KEY,
    source          TEXT NOT NULL,              -- 'remotive' | 'seed'
    source_id       TEXT NOT NULL,
    title           TEXT NOT NULL,
    company         TEXT NOT NULL,
    location        TEXT,                       -- e.g. 'Worldwide', 'India', 'USA'
    is_remote       BOOLEAN NOT NULL DEFAULT TRUE,
    seniority       TEXT NOT NULL DEFAULT 'unknown', -- intern|junior|mid|senior|lead|unknown
    skills          TEXT[] NOT NULL DEFAULT '{}',    -- canonical skill names
    description     TEXT NOT NULL,              -- cleaned plain text
    url             TEXT,
    posted_at       TIMESTAMPTZ,
    content_hash    TEXT NOT NULL,              -- sha256 of title+company+description
    embedding       vector(384),
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source, source_id)
);

CREATE INDEX IF NOT EXISTS jobs_embedding_hnsw
    ON jobs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS jobs_active_idx ON jobs (is_active);
CREATE INDEX IF NOT EXISTS jobs_seniority_idx ON jobs (seniority);
CREATE INDEX IF NOT EXISTS jobs_skills_gin ON jobs USING gin (skills);

CREATE TABLE IF NOT EXISTS resumes (
    id              BIGSERIAL PRIMARY KEY,
    content_hash    TEXT UNIQUE NOT NULL,
    raw_text        TEXT NOT NULL,
    profile         JSONB NOT NULL,             -- ResumeProfile
    embedding       vector(384),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS preferences (
    resume_id       BIGINT PRIMARY KEY REFERENCES resumes(id) ON DELETE CASCADE,
    remote_only     BOOLEAN NOT NULL DEFAULT FALSE,
    locations       TEXT[] NOT NULL DEFAULT '{}',
    never_keywords  TEXT[] NOT NULL DEFAULT '{}',  -- e.g. 'sales', 'unpaid'
    never_companies TEXT[] NOT NULL DEFAULT '{}',
    min_seniority   TEXT,
    max_seniority   TEXT,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
    id              BIGSERIAL PRIMARY KEY,
    resume_id       BIGINT NOT NULL REFERENCES resumes(id) ON DELETE CASCADE,
    job_id          BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    signal          TEXT NOT NULL CHECK (signal IN ('up','down','never_company','never_job')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS explanations (
    resume_hash     TEXT NOT NULL,
    job_id          BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    prompt_version  TEXT NOT NULL,
    explanation     JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (resume_hash, job_id, prompt_version)
);
```

---

## 7. Core Pydantic models (`app/models.py`)

```python
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]

class Job(BaseModel):
    id: int | None = None
    source: str
    source_id: str
    title: str
    company: str
    location: str | None = None
    is_remote: bool = True
    seniority: Seniority = "unknown"
    skills: list[str] = []
    description: str
    url: str | None = None
    posted_at: datetime | None = None
    content_hash: str

class ResumeProfile(BaseModel):
    """What the LLM must return for a resume (validated)."""
    name: str | None = None
    headline: str = Field(description="One-line summary of the candidate")
    skills: list[str] = Field(default_factory=list)
    years_experience: float = Field(ge=0, le=50, default=0)
    seniority: Seniority = "unknown"
    target_roles: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)

class Reason(BaseModel):
    claim: str = Field(description="Why this job fits, one sentence")
    evidence: str = Field(description="Exact short quote from the job or resume text")
    source: Literal["job", "resume"]

class Explanation(BaseModel):
    """What the LLM must return per match (validated, then grounding-checked)."""
    fit_score: int = Field(ge=0, le=100)
    reasons: list[Reason] = Field(default_factory=list, max_length=4)
    missing_skills: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list, max_length=3)
    grounded: bool = True          # set by our code, not by the LLM
    fallback: bool = False         # True if produced without the LLM

class ScoreBreakdown(BaseModel):
    semantic: float
    skills: float
    seniority: float
    recency: float
    total: float

class Match(BaseModel):
    job: Job
    score: ScoreBreakdown
    matched_skills: list[str]
    missing_skills: list[str]
    explanation: Explanation | None = None
```

---

## 8. Configuration (`.env.example`)

```
DATABASE_URL=postgresql://matcher:matcher@localhost:5433/matcher
GEMINI_API_KEY=
LLM_PROVIDER=gemini            # gemini | mock
LLM_MODEL=gemini-2.5-flash
LLM_TIMEOUT_SECONDS=20
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
REMOTIVE_LIMIT=300
RETRIEVE_K=200
EXPLAIN_TOP_N=5
W_SEMANTIC=0.55
W_SKILLS=0.25
W_SENIORITY=0.10
W_RECENCY=0.10
```

If `GEMINI_API_KEY` is empty, the app must automatically use `MockProvider` for profile
extraction and the deterministic fallback for explanations, and show a banner in the UI:
"Running without an LLM key: using fallback extraction and template reasons."

---

## 9. Phases

Each phase lists: **Goal · Tasks · Files · Acceptance criteria · Verify · Commit message.**

---

### Phase 0 — Scaffold and environment

**Goal:** a clean repo that installs, lints, tests, and starts Postgres with pgvector.

**Tasks**
1. Create the folder layout from section 5 (empty `__init__.py` files where needed).
2. `requirements.txt` (pinned): fastapi, uvicorn[standard], pydantic, pydantic-settings, psycopg[binary],
   psycopg-pool, pgvector, sentence-transformers, google-genai, pypdf, httpx, python-multipart, numpy.
3. `requirements-dev.txt`: pytest, pytest-asyncio, ruff, httpx.
4. `pyproject.toml` with ruff config (line length 100) and pytest markers (`db`).
5. `.gitignore` for Python, venv, `.env`, `__pycache__`, `.pytest_cache`, model caches, `*.pdf` under `uploads/`.
6. `.env.example` from section 8.
7. `docker-compose.yml` with service `db` using `pgvector/pgvector:pg16`, user/password/db `matcher`,
   host port **5433** (avoid clashing with a local Postgres), a named volume, and a healthcheck.
8. `app/config.py` using `pydantic-settings` to read `.env`.
9. `app/db.py`: connection pool + `init_db()` that runs `app/schema.sql`; `python -m app.db` runs it.
10. A placeholder `README.md` (title, one-line description, "work in progress").
11. `tests/test_smoke.py` asserting the config loads.

**Acceptance criteria**
- `docker compose up -d db` starts a healthy container.
- `python -m app.db` creates all tables and the `vector` extension without errors.
- `ruff check .` and `pytest -m "not db"` pass.

**Verify**
```
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
docker compose up -d db
python -m app.db
ruff check .
pytest -m "not db" -q
```

**Commit:** `chore: scaffold project, Postgres + pgvector, config and tooling`

---

### Phase 1 — Job ingestion

**Goal:** fill the `jobs` table with cleaned, deduplicated postings from Remotive, with a seed-file fallback.

**Tasks**
1. `app/ingest/clean.py`: `html_to_text(html) -> str` (use the standard library `html.parser`; collapse
   whitespace; keep list items as lines), `content_hash(title, company, description) -> str` (sha256).
2. `app/ingest/remotive.py`: `fetch_jobs(limit) -> list[Job]` from
   `https://remotive.com/api/remote-jobs?limit={limit}` with `httpx`, timeout 30 s, one retry.
   Map fields: `id→source_id`, `title`, `company_name→company`, `candidate_required_location→location`,
   `publication_date→posted_at`, `url`, `description` (HTML → text). `is_remote=True`.
   Remotive asks for attribution: store `source='remotive'` and show "Jobs via Remotive" with a link in the UI.
   Fetch at most once per run; never loop or hammer the API.
3. `data/seed_jobs.json`: about 60 **synthetic** postings across roles (backend, frontend, data, ML/AI,
   DevOps, mobile, QA, product) and seniorities (intern → lead), with realistic descriptions. Add a
   top-level `"note": "Synthetic postings for offline development and tests."`
4. `app/ingest/seed.py`: load the seed file into `Job` objects (`source='seed'`).
5. `app/repository.py`: `upsert_jobs(jobs) -> (inserted, updated, unchanged)` using
   `ON CONFLICT (source, source_id)`. If `content_hash` is unchanged, do not touch the row (so it is not re-embedded).
   `deactivate_missing(source, seen_ids)` marks jobs not seen in this run as `is_active=false`.
6. `app/ingest/run.py`: CLI `python -m app.ingest.run --source remotive|seed|both` that prints counts.
7. Tests: `test_clean.py` (HTML stripping, hash stability, whitespace), plus a DB integration test for upsert idempotency.

**Acceptance criteria**
- Running ingest twice reports `inserted=0` and all rows `unchanged` on the second run.
- If the Remotive call fails, `--source both` still loads the seed file and exits 0 with a warning.

**Verify**
```
python -m app.ingest.run --source both
python -m app.ingest.run --source both     # second run: nothing inserted
pytest -q
```

**Commit:** `feat(ingest): Remotive + seed ingestion with cleaning, hashing and idempotent upserts`

---

### Phase 2 — Skills, seniority and embeddings

**Goal:** every active job has canonical skills, a seniority level, and a 384-dim embedding.

**Tasks**
1. `data/skills.json`: ~200 canonical skills with aliases, e.g.
   `{"javascript": ["js", "ecmascript"], "react": ["react.js", "reactjs"], "postgresql": ["postgres", "psql"], ...}`.
   Cover languages, frameworks, databases, cloud, data, ML/AI, DevOps, testing.
2. `app/nlp/skills.py`:
   - `normalize(skill) -> str | None` (lowercase, strip punctuation, map alias → canonical).
   - `extract_skills(text) -> list[str]` using word-boundary regex over all aliases (handle `c++`, `c#`, `node.js`, `.net`).
   - `skill_overlap(candidate, job) -> (score, matched, missing)` where score = |matched| / |job skills| (0 if job has none).
3. `app/nlp/seniority.py`: `from_title(title) -> Seniority` with ordered regex rules
   (intern/trainee → intern; junior/jr/graduate/associate → junior; senior/sr → senior; lead/principal/staff/head → lead; else mid).
   `seniority_fit(candidate, job) -> float` (1.0 same level, 0.6 one level apart, 0.2 two, 0 otherwise; unknown → 0.5).
4. `app/nlp/embeddings.py`: lazy singleton `SentenceTransformer`; `embed(texts, batch_size=32) -> np.ndarray` with
   normalised vectors. Job text to embed = `title + "\n" + first 2000 chars of description`.
5. Extend ingest: after upsert, compute skills + seniority for new/changed jobs, then embed **only** rows where
   `embedding IS NULL` or the content changed. Print how many were embedded.
6. Tests: skills normalisation and extraction edge cases, seniority rules, `skill_overlap` maths.

**Acceptance criteria**
- `SELECT count(*) FROM jobs WHERE is_active AND embedding IS NULL;` returns 0 after ingest.
- A second ingest run embeds 0 jobs.

**Verify**
```
python -m app.ingest.run --source both
pytest -q
```

**Commit:** `feat(nlp): skill extraction, seniority detection and incremental embeddings`

---

### Phase 3 — LLM layer and resume profile (structured outputs)

**Goal:** turn a resume (PDF or text) into a validated `ResumeProfile`, never crashing.

**Tasks**
1. `app/llm/base.py`:
   - `class LLMProvider(Protocol): def generate_json(self, prompt: str, schema: type[BaseModel], timeout: float) -> dict: ...`
   - `generate_structured(provider, prompt, schema, retries=1) -> BaseModel | None`:
     call → validate with `schema.model_validate` → on `ValidationError`, retry once with the error text
     appended ("Your previous output failed validation: ... Return only valid JSON.") → return `None` if still invalid
     or on timeout/any exception. Log which path happened.
2. `app/llm/gemini.py`: `GeminiProvider` using `google-genai` with
   `response_mime_type="application/json"` and `response_schema=<Pydantic model>`, temperature 0.2, timeout from config.
3. `app/llm/mock.py`: `MockProvider` that returns canned valid JSON per schema, and can be configured to
   return invalid JSON or raise, for tests.
4. `app/llm/prompts.py`: `RESUME_PROFILE_V1` prompt with a `PROMPT_VERSION` constant. Instructions:
   extract only what is stated, never invent skills, use canonical skill names when obvious, output JSON only.
5. `app/resume/extract_text.py`: PDF via `pypdf` (concatenate pages), `.txt` as UTF-8; reject other types; cap at 20k chars.
6. `app/resume/profile.py`: `build_profile(text, provider) -> ResumeProfile`:
   LLM path, then post-process skills through `nlp.skills.normalize` (drop unknowns into a separate list, keep them out of matching).
   **Fallback** if the LLM returns `None`: skills from `extract_skills(text)`, seniority from keywords, headline = first line.
7. Store the resume (`content_hash`, raw text, profile JSON, embedding of `headline + skills + target_roles`).
8. Tests (MockProvider only): valid path, invalid-then-valid retry, invalid twice → fallback, provider raises → fallback.

**Acceptance criteria**
- With no `GEMINI_API_KEY`, building a profile still works via fallback.
- With a key, a sample resume produces a profile whose skills are all canonical.

**Verify**
```
pytest -q
python -m app.resume.profile path/to/sample_resume.pdf   # prints the profile JSON
```

**Commit:** `feat(llm): provider interface, validated structured outputs and resume profiling with fallback`

---

### Phase 4 — Retrieval (filters + vector search)

**Goal:** given a profile and preferences, return up to `RETRIEVE_K` candidate jobs quickly.

**Tasks**
1. `app/repository.py`: `search_jobs(embedding, filters, k) -> list[tuple[Job, float]]` in **one SQL query**:
   `WHERE is_active` + hard filters, ordered by `embedding <=> :query_vec` (cosine distance), `LIMIT k`.
   Return similarity as `1 - distance`.
2. Hard filters from preferences: `remote_only`, `locations` (ILIKE any, plus 'Worldwide'/'Anywhere'),
   `never_keywords` (exclude if title or description contains any, case-insensitive),
   `never_companies`, seniority range, and exclude jobs with `never_job` feedback.
3. `app/matching/retrieve.py` wraps this and logs timing.
4. Tests: filter SQL building (unit), and a DB integration test that a `never_keywords=['sales']`
   preference removes all sales jobs.

**Acceptance criteria**
- Retrieval over the whole pool returns in under 300 ms locally (print the timing).
- No excluded job ever appears.

**Commit:** `feat(matching): pgvector retrieval with SQL hard filters`

---

### Phase 5 — Hybrid ranking

**Goal:** a transparent, tunable score per candidate.

**Tasks**
1. `app/matching/rank.py`:
   - `recency_score(posted_at)`: 1.0 if ≤ 7 days old, linear decay to 0 at 60 days, 0.5 if unknown.
   - `total = W_SEMANTIC*semantic + W_SKILLS*skills + W_SENIORITY*seniority + W_RECENCY*recency`, weights from config,
     asserted to sum to 1.0.
   - Return `Match` objects with a full `ScoreBreakdown`, `matched_skills`, `missing_skills`, sorted by total.
2. Feedback boost (applied after Phase 8 exists; implement the hook now, no-op if no feedback):
   +0.05 for jobs sharing ≥2 skills with an "up" job, −0.05 for "down".
3. Optional `--llm-rerank` flag (default off): send the top 20 (title + 600-char snippet + profile) to the LLM,
   get an ordered list of job ids (validated schema), and reorder. Must fall back to the hybrid order on failure.
4. `app/matching/pipeline.py`: `match(resume_id, config) -> list[Match]` = retrieve → rank → (rerank) → top 20.
5. Tests: score maths, weight validation, deterministic ordering, rerank fallback with MockProvider.

**Acceptance criteria**
- `python -m app.matching.pipeline --resume-id 1` prints a table: rank, title, company, total, and each component.

**Commit:** `feat(matching): hybrid ranking with score breakdown and optional LLM re-rank`

---

### Phase 6 — Grounded explanations

**Goal:** the top `EXPLAIN_TOP_N` matches each get reasons a person can trust.

**Tasks**
1. `app/llm/prompts.py`: `EXPLAIN_MATCH_V1` — give the profile and the job text; ask for an `Explanation`;
   every reason must include an **exact short quote** (≤ 20 words) from the job or resume as `evidence`;
   say "do not invent requirements"; include `missing_skills` only from the job's stated requirements.
2. `app/matching/explain.py`:
   - `is_grounded(reason, job_text, resume_text) -> bool`: normalise both (lowercase, collapse whitespace,
     strip punctuation) and require `evidence` to be a substring of the declared source.
   - Drop ungrounded reasons; set `grounded=False` if any were dropped.
   - If no grounded reasons remain or the LLM fails: **template fallback** using matched skills
     ("Uses React and PostgreSQL, which appear in your resume") with `fallback=True`.
   - Cache in the `explanations` table keyed by `(resume_hash, job_id, prompt_version)`.
   - Run the N explanations concurrently (thread pool, max 5 workers) with the configured timeout.
3. Tests: grounding accepts real quotes and rejects invented ones; fallback path; cache hit avoids a second LLM call.

**Acceptance criteria**
- No reason is ever shown whose evidence is not found in the job or resume text (enforced by code, covered by tests).
- A second request for the same resume returns cached explanations instantly.

**Commit:** `feat(explain): grounded LLM match explanations with validation, caching and fallback`

---

### Phase 7 — API and web UI

**Goal:** a usable local web app.

**Endpoints (`app/api/routes.py`)**

| Method | Path | Does |
| --- | --- | --- |
| GET | `/health` | DB + model status, whether an LLM key is configured |
| POST | `/api/resumes` | multipart upload (PDF/TXT ≤ 2 MB) → stores, returns `{resume_id, profile}` |
| GET | `/api/resumes/{id}` | profile + preferences |
| PUT | `/api/resumes/{id}/preferences` | update preferences |
| GET | `/api/resumes/{id}/matches?explain=true` | ranked matches with score breakdown and explanations |
| POST | `/api/feedback` | `{resume_id, job_id, signal}` |
| GET | `/api/jobs/{id}` | full job |

**UI (`app/static/`)**: one page.
1. Upload resume → shows the extracted profile (editable skills chips).
2. Preferences panel: remote only, locations, "never" keywords and companies.
3. Results list: title, company, location, total score with a small breakdown bar, matched/missing skills,
   reasons with their quoted evidence, and buttons 👍 👎 "Never this company" "Not for me".
4. Banner when running without an LLM key. Footer "Jobs via Remotive" with a link.
5. Accessible, responsive, no framework. Handle loading and error states.

**Tests:** `test_api.py` with FastAPI `TestClient` and MockProvider (upload text resume → matches returned).

**Verify**
```
uvicorn app.api.main:app --reload
# open http://127.0.0.1:8000
```

**Commit:** `feat(api,ui): FastAPI endpoints and single-page UI`

---

### Phase 8 — Preferences and feedback loop

**Goal:** what the person says and clicks changes the next results.

**Tasks**
1. Persist feedback; `never_company` appends to `preferences.never_companies`; `never_job` excludes that job.
2. Activate the ranking feedback boost from Phase 5.
3. "Natural-language preferences" (LLM, optional): a text box such as "no sales roles, remote only, not below junior"
   → validated `PreferenceUpdate` JSON → merged into preferences. Fallback: ignore and show a message.
4. Tests: feedback changes results deterministically (DB integration), preference parsing with MockProvider.

**Acceptance criteria**
- Clicking "Never this company" removes that company from the very next results.

**Commit:** `feat(prefs): feedback signals and preference memory that change ranking`

---

### Phase 9 — Evaluation

**Goal:** prove ranking quality with numbers, honestly.

**Tasks**
1. `eval/personas/`: 5 **synthetic** resumes as `.txt` (e.g. junior React developer, backend Python/Postgres,
   data analyst SQL/Power BI, ML engineer, DevOps/AWS). State they are synthetic at the top of each file.
2. `eval/label_tool.py`: for each persona, run the pipeline in three configs and show the union of their top 10.
   The **user** marks each job relevant (y) / not (n) in the terminal. Save to `eval/labels.json`
   as `{persona: {job_id: 0|1}}`. Resume where it left off.
3. `app/matching/metrics.py` (pure functions): `precision_at_k`, `recall_at_k` (over labelled relevant jobs),
   `ndcg_at_k` (binary gains), `mrr`.
4. `eval/run_eval.py`: configs
   - **A. semantic only** (W_SEMANTIC=1),
   - **B. hybrid** (default weights),
   - **C. hybrid + LLM re-rank**.
   Compute mean metrics over personas, write `eval/results.md` (table + date + number of labelled jobs),
   and print it. Unlabelled jobs count as not relevant and the report must say so.
5. Tests: metric functions against hand-computed examples.

**Acceptance criteria**
- `eval/results.md` is generated only from real labels. If `labels.json` is missing, the script exits with
  instructions instead of inventing data.

**Verify**
```
python -m eval.label_tool        # user labels (~15 minutes)
python -m eval.run_eval
```

**Commit:** `feat(eval): labelled persona eval set and ranking metrics across three configs`

---

### Phase 10 — Hardening, Docker, CI and README

**Goal:** a repo a recruiter can clone and run in two commands.

**Tasks**
1. `Dockerfile` (python:3.11-slim, non-root user, install requirements, pre-download the embedding model at build,
   run uvicorn). Add an `app` service to `docker-compose.yml` that depends on a healthy `db`, runs `python -m app.db`
   and ingest on start if the jobs table is empty.
2. `.github/workflows/ci.yml`: on push/PR → set up Python 3.11 → install → `ruff check .` →
   `pytest -m "not db"`; second job with a `pgvector/pgvector:pg16` service running `pytest -m db`.
   CI must never need a real LLM key.
3. Structured logging (request id, timings for retrieve/rank/explain).
4. `README.md` (final):
   - Problem and what it does, screenshot or GIF placeholder (`docs/demo.gif`).
   - Architecture (mermaid from section 4) and request flow.
   - Quick start: `docker compose up --build`, then open the UI; local dev steps; `.env` setup.
   - **Design decisions and trade-offs**: filters before vectors; LLM only on the top N; grounding check;
     caching; fallback without a key; incremental embeddings.
   - **Evaluation**: paste the table from `eval/results.md` exactly. If not run: "not yet measured".
   - Limitations and next steps (bigger job pool, cross-encoder re-ranker, learning-to-rank from feedback).
   - Data attribution: jobs via Remotive public API; seed data and personas are synthetic.
5. `docs/architecture.md`: module-by-module description.
6. Final pass: `ruff check .`, full test suite, fresh clone → `docker compose up --build` works.

**Acceptance criteria**
- A fresh clone runs with `docker compose up --build` and shows results with no API key (fallback mode).
- CI is green on GitHub.

**Commit:** `chore: Dockerfile, CI, logging and final README`

---

## 10. Definition of done (whole project)

- [ ] All 11 phases committed with the messages above, pushed to GitHub.
- [ ] `docker compose up --build` works from a fresh clone, with or without `GEMINI_API_KEY`.
- [ ] CI green.
- [ ] No secrets in the repo history.
- [ ] README evaluation numbers come from `eval/results.md`, which came from real labels.
- [ ] Every shown reason passes the grounding check.
