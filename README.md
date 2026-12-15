# Resume–Job Matcher

A local, production-shaped job-matching system that takes a resume (PDF or TXT), builds a validated JSON profile, filters and retrieves candidate postings with PostgreSQL + `pgvector`, ranks them with a hybrid score, and explains top matches using **evidence-grounded quotes** from the job or resume text.

![Demo placeholder](docs/demo.gif)

---

## Architecture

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

**Request flow:** upload resume → extract validated `ResumeProfile` → SQL hard filters → `pgvector` top-200 retrieval → hybrid ranking → grounded LLM explanations for top `EXPLAIN_TOP_N` → interactive web UI → feedback & preference memory update future runs.

See [docs/architecture.md](docs/architecture.md) for a module-by-module breakdown.

---

## Quick Start (Docker)

Run the full stack (PostgreSQL + `pgvector`, automatic schema init, job ingestion, and FastAPI web UI) in two commands:

```bash
cp .env.example .env   # optional: add GEMINI_API_KEY= for Gemini structured outputs
docker compose up --build
```

Then open **http://127.0.0.1:8000** in your browser.

> If `GEMINI_API_KEY` is left empty, the app automatically runs in **no-key fallback mode** using deterministic skill/seniority extraction and template explanations.

### Local Development

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
docker compose up -d db
python -m app.db
python -m app.ingest.run --source both
uvicorn app.api.main:app --reload
```

Run checks:

```bash
ruff check .
pytest -m "not db" -q   # unit tests (MockProvider, no DB or API key required)
pytest -q               # full suite including @pytest.mark.db tests
```

---

## Design Decisions & Trade-offs

- **SQL hard filters before vector search:** `remote_only`, `locations`, `never_keywords`, `never_companies`, seniority bounds, and `never_job` feedback are enforced in one SQL query before `pgvector` cosine distance (`<=>`) ranking, preventing excluded jobs from ever leaking into results.
- **LLM only on the top `N`:** Retrieval and hybrid scoring run over the full pool locally in milliseconds; the LLM is reserved for structured profile extraction and explaining the top `EXPLAIN_TOP_N` matches concurrently.
- **Code-enforced grounding check:** Every LLM reason must include an exact quote (`evidence`) from the declared `job` or `resume` text. Ungrounded reasons are dropped in Python (`grounded=False`), falling back to a deterministic template if none survive.
- **Explanation caching:** Explanations are cached in Postgres by `(resume_hash, job_id, prompt_version)` so repeat requests return instantly without extra LLM calls.
- **No-key fallback:** Missing keys, timeouts, or repeated Pydantic validation failures never crash the app; it degrades gracefully to deterministic extraction and template reasons.
- **Incremental embeddings:** Ingestion deduplicates by `content_hash` and only embeds active jobs where `embedding IS NULL`.

---

## Evaluation

Evaluation compares three configurations (**A. Semantic only**, **B. Hybrid**, **C. Hybrid + LLM re-rank**) across 5 synthetic personas using `Precision@5`, `Recall@10`, `NDCG@10`, and `MRR`:

- **Status:** not yet measured *(run `python -m eval.label_tool` followed by `python -m eval.run_eval` to generate `eval/results.md` from real human labels)*.

---

## Limitations & Next Steps

- **Job pool size:** Currently ingests from the Remotive public API plus ~60 synthetic seed postings; adding more public feeds or ATS connectors would broaden coverage.
- **Bi-encoder retrieval only:** Adding a lightweight cross-encoder re-ranker before LLM explanations could further improve top-10 precision.
- **Heuristic feedback boost:** Feedback currently applies a `+0.05` / `-0.05` skill-overlap adjustment; a learned linear/GBDT ranker trained on accumulated feedback is a natural next step.

---

## Data Attribution

- **Live jobs:** Sourced from the [Remotive public API](https://remotive.com) (`source='remotive'`, credited in the UI footer).
- **Synthetic data:** `data/seed_jobs.json` (~60 postings) and `eval/personas/*.txt` (5 personas) are **synthetic** and explicitly labelled as such.
