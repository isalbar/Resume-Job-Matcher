# Career Copilot — Implementation Plan (Phases 11–15)

> **Extension of `IMPLEMENTATION_PLAN.md` (Phases 0–10 complete).**
> Upgrades Resume–Job Matcher into an **evidence-based career assistant** while reusing existing LLM, NLP, ranking, grounding, database, API, UI, and evaluation infrastructure without duplicating features.

---

## 1. Reuse & Non-Duplication Inventory (Phases 0–10)

Before adding new modules, every phase below **must reuse** these existing components:

| Capability | Existing Module / Symbol | How Phases 11–15 Reuse It |
| --- | --- | --- |
| LLM structured JSON + retry | `app/llm/base.py` (`LLMProvider`, `generate_structured`) | All new structured outputs (`EvidenceMap`, `ProjectPlan`, `InterviewQuestion`, `AnswerFeedback`) |
| LLM backends & prompts | `app/llm/gemini.py`, `app/llm/mock.py`, `app/llm/prompts.py` | Add versioned prompt constants & `MockProvider` schema fixtures |
| Grounding verification | `app/matching/explain.py` (`_normalize_text`, `is_grounded`) | Verify every resume/job quote in Evidence Mapping & Interview Coach |
| Skills & seniority NLP | `app/nlp/skills.py`, `app/nlp/seniority.py` | Deterministic requirement/gap fallback & skill normalization |
| Embeddings | `app/nlp/embeddings.py` (`embed`), `app/resume/profile.py` | Re-embed ephemeral simulated profiles in Phase 12 |
| Hybrid ranking | `app/matching/rank.py` (`rank_candidates`, `RankingWeights`, `ScoreBreakdown`) | Compute exact score deltas in Phase 12 (never duplicate score math) |
| Data access & caching | `app/db.py`, `app/repository.py`, `app/schema.sql` | Reuse `resumes`, `jobs`, `preferences`, `feedback`; add minimal tables for new artifacts |
| API & static UI | `app/api/routes.py`, `app/static/{index.html,styles.css,app.js}` | Extend existing FastAPI router & single-page UI (no frontend framework) |
| Evaluation & metrics | `app/matching/metrics.py`, `eval/run_eval.py`, `eval/personas/` | Extend existing eval harness for evidence accuracy & latency |

---

## 2. Hard Rules (carry forward from Phases 0–10)

1. **One phase at a time.** Wait for user approval before implementing each phase.
2. **Never invent metrics or quotes.** Every evidence quote must pass code-level substring verification against the real resume or job text. Evaluation numbers must come from real script runs.
3. **Always support no-key fallback.** Missing `GEMINI_API_KEY`, timeouts, or validation errors must degrade gracefully to deterministic fallbacks.
4. **Tests use `MockProvider`** and never call a real LLM API.
5. **Strict separation of real vs. simulated data.** Simulated skills/projects must never mutate stored `resumes` or `evidence_maps`.

---

## 3. Phases

### Phase 11 — Evidence mapping

**Goal:** Link each job requirement to exact resume passages and classify it as `supported`, `partially_supported`, or `unverified`.

**Tasks**
1. **Models (`app/models.py`):**
   - `EvidenceStatus = Literal["supported", "partially_supported", "unverified"]`
   - `RequirementEvidence`: `requirement: str`, `status: EvidenceStatus`, `resume_quote: str | None`, `job_quote: str | None`, `skills: list[str]`, `rationale: str`.
   - `EvidenceMap`: `job_id: int`, `resume_hash: str`, `requirements: list[RequirementEvidence]`, `grounded: bool = True`, `fallback: bool = False`.
2. **Schema & Cache (`app/schema.sql`, `app/repository.py`):**
   - Add `evidence_maps (resume_hash TEXT, job_id BIGINT, prompt_version TEXT, evidence JSONB, created_at TIMESTAMPTZ, PRIMARY KEY (resume_hash, job_id, prompt_version))`.
   - Add `get_cached_evidence_map` / `save_cached_evidence_map`.
3. **Evidence Mapper (`app/matching/evidence.py`):**
   - Add `EVIDENCE_MAP_V1` prompt to `app/llm/prompts.py` and `EvidenceMap` fixture to `MockProvider`.
   - Reuse `_normalize_text` / `is_grounded` from `app/matching/explain.py`: verify `resume_quote` exists in `raw_text` and `job_quote` exists in `job_text`. If a `supported`/`partially_supported` item has an ungrounded `resume_quote`, clear the quote, downgrade to `unverified`, and set `grounded=False`.
   - Deterministic fallback (when no LLM key or LLM fails): extract job requirements from bullet lines / `job.skills`, match against `profile.skills` and resume sentences, and attach exact matching resume lines as `resume_quote`.
4. **API & UI (`app/api/routes.py`, `app/static/`):**
   - `GET /api/resumes/{resume_id}/jobs/{job_id}/evidence` returning `EvidenceMap`.
   - Add an "Evidence Map" section inside the existing job detail modal (or expandable match drawer) showing badges for **Supported**, **Partially Supported**, and **Unverified** alongside exact quoted passages.
5. **Tests (`tests/test_evidence_map.py`):**
   - Grounding downgrades fabricated quotes to `unverified` (`grounded=False`).
   - Deterministic fallback produces valid `EvidenceMap` without an LLM key.
   - Cache hit avoids a second LLM call; `TestClient` endpoint test passes.

**Acceptance criteria**
- Every `supported` or `partially_supported` requirement returned by the API has a `resume_quote` verified to exist in the candidate's actual resume text.
- Unverified requirements are clearly separated from supported ones.
- Works end-to-end with `GEMINI_API_KEY` empty (fallback mode) and caches results in Postgres.
- `ruff check .` and `pytest -m "not db"` pass.

---

### Phase 12 — Career simulator

**Goal:** Let users simulate completing a project or learning a skill, see which requirements could improve, and inspect the estimated score change — keeping simulated evidence strictly separate from real evidence.

**Tasks**
1. **Models (`app/models.py`):**
   - `SimulationRequest`: `job_id: int`, `added_skills: list[str]`, `completed_project: str | None = None`.
   - `SimulatedRequirementDelta`: `requirement: str`, `before_status: EvidenceStatus`, `after_status: EvidenceStatus`, `is_simulated: bool = True`.
   - `SimulationResult`: `job_id: int`, `before_score: ScoreBreakdown`, `after_score: ScoreBreakdown`, `score_delta: float`, `improved_requirements: list[SimulatedRequirementDelta]`, `simulated_skills: list[str]`, `explanation: str`, `is_simulated: bool = True`.
2. **Simulator Engine (`app/matching/simulator.py`):**
   - Normalize `added_skills` via `app/nlp/skills.py` (`normalize_profile_skills`) and optionally extract skills from `completed_project` via `extract_skills`.
   - Build an **ephemeral in-memory** `ResumeProfile` and embedding (`embed([resume_embedding_text(sim_profile)])`) — **never** write to `resumes` or `evidence_maps`.
   - Compute `before_score` and `after_score` by calling `rank_candidates` (`app/matching/rank.py`) with the same `RankingWeights` and `FeedbackSignals` so score math is 100% consistent.
   - Diff against the Phase 11 `EvidenceMap` to identify which `unverified` / `partially_supported` requirements would improve, marking every delta `is_simulated=True`.
3. **API & UI (`app/api/routes.py`, `app/static/`):**
   - `POST /api/resumes/{resume_id}/simulate` accepting `SimulationRequest` and returning `SimulationResult`.
   - Add a "Simulate Skill / Project" panel in the UI displaying Before → After score breakdown, `+delta`, improved requirements, and a prominent **"Simulated (not on your real resume)"** badge.
4. **Tests (`tests/test_simulator.py`):**
   - Adding a missing job skill increases `skills` and `total` score deterministically.
   - Stored `resumes` profile and real `EvidenceMap` remain completely unchanged after simulation.
   - API `TestClient` test verifies `is_simulated=True` and accurate `score_delta`.

**Acceptance criteria**
- Simulation never mutates the user's stored resume, skills, embedding, or cached real `EvidenceMap`.
- Score changes are computed via `rank_candidates` (no duplicated ranking formula) and match `after_score.total - before_score.total`.
- Every simulated requirement improvement is explicitly tagged `is_simulated=True` in the API and visually separated in the UI.
- `ruff check .` and `pytest -m "not db"` pass.

---

### Phase 13 — Personalized project planner

**Goal:** Recommend practical portfolio projects based on `unverified` skills/requirements, including deliverables, estimated effort, and the exact job requirements each project addresses.

**Tasks**
1. **Models (`app/models.py`):**
   - `PortfolioProject`: `title: str`, `summary: str`, `target_skills: list[str]`, `addresses_requirements: list[str]`, `target_job_ids: list[int]`, `deliverables: list[str]`, `estimated_effort: str` (e.g., `"1–2 weeks"`), `fallback: bool = False`.
   - `ProjectPlan`: `resume_id: int`, `unverified_skills: list[str]`, `projects: list[PortfolioProject]`.
2. **Planner (`app/matching/planner.py`):**
   - Gather `unverified` requirements (via Phase 11 `evidence.py`) and `missing_skills` from the user's top matches (or a specified `job_id`).
   - Add `PROJECT_PLAN_V1` prompt to `app/llm/prompts.py` and `ProjectPlan` fixture to `MockProvider`.
   - Validate LLM output with `generate_structured`; filter `target_skills` to canonical skills and ensure `addresses_requirements` maps back to real unverified items.
   - Deterministic fallback: group missing skills by domain (backend API, data/SQL, ML/RAG, DevOps, frontend) and generate concrete, scoped project templates with deliverables and effort estimates.
3. **API & UI (`app/api/routes.py`, `app/static/`):**
   - `POST /api/resumes/{resume_id}/projects/plan` (optional `job_id` filter).
   - Add a "Project Planner" panel in the UI showing recommended projects, deliverables checklist, effort badge, addressed requirements, and a **"Simulate this project"** button that calls Phase 12 `POST /api/resumes/{id}/simulate`.
4. **Tests (`tests/test_planner.py`):**
   - Valid `MockProvider` plan, invalid-output fallback, and verification that projects reference real unverified skills/requirements.
   - API `TestClient` test for `POST /api/resumes/{id}/projects/plan`.

**Acceptance criteria**
- Every recommended project includes concrete deliverables, an estimated effort string, and maps to real `unverified` requirements or `missing_skills` from the candidate's matches.
- Works cleanly in no-key fallback mode.
- Clicking "Simulate this project" in the UI previews score impact via Phase 12 without modifying real resume evidence.
- `ruff check .` and `pytest -m "not db"` pass.

---

### Phase 14 — Interview coach

**Goal:** Generate practice questions grounded in job requirements and actual resume evidence, and provide structured feedback on user answers.

**Tasks**
1. **Models (`app/models.py`):**
   - `InterviewQuestion`: `id: str`, `question: str`, `focus_type: Literal["evidence_deep_dive", "gap_probe"]`, `job_requirement: str`, `resume_quote: str | None = None`, `rubric_points: list[str]`.
   - `AnswerFeedback`: `question_id: str`, `score: int` (0–100), `strengths: list[str]`, `missing_points: list[str]`, `suggested_improvement: str`, `fallback: bool = False`.
   - `InterviewSession`: `session_id: int`, `resume_id: int`, `job_id: int`, `questions: list[InterviewQuestion]`, `answers: list[AnswerFeedback]`.
2. **Schema & Repository (`app/schema.sql`, `app/repository.py`):**
   - Add `interview_sessions (id BIGSERIAL PRIMARY KEY, resume_id BIGINT REFERENCES resumes(id) ON DELETE CASCADE, job_id BIGINT REFERENCES jobs(id) ON DELETE CASCADE, questions JSONB NOT NULL, answers JSONB NOT NULL DEFAULT '[]', created_at TIMESTAMPTZ DEFAULT now())`.
3. **Coach Engine (`app/matching/coach.py`):**
   - Reuse Phase 11 `EvidenceMap` (`supported` items → `evidence_deep_dive` questions citing `resume_quote`; `unverified` items → `gap_probe` questions without fabricated resume quotes).
   - Add `INTERVIEW_QUESTIONS_V1` and `INTERVIEW_FEEDBACK_V1` prompts to `app/llm/prompts.py` + `MockProvider` fixtures.
   - Verify any `resume_quote` on generated questions via `is_grounded`; drop ungrounded quotes.
   - Deterministic fallback: generate targeted questions from `EvidenceMap` items and evaluate answers using rubric-keyword coverage + STAR structure heuristics (`situation/action/result` or concrete metrics).
4. **API & UI (`app/api/routes.py`, `app/static/`):**
   - `POST /api/resumes/{resume_id}/jobs/{job_id}/interview` → creates/returns `InterviewSession`.
   - `POST /api/interview/{session_id}/answer` (`{question_id, answer_text}`) → returns `AnswerFeedback` and appends to `interview_sessions.answers`.
   - Add an "Interview Coach" drawer/modal in the UI with question cards, evidence tags, answer textarea, and structured feedback display.
5. **Tests (`tests/test_coach.py`):**
   - Questions never cite fabricated `resume_quote` strings.
   - Answer evaluation works with `MockProvider` and deterministic fallback on LLM failure.
   - API `TestClient` tests for session creation and answer submission.

**Acceptance criteria**
- Every `evidence_deep_dive` question cites a verified quote from the candidate's resume; `gap_probe` questions explicitly target `unverified` requirements without inventing experience.
- Submitting an answer returns structured `AnswerFeedback` (`score`, `strengths`, `missing_points`, `suggested_improvement`) and persists in Postgres.
- Works in both Gemini and no-key fallback modes; `ruff check .` and `pytest -m "not db"` pass.

---

### Phase 15 — Evaluation and portfolio demo

**Goal:** Extend evaluation to measure evidence accuracy, ranking quality, and latency; add a reproducible end-to-end demo and document real measured results.

**Tasks**
1. **Evidence & Latency Evaluation (`eval/copilot_eval.py`, `eval/run_eval.py`):**
   - Reuse `app/matching/metrics.py` (`Precision@5`, `Recall@10`, `NDCG@10`, `MRR`) for ranking quality.
   - Measure **evidence accuracy**:
     - Grounding precision (% of `supported`/`partially_supported` quotes that pass `is_grounded` against raw text).
     - Status accuracy against a small, hand-verified fixture or labelled pairs (e.g., `eval/evidence_labels.json` if present, otherwise report grounding rate + coverage honestly without inventing accuracy numbers).
   - Measure **latency** (p50 and p95 in ms) across `retrieve`, `rank`, `explain`, `evidence_map`, and `simulate`.
   - Write combined summary to `eval/results.md` with date, sample counts, and explicit notes on any unlabelled/fallback runs.
2. **Reproducible Demo (`eval/demo.py`):**
   - CLI `python -m eval.demo`: runs against `seed_jobs.json` + one synthetic persona (`eval/personas/02_backend_python.txt`), prints ranked matches, Evidence Map (`supported` / `partially_supported` / `unverified`), a Career Simulation delta, a Project Plan, and an Interview Coach Q&A — works with or without `GEMINI_API_KEY`.
3. **Documentation (`README.md`, `docs/architecture.md`):**
   - Update `README.md` with the Career Copilot workflow, `python -m eval.demo` quick start, and paste **only real measured output** from `eval/results.md` (or `"not yet measured"` if human labels have not been collected).
   - Update `docs/architecture.md` with the Phase 11–14 modules.
4. **Tests (`tests/test_copilot_eval.py`):**
   - Unit tests for grounding-rate calculation, latency percentile helpers, and `eval.demo` dry-run with `MockProvider`.

**Acceptance criteria**
- `python -m eval.demo` runs cleanly from start to finish in no-key fallback mode and prints all 4 copilot capabilities.
- `eval/results.md` and `README.md` contain **only** real measured numbers (no fabricated metrics).
- `ruff check .`, `pytest -m "not db"`, and `pytest -m db` (against Docker Postgres) all pass, and `docker compose up --build` starts cleanly.
