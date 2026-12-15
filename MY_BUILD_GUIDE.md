# My Build Guide — Resume–Job Matcher with Antigravity

> **For me (the human).** Follow this top to bottom. The agent reads
> `docs/IMPLEMENTATION_PLAN.md`; I drive it phase by phase, review its plan, check its work,
> and push to GitHub after every phase.

**What I'll end up with:** a GitHub repo where you upload a resume and get matching jobs, each with
a reason that quotes the job's real text. It's built with an LLM (structured JSON), embeddings +
pgvector semantic search, hybrid ranking, a feedback loop and a real evaluation. It maps directly
onto AI-agent, job-matching and semantic-search internship roles.

**Time:** about 2–4 focused days. 11 phases, each 30–90 minutes including review.

---

## Part A — One-time setup (≈ 30 minutes)

### A1. Install and sign up

| Need | Where | Check it works |
| --- | --- | --- |
| Antigravity IDE | antigravity.google | Opens and you're signed in |
| Python 3.11 | python.org (tick "Add to PATH" on Windows) | `python --version` → 3.11.x |
| Docker Desktop | docker.com | `docker compose version` works, Docker is **running** |
| Git | git-scm.com | `git --version` |
| GitHub account | github.com | You can create a repo |
| Gemini API key (free tier) | aistudio.google.com → "Get API key" | Copy it somewhere safe |

> The app also runs **without** a Gemini key (fallback mode), so a key problem never blocks you.

### A2. Create the GitHub repo

1. On GitHub: **New repository** → name `resume-job-matcher` → Public → **don't** add a README
   (the agent writes one) → Create.
2. Copy the repo URL, e.g. `https://github.com/<your-username>/resume-job-matcher.git`.

### A3. Create the project folder and connect it

Open a terminal (PowerShell on Windows):

```
mkdir resume-job-matcher
cd resume-job-matcher
git init
git branch -M main
git remote add origin https://github.com/<your-username>/resume-job-matcher.git
mkdir docs
```

Copy **`IMPLEMENTATION_PLAN.md`** into `docs/IMPLEMENTATION_PLAN.md`.

### A4. Add the agent's rules file

Create **`AGENTS.md`** in the project root with exactly this content. Antigravity reads rules from
`AGENTS.md` in the project folder (or from `.agents/rules/*.md`) on every turn, so the agent won't forget them.

```markdown
# Rules for this repository

- The spec is docs/IMPLEMENTATION_PLAN.md. Read it fully before any work. It wins over your own ideas.
- Work on ONE phase only: the phase I name. Never start the next phase.
- Always show an Implementation Plan and Task List first and wait for my approval.
- After implementing, run that phase's "Verify" commands, paste the real output in the walkthrough,
  and fix failures before saying the phase is done.
- Never commit .env or any API key. Never print my key in logs or output.
- Never invent metrics, results or data. Synthetic data must be labelled synthetic.
- Tests must use MockProvider and must never call a real LLM API.
- Use `python -m ...` commands and pathlib. The project must work on Windows and Linux.
- Keep functions small, typed, and documented. Run `ruff check .` before finishing.
- Commit at the end of the phase with the exact commit message from the plan. Do not push unless I ask.
```

### A5. Open it in Antigravity and set it up

1. **File → Open Folder** → select `resume-job-matcher`.
2. In the agent panel, choose **Planning** mode (not Fast). Planning mode makes the agent produce
   an Implementation Plan and Task List before it touches code.
3. In settings, pick a **review-driven** policy so it asks before running terminal commands and
   editing files. Don't use a fully autonomous mode for this project.
4. Create `.env` yourself (never ask the agent to put your key in a file it will commit):
   copy `.env.example` once Phase 0 creates it, then paste your Gemini key after `GEMINI_API_KEY=`.

---

## Part B — The loop I repeat for every phase

```
1. Paste the phase prompt  →  2. Read the agent's plan  →  3. Approve or correct
→  4. Agent implements + runs Verify  →  5. I check it myself  →  6. Commit + push
```

### B1. The prompt to paste (change only the phase number and name)

```
Read AGENTS.md and docs/IMPLEMENTATION_PLAN.md fully.
Implement ONLY Phase <N> — <phase name>.
First give me the Implementation Plan and Task List for this phase and wait for my approval.
After implementing, run every "Verify" command for Phase <N>, show me the real output,
and write a walkthrough. Then commit with the exact commit message from the plan and stop.
Do not start Phase <N+1>.
```

### B2. What to check in the agent's plan before approving

- [ ] It lists **only** this phase's tasks. If it starts next-phase work, comment "Only Phase N".
- [ ] The files it will create match section 5 of the plan (same names and folders).
- [ ] No API key in any file except `.env`.
- [ ] Tests use `MockProvider` (from Phase 3 on).
- [ ] It says it will run the Verify commands.

If something is off, leave a comment on the plan (e.g. "use psycopg v3, not psycopg2") and ask it to revise.

### B3. After the agent finishes: my own 2-minute check

1. Read the walkthrough. Did the Verify commands **actually pass** (real output, not "should pass")?
2. Run the tests myself: `pytest -m "not db" -q` (and `pytest -q` once Docker is up).
3. Open 1–2 of the new files and make sure I can explain them in one sentence each.
4. Then push:

```
git status            # make sure .env is NOT listed
git push -u origin main
```

> If `.env` ever shows up in `git status`, stop, add it to `.gitignore`, and don't push.

---

## Part C — Phase by phase: what to ask, check and learn

| # | Phase | My check after it's done | What I should be able to explain afterwards |
| --- | --- | --- | --- |
| 0 | Scaffold & environment | `docker compose up -d db`, `python -m app.db` and `pytest -m "not db"` all pass | Why pgvector lives inside Postgres; why port 5433 |
| 1 | Job ingestion | Run ingest twice; second run inserts 0 | Idempotent upserts; content hash; why I deactivate missing jobs |
| 2 | Skills, seniority, embeddings | Second ingest embeds 0 jobs | What an embedding is; why I only re-embed changed jobs |
| 3 | LLM layer + resume profile | Upload a real resume: profile JSON looks right; also works with the key removed | Structured outputs, Pydantic validation, retry then fallback |
| 4 | Retrieval | "never: sales" removes all sales jobs; timing printed | Filters before vectors; cosine distance `<=>`; HNSW index |
| 5 | Hybrid ranking | Table shows score components that add up | Why hybrid beats pure semantic; tunable weights |
| 6 | Grounded explanations | Every reason shows a quote I can find in the job text | Hallucination control by code, not by prompt alone; caching |
| 7 | API + UI | App runs at http://127.0.0.1:8000, I can upload and see matches | REST design; why the UI is a single static page |
| 8 | Preferences + feedback | "Never this company" removes it on the next load | How feedback changes ranking; preference memory |
| 9 | Evaluation | I label the jobs myself (~15 min); `eval/results.md` is created | Precision@5, Recall@10, NDCG@10, MRR; three configs compared |
| 10 | Docker, CI, README | Fresh clone + `docker compose up --build` works; CI is green | How a reviewer runs my project in 2 commands |

### Phase-specific notes

- **Phase 1:** the Remotive API is free and public, but don't let the agent call it in a loop. One
  fetch per ingest run is enough. The UI must credit "Jobs via Remotive".
- **Phase 2:** the first run downloads the embedding model (~90 MB). That's normal.
- **Phase 3:** test with my own resume PDF. Check the skills list for invented skills.
- **Phase 6:** try to break it. Open a job and confirm each quoted reason really appears in it.
- **Phase 9: I do the labelling, not the agent.** Honest labels are the whole point. Mark a job
  relevant only if I'd genuinely send it to that persona.
- **Phase 10:** record a 20–30 second screen GIF (ScreenToGif on Windows) of upload → matches → reasons,
  save it as `docs/demo.gif`, and commit it.

---

## Part D — When things go wrong

| Problem | Fix |
| --- | --- |
| `docker` errors / connection refused on 5433 | Start Docker Desktop; run `docker compose ps`; wait for the db to be "healthy" |
| `extension "vector" does not exist` | The db must use the `pgvector/pgvector:pg16` image. Run `docker compose down -v` and then `up -d db` again |
| PowerShell won't activate the venv | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then `.venv\Scripts\activate` |
| Gemini 429 / quota errors | Free tier limits. The app should fall back automatically; reduce `EXPLAIN_TOP_N` to 3 |
| Agent did two phases at once | Ask it to revert to the last commit (`git reset --hard HEAD`) and redo only the requested phase |
| Agent says tests pass but didn't run them | Ask: "Run the Verify commands now and paste the full output." |
| Agent hard-coded my API key somewhere | Remove it, **rotate the key** in AI Studio, and check `git log -p` before pushing |
| Remotive API down | Use `python -m app.ingest.run --source seed`; the app works on synthetic jobs |

---

## Part E — After it's done

1. **Pin the repo** on my GitHub profile. Add topics: `llm`, `semantic-search`, `pgvector`, `fastapi`,
   `recommender-system`, `rag`.
2. **Resume bullet** (fill the brackets with *my real* numbers from `eval/results.md`, nothing else):

   > **Resume–Job Matcher** | Python, FastAPI, PostgreSQL + pgvector, Gemini, Sentence-Transformers
   > – Built a job-matching system that filters in SQL, retrieves with pgvector semantic search over [N] live
   > postings, and ranks with a hybrid score, improving NDCG@10 from [A] to [B] over semantic-only search on a
   > hand-labelled eval set.
   > – Generated LLM match explanations as validated structured JSON with a grounding check that drops any reason
   > whose quoted evidence isn't in the job or resume text, plus caching and a no-key fallback.

3. **Interview prep:** for each phase, be able to answer "why did you do it this way?" in two sentences.
   The "What I should be able to explain" column in Part C is the list.
4. **Be honest about what's synthetic:** the seed jobs and the eval personas are synthetic; live jobs come from Remotive.

---

## Quick checklist

- [ ] Part A done: tools installed, repo created, plan copied to `docs/`, `AGENTS.md` created, Planning mode on
- [ ] Phase 0 ✅ pushed
- [ ] Phase 1 ✅ pushed
- [ ] Phase 2 ✅ pushed
- [ ] Phase 3 ✅ pushed
- [ ] Phase 4 ✅ pushed
- [ ] Phase 5 ✅ pushed
- [ ] Phase 6 ✅ pushed
- [ ] Phase 7 ✅ pushed
- [ ] Phase 8 ✅ pushed
- [ ] Phase 9 ✅ labelled by me, results generated, pushed
- [ ] Phase 10 ✅ Docker + CI green + README + demo GIF, pushed
- [ ] Repo pinned, resume bullet written with real numbers
