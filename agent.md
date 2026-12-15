 The spec is docs/IMPLEMENTATION_PLAN.md. Read it fully before any work. It wins over your own ideas.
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