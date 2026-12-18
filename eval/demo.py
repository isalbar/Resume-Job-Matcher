"""Reproducible end-to-end Career Copilot demo (works with or without GEMINI_API_KEY)."""

from pathlib import Path

from app.config import get_settings
from app.ingest.seed import load_seed_jobs
from app.llm.base import LLMProvider
from app.llm.gemini import GeminiProvider
from app.matching.coach import evaluate_answer, generate_questions
from app.matching.evidence import build_evidence_map
from app.matching.planner import build_project_plan
from app.matching.rank import rank_candidates
from app.matching.simulator import simulate_growth
from app.models import SimulationRequest
from app.nlp.seniority import from_title
from app.nlp.skills import extract_skills, skill_overlap
from app.resume.profile import build_profile, resume_content_hash

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_PERSONA = EVAL_DIR / "personas" / "02_backend_python.txt"


def run_demo(persona_path: Path = DEFAULT_PERSONA) -> str:
    """Run all Career Copilot stages on a synthetic persona and seed jobs."""
    settings = get_settings()
    provider: LLMProvider | None = (
        GeminiProvider() if (settings.has_llm_key and settings.llm_provider == "gemini") else None
    )

    raw_text = persona_path.read_text(encoding="utf-8")
    rhash = resume_content_hash(raw_text)
    profile = build_profile(raw_text, provider=provider)

    jobs = load_seed_jobs()
    for idx, job in enumerate(jobs, start=1):
        job.id = idx
        job.skills = extract_skills(f"{job.title}\n{job.description}")
        job.seniority = from_title(job.title)

    candidates = []
    for job in jobs:
        ov, _, _ = skill_overlap(profile.skills, job.skills)
        candidates.append((job, ov))
    ranked = rank_candidates(profile, candidates)[:3]

    top = ranked[0]
    ev_map = build_evidence_map(None, top.job, profile, raw_text, rhash, provider=provider)

    missing = top.missing_skills[:2] or ["kubernetes"]
    sim = simulate_growth(
        None,
        job=top.job,
        profile=profile,
        resume_text=raw_text,
        resume_hash=rhash,
        request=SimulationRequest(job_id=top.job.id or 1, added_skills=missing),
        resume_embedding=[0.05] * 384,
        provider=provider,
    )

    plan = build_project_plan(
        None,
        resume_id=1,
        jobs=[m.job for m in ranked],
        profile=profile,
        resume_text=raw_text,
        resume_hash=rhash,
        provider=provider,
    )

    questions = generate_questions(None, top.job, profile, raw_text, rhash, provider=provider)
    sample_answer = (
        "In our FastAPI backend I designed PostgreSQL queries with connection pooling and Redis "
        "caching, cutting p95 latency by 40% across 10k daily requests."
    )
    feedback = (
        evaluate_answer(questions[0], sample_answer, provider=provider) if questions else None
    )

    mode = "Gemini" if provider else "No-key fallback"
    lines = [
        "=== Career Copilot Reproducible Demo ===",
        f"Persona: {profile.headline} ({profile.seniority}) | Mode: {mode}",
        "",
        "1) Top 3 Matches:",
    ]
    for idx, m in enumerate(ranked, start=1):
        lines.append(
            f"   #{idx} {m.job.title} @ {m.job.company} — total={m.score.total:.3f} "
            f"(matched={m.matched_skills}, missing={m.missing_skills})"
        )

    lines.extend(["", f"2) Evidence Map for #{top.job.id} {top.job.title}:"])
    for req in ev_map.requirements[:5]:
        quote_info = f'"{req.resume_quote}"' if req.resume_quote else "None"
        lines.append(f"   - [{req.status}] {req.requirement} -> Resume: {quote_info}")

    lines.extend(
        [
            "",
            "3) Career Simulator (is_simulated=True):",
            f"   Added skills: {sim.simulated_skills}",
            f"   Estimated fit: {sim.before_score.total:.3f} -> {sim.after_score.total:.3f} "
            f"(delta={sim.score_delta:+.3f})",
        ]
    )

    lines.extend(["", "4) Personalized Project Plan:"])
    for proj in plan.projects[:2]:
        lines.append(f"   - {proj.title} [{proj.estimated_effort}] -> skills={proj.target_skills}")

    if questions and feedback:
        lines.extend(
            [
                "",
                "5) Interview Coach:",
                f"   Q ({questions[0].focus_type}): {questions[0].question}",
                f"   Sample Answer Score: {feedback.score}/100 | "
                f"Tip: {feedback.suggested_improvement}",
            ]
        )

    return "\n".join(lines)


def main() -> int:
    """CLI entrypoint for `python -m eval.demo`."""
    print(run_demo())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
