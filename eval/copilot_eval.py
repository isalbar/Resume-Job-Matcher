"""Evaluate Career Copilot evidence grounding rate and stage latencies."""

import math
import time
from datetime import date
from pathlib import Path

from app.ingest.seed import load_seed_jobs
from app.matching.coach import evaluate_answer, generate_questions
from app.matching.evidence import _quote_in_text, build_evidence_map
from app.matching.explain import explain_matches, is_grounded
from app.matching.planner import build_project_plan
from app.matching.rank import rank_candidates
from app.matching.simulator import simulate_growth
from app.models import EvidenceMap, Job, Match, SimulationRequest
from app.nlp.seniority import from_title
from app.nlp.skills import extract_skills, skill_overlap
from app.resume.profile import build_profile, resume_content_hash

EVAL_DIR = Path(__file__).resolve().parent
PERSONAS_DIR = EVAL_DIR / "personas"
COPILOT_RESULTS_PATH = EVAL_DIR / "copilot_results.md"


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a non-empty float list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def measure_evidence_grounding_rate(evidence_maps: list[tuple[EvidenceMap, str]]) -> float:
    """Return fraction of supported/partially_supported items with verified resume quotes."""
    total_claimed = 0
    verified = 0
    for ev_map, resume_text in evidence_maps:
        for req in ev_map.requirements:
            if req.status in ("supported", "partially_supported"):
                total_claimed += 1
                if _quote_in_text(req.resume_quote, resume_text):
                    verified += 1
    if total_claimed == 0:
        return 1.0
    return verified / total_claimed


def measure_explanation_grounding_rate(matches: list[Match], resume_text: str) -> float:
    """Return fraction of explanation reasons whose evidence quote is grounded."""
    total = 0
    verified = 0
    for m in matches:
        if m.explanation is None:
            continue
        job_text = f"{m.job.title}\n{m.job.description}"
        for reason in m.explanation.reasons:
            total += 1
            if is_grounded(reason, job_text, resume_text):
                verified += 1
    if total == 0:
        return 1.0
    return verified / total


def _enrich_seed_jobs() -> list[Job]:
    """Load synthetic seed jobs and populate skills + seniority."""
    jobs = load_seed_jobs()
    for idx, job in enumerate(jobs, start=1):
        job.id = idx
        job.skills = extract_skills(f"{job.title}\n{job.description}")
        job.seniority = from_title(job.title)
    return jobs


def run_copilot_eval(output_path: Path | None = COPILOT_RESULTS_PATH) -> str:
    """Measure Career Copilot grounding rates and per-stage latencies over synthetic personas."""
    jobs = _enrich_seed_jobs()
    persona_files = sorted(PERSONAS_DIR.glob("*.txt"))

    latencies: dict[str, list[float]] = {
        "rank": [],
        "explain": [],
        "evidence_map": [],
        "simulate": [],
        "project_plan": [],
        "interview_coach": [],
    }
    ev_pairs: list[tuple[EvidenceMap, str]] = []
    exp_rates: list[float] = []

    for pfile in persona_files:
        raw_text = pfile.read_text(encoding="utf-8")
        rhash = resume_content_hash(raw_text)
        profile = build_profile(raw_text, provider=None)

        # Proxy semantic similarity using skill overlap so offline eval works without torch DLLs
        candidates = []
        for job in jobs:
            ov, _, _ = skill_overlap(profile.skills, job.skills)
            candidates.append((job, ov))

        t0 = time.perf_counter()
        ranked = rank_candidates(profile, candidates)[:5]
        latencies["rank"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        explained = explain_matches(None, ranked[:3], profile, raw_text, rhash, provider=None)
        latencies["explain"].append((time.perf_counter() - t0) * 1000.0)
        exp_rates.append(measure_explanation_grounding_rate(explained, raw_text))

        top_job = ranked[0].job
        t0 = time.perf_counter()
        ev_map = build_evidence_map(None, top_job, profile, raw_text, rhash, provider=None)
        latencies["evidence_map"].append((time.perf_counter() - t0) * 1000.0)
        ev_pairs.append((ev_map, raw_text))

        missing = ranked[0].missing_skills[:2] or ["kubernetes"]
        t0 = time.perf_counter()
        simulate_growth(
            None,
            job=top_job,
            profile=profile,
            resume_text=raw_text,
            resume_hash=rhash,
            request=SimulationRequest(job_id=top_job.id or 1, added_skills=missing),
            resume_embedding=[0.05] * 384,
            provider=None,
        )
        latencies["simulate"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        build_project_plan(
            None,
            resume_id=1,
            jobs=[m.job for m in ranked[:3]],
            profile=profile,
            resume_text=raw_text,
            resume_hash=rhash,
            provider=None,
        )
        latencies["project_plan"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        qs = generate_questions(None, top_job, profile, raw_text, rhash, provider=None)
        if qs:
            evaluate_answer(
                qs[0],
                "We built FastAPI endpoints with PostgreSQL, cutting p95 latency by 35%.",
                provider=None,
            )
        latencies["interview_coach"].append((time.perf_counter() - t0) * 1000.0)

    ev_rate = measure_evidence_grounding_rate(ev_pairs)
    exp_rate = sum(exp_rates) / len(exp_rates) if exp_rates else 1.0

    lines = [
        "# Career Copilot Evaluation Results",
        "",
        f"- **Date:** {date.today().isoformat()}",
        f"- **Personas evaluated:** {len(persona_files)} (synthetic)",
        f"- **Job pool:** {len(jobs)} synthetic seed postings (no-key fallback mode)",
        f"- **Evidence grounding rate:** {ev_rate * 100:.1f}%",
        f"- **Explanation grounding rate:** {exp_rate * 100:.1f}%",
        "",
        "## Stage Latency (ms)",
        "",
        "| Stage | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: |",
    ]
    for stage, vals in latencies.items():
        lines.append(f"| {stage} | {percentile(vals, 50):.2f} | {percentile(vals, 95):.2f} |")
    lines.append("")
    report = "\n".join(lines)
    if output_path is not None:
        output_path.write_text(report, encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for `python -m eval.copilot_eval`."""
    print(run_copilot_eval())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
