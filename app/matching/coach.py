"""Interview coach: grounded practice questions and structured answer feedback."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from app.config import Settings, get_settings
from app.llm.base import LLMProvider, generate_structured
from app.llm.gemini import GeminiProvider
from app.llm.prompts import INTERVIEW_FEEDBACK_V1, INTERVIEW_QUESTIONS_V1
from app.matching.evidence import _quote_in_text, build_evidence_map
from app.matching.explain import _normalize_text
from app.models import (
    AnswerFeedback,
    EvidenceMap,
    InterviewQuestion,
    InterviewQuestionSet,
    Job,
    ResumeProfile,
)

if TYPE_CHECKING:
    import psycopg


def _verify_question_grounding(
    questions: list[InterviewQuestion],
    resume_text: str,
) -> list[InterviewQuestion]:
    """Ensure no question cites a fabricated resume_quote."""
    checked: list[InterviewQuestion] = []
    for idx, q in enumerate(questions, start=1):
        qid = q.id or f"q{idx}"
        quote = q.resume_quote
        focus = q.focus_type
        if quote and not _quote_in_text(quote, resume_text):
            quote = None
        if focus == "evidence_deep_dive" and not quote:
            focus = "gap_probe"
        checked.append(
            q.model_copy(
                update={
                    "id": qid,
                    "focus_type": focus,
                    "resume_quote": quote,
                }
            )
        )
    return checked


def _fallback_questions(evidence_map: EvidenceMap, job: Job) -> list[InterviewQuestion]:
    """Build deterministic practice questions from an EvidenceMap."""
    questions: list[InterviewQuestion] = []
    supported = [
        r for r in evidence_map.requirements if r.status in ("supported", "partially_supported")
    ]
    unverified = [r for r in evidence_map.requirements if r.status == "unverified"]

    for req in supported[:2]:
        qid = f"q{len(questions) + 1}"
        skills_str = ", ".join(req.skills) or req.requirement
        questions.append(
            InterviewQuestion(
                id=qid,
                question=(
                    f"Walk me through your hands-on work with {skills_str} as referenced in your "
                    f"resume. What trade-offs, bottlenecks, or measurable outcomes did you own?"
                ),
                focus_type="evidence_deep_dive" if req.resume_quote else "gap_probe",
                job_requirement=req.requirement,
                resume_quote=req.resume_quote,
                rubric_points=[
                    f"Concrete architecture or implementation details for {skills_str}",
                    "Trade-offs considered and why your approach was chosen",
                    "Measurable outcome (latency, reliability, or user impact)",
                ],
            )
        )

    for req in unverified[:2]:
        qid = f"q{len(questions) + 1}"
        skills_str = ", ".join(req.skills) or req.requirement
        questions.append(
            InterviewQuestion(
                id=qid,
                question=(
                    f"This {job.title} role requires {req.requirement}, which isn't detailed on "
                    f"your resume. How would you design, test, and ramp up on {skills_str} in your "
                    "first 30 days?"
                ),
                focus_type="gap_probe",
                job_requirement=req.requirement,
                resume_quote=None,
                rubric_points=[
                    f"Accurate mental model of {skills_str} core concepts",
                    "Transferable experience from adjacent tools you have used",
                    "Practical validation or testing plan",
                ],
            )
        )

    if not questions:
        questions.append(
            InterviewQuestion(
                id="q1",
                question=f"Why are you a strong fit for {job.title} at {job.company}?",
                focus_type="gap_probe",
                job_requirement=job.title,
                resume_quote=None,
                rubric_points=[
                    "Relevant technical project example",
                    "Clear role alignment and measurable impact",
                ],
            )
        )
    return questions


def generate_questions(
    conn: psycopg.Connection | None,
    job: Job,
    profile: ResumeProfile,
    resume_text: str,
    resume_hash: str,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> list[InterviewQuestion]:
    """Generate grounded interview practice questions for a (resume, job) pair."""
    cfg = settings or get_settings()
    active_provider = provider
    if active_provider is None and cfg.has_llm_key and cfg.llm_provider == "gemini":
        active_provider = GeminiProvider()

    evidence_map = build_evidence_map(
        conn,
        job=job,
        profile=profile,
        resume_text=resume_text,
        resume_hash=resume_hash,
        provider=active_provider,
        settings=cfg,
    )

    if active_provider is not None:
        ev_lines = [
            f"- [{r.status}] {r.requirement} | resume_quote={r.resume_quote!r}"
            for r in evidence_map.requirements
        ]
        prompt = INTERVIEW_QUESTIONS_V1.format(
            title=job.title,
            company=job.company,
            evidence_block="\n".join(ev_lines) or "none",
            resume_text=resume_text[:5000],
        )
        raw = generate_structured(
            active_provider,
            prompt,
            InterviewQuestionSet,
            retries=1,
            timeout=float(cfg.llm_timeout_seconds),
        )
        if raw is not None and raw.questions:
            return _verify_question_grounding(raw.questions[:5], resume_text)

    return _fallback_questions(evidence_map, job)


def _fallback_feedback(question: InterviewQuestion, answer_text: str) -> AnswerFeedback:
    """Evaluate an interview answer deterministically using rubric and STAR signals."""
    ans_norm = _normalize_text(answer_text)
    word_count = len(ans_norm.split())

    strengths: list[str] = []
    missing_points: list[str] = []
    score = 35

    if word_count >= 35:
        score += 20
        strengths.append("Provided a detailed explanation with sufficient context.")
    else:
        missing_points.append("Expand with more concrete context and implementation steps.")

    has_metric = bool(re.search(r"\b\d+(\.\d+)?(%|ms|s|x|k|mb|gb)?\b", answer_text.lower()))
    if has_metric:
        score += 20
        strengths.append("Included concrete numbers or measurable outcomes.")
    else:
        missing_points.append("Add a measurable outcome (e.g., latency, test coverage, or scale).")

    covered = 0
    for pt in question.rubric_points:
        tokens = [t for t in _normalize_text(pt).split() if len(t) > 3]
        if tokens and any(tok in ans_norm for tok in tokens):
            covered += 1
    if question.rubric_points:
        rubric_ratio = covered / len(question.rubric_points)
        score += round(25 * rubric_ratio)
        if covered > 0:
            strengths.append(
                f"Addressed {covered}/{len(question.rubric_points)} rubric focus areas."
            )
        if covered < len(question.rubric_points):
            missing_points.append(
                "Explicitly cover: " + "; ".join(question.rubric_points[covered:][:2])
            )

    score = max(0, min(100, score))
    suggestion = (
        "Structure your answer with Situation -> Action -> Measurable Result, and tie it directly "
        f"to '{question.job_requirement}'."
    )
    return AnswerFeedback(
        question_id=question.id,
        score=score,
        strengths=strengths or ["Attempted the question."],
        missing_points=missing_points,
        suggested_improvement=suggestion,
        fallback=True,
    )


def evaluate_answer(
    question: InterviewQuestion,
    answer_text: str,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> AnswerFeedback:
    """Evaluate a candidate's answer via LLM with deterministic rubric fallback."""
    cfg = settings or get_settings()
    active_provider = provider
    if active_provider is None and cfg.has_llm_key and cfg.llm_provider == "gemini":
        active_provider = GeminiProvider()

    if active_provider is not None:
        prompt = INTERVIEW_FEEDBACK_V1.format(
            question=question.question,
            focus_type=question.focus_type,
            job_requirement=question.job_requirement,
            rubric_points="; ".join(question.rubric_points) or "clarity and accuracy",
            answer_text=answer_text[:4000],
            question_id=question.id,
        )
        raw = generate_structured(
            active_provider,
            prompt,
            AnswerFeedback,
            retries=1,
            timeout=float(cfg.llm_timeout_seconds),
        )
        if raw is not None:
            return raw.model_copy(update={"question_id": question.id, "fallback": False})

    return _fallback_feedback(question, answer_text)
