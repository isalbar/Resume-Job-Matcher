"""FastAPI route definitions for resume upload, matching, preferences, and feedback."""

from collections.abc import Iterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.db import get_conn
from app.llm.base import LLMProvider
from app.llm.gemini import GeminiProvider
from app.matching.coach import evaluate_answer, generate_questions
from app.matching.evidence import build_evidence_map
from app.matching.pipeline import match
from app.matching.planner import build_project_plan
from app.matching.preferences import merge_preferences, parse_preference_update
from app.matching.simulator import simulate_growth
from app.models import (
    AnswerFeedback,
    AnswerRequest,
    EvidenceMap,
    InterviewSession,
    Job,
    Match,
    Preferences,
    ProjectPlan,
    ProjectPlanRequest,
    ResumeProfile,
    SimulationRequest,
    SimulationResult,
)
from app.nlp.embeddings import embed
from app.repository import (
    append_interview_answer,
    create_interview_session,
    get_interview_session,
    get_job_by_id,
    get_resume_data,
    record_feedback,
    save_resume,
    update_preferences,
    update_resume_skills,
)
from app.resume.extract_text import extract_text_from_bytes
from app.resume.profile import build_profile, normalize_profile_skills, resume_embedding_text

MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB

router = APIRouter()


def get_db() -> Iterator[Any]:
    """Yield a database connection for request handlers, returning 503 if unreachable."""
    try:
        with get_conn() as conn:
            yield conn
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Database unavailable. Configure DATABASE_URL to a PostgreSQL + pgvector instance."
            ),
        ) from exc


def get_llm_provider() -> LLMProvider | None:
    """Return configured GeminiProvider if an API key is set, else None (fallback mode)."""
    settings = get_settings()
    if settings.has_llm_key and settings.llm_provider == "gemini":
        return GeminiProvider()
    return None


DbConn = Annotated[Any, Depends(get_db)]
ProviderDep = Annotated[LLMProvider | None, Depends(get_llm_provider)]


class ResumeUploadResponse(BaseModel):
    """Response returned after uploading and profiling a resume."""

    resume_id: int
    profile: ResumeProfile


class ResumeDetailResponse(BaseModel):
    """Response containing a stored resume's profile and preferences."""

    resume_id: int
    profile: ResumeProfile
    preferences: Preferences


class SkillsUpdateRequest(BaseModel):
    """Payload for updating a candidate's skill chips."""

    skills: list[str] = Field(default_factory=list)


class MatchesResponse(BaseModel):
    """Response containing ranked job matches."""

    resume_id: int
    matches: list[Match]


class FeedbackRequest(BaseModel):
    """Payload for submitting user feedback on a match."""

    resume_id: int
    job_id: int
    signal: Literal["up", "down", "never_company", "never_job"]


class NaturalPreferenceRequest(BaseModel):
    """Payload for natural-language preference updates."""

    text: str = Field(min_length=1, max_length=1000)


@router.get("/health")
def health_check() -> dict[str, Any]:
    """Return database connectivity, embedding model, and LLM key status."""
    settings = get_settings()
    db_ok = False
    try:
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1;")
            db_ok = cur.fetchone() == (1,)
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "db": db_ok,
        "embedding_model": settings.embedding_model,
        "has_llm_key": settings.has_llm_key,
    }


@router.post("/api/resumes", response_model=ResumeUploadResponse)
async def upload_resume(
    file: Annotated[UploadFile, File(...)],
    conn: DbConn,
    provider: ProviderDep,
) -> ResumeUploadResponse:
    """Upload a PDF or TXT resume (<= 2 MB), build profile, store in Postgres, and return ID."""
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Resume file exceeds 2 MB limit.")

    filename = file.filename or "resume.txt"
    try:
        raw_text = extract_text_from_bytes(data, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="Uploaded resume contains no readable text.")

    profile = build_profile(raw_text, provider=provider)
    vec = embed([resume_embedding_text(profile)])[0].tolist()
    resume_id = save_resume(conn, raw_text, profile, embedding=vec)
    return ResumeUploadResponse(resume_id=resume_id, profile=profile)


@router.get("/api/resumes/{resume_id}", response_model=ResumeDetailResponse)
def get_resume(
    resume_id: int,
    conn: DbConn,
) -> ResumeDetailResponse:
    """Return the stored ResumeProfile and Preferences for `resume_id`."""
    data = get_resume_data(conn, resume_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Resume {resume_id} not found.")
    _, _, profile, _, prefs = data
    return ResumeDetailResponse(resume_id=resume_id, profile=profile, preferences=prefs)


@router.put("/api/resumes/{resume_id}/preferences")
def put_preferences(
    resume_id: int,
    prefs: Preferences,
    conn: DbConn,
) -> dict[str, Any]:
    """Update hard-filter preferences for `resume_id`."""
    if get_resume_data(conn, resume_id) is None:
        raise HTTPException(status_code=404, detail=f"Resume {resume_id} not found.")
    saved = update_preferences(conn, resume_id, prefs)
    return {"resume_id": resume_id, "preferences": saved}


@router.post("/api/resumes/{resume_id}/preferences/natural")
def post_natural_preferences(
    resume_id: int,
    payload: NaturalPreferenceRequest,
    conn: DbConn,
    provider: ProviderDep,
) -> dict[str, Any]:
    """Parse a natural-language preference note and merge it into saved preferences."""
    data = get_resume_data(conn, resume_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Resume {resume_id} not found.")
    _, _, _, _, current_prefs = data

    update = parse_preference_update(payload.text, provider=provider)
    if update is None:
        return {
            "applied": False,
            "message": (
                "Could not parse preference note (no LLM key or invalid output). "
                "Please use the form fields."
            ),
            "preferences": current_prefs,
        }

    merged = merge_preferences(current_prefs, update)
    saved = update_preferences(conn, resume_id, merged)
    return {
        "applied": True,
        "message": "Preferences updated from your note.",
        "preferences": saved,
    }


@router.put("/api/resumes/{resume_id}/skills", response_model=ResumeUploadResponse)
def put_skills(
    resume_id: int,
    payload: SkillsUpdateRequest,
    conn: DbConn,
) -> ResumeUploadResponse:
    """Update canonical skills for `resume_id` and refresh its embedding."""
    data = get_resume_data(conn, resume_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Resume {resume_id} not found.")
    _, _, profile, _, _ = data
    canonical, _ = normalize_profile_skills(payload.skills)
    temp_profile = profile.model_copy(update={"skills": canonical})
    vec = embed([resume_embedding_text(temp_profile)])[0].tolist()
    updated = update_resume_skills(conn, resume_id, canonical, embedding=vec)
    assert updated is not None
    return ResumeUploadResponse(resume_id=resume_id, profile=updated)


@router.get("/api/resumes/{resume_id}/matches", response_model=MatchesResponse)
def get_matches(
    resume_id: int,
    conn: DbConn,
    provider: ProviderDep,
    explain: Annotated[bool, Query()] = True,
) -> MatchesResponse:
    """Return ranked job matches with score breakdown and optional grounded explanations."""
    try:
        matches = match(conn, resume_id, explain=explain, provider=provider)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return MatchesResponse(resume_id=resume_id, matches=matches)


@router.post("/api/feedback")
def post_feedback(
    payload: FeedbackRequest,
    conn: DbConn,
) -> dict[str, Any]:
    """Record user feedback ('up', 'down', 'never_company', 'never_job')."""
    feedback_id = record_feedback(conn, payload.resume_id, payload.job_id, payload.signal)
    return {"id": feedback_id, "status": "ok"}


@router.get("/api/jobs/{job_id}", response_model=Job)
def get_job(
    job_id: int,
    conn: DbConn,
) -> Job:
    """Return full details for a single job posting."""
    job = get_job_by_id(conn, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return job


@router.get(
    "/api/resumes/{resume_id}/jobs/{job_id}/evidence",
    response_model=EvidenceMap,
)
def get_evidence_map(
    resume_id: int,
    job_id: int,
    conn: DbConn,
    provider: ProviderDep,
) -> EvidenceMap:
    """Map a job's requirements to exact resume passages (supported / partial / unverified)."""
    resume_data = get_resume_data(conn, resume_id)
    if resume_data is None:
        raise HTTPException(status_code=404, detail=f"Resume {resume_id} not found.")
    job = get_job_by_id(conn, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    raw_text, resume_hash, profile, _, _ = resume_data
    return build_evidence_map(
        conn,
        job=job,
        profile=profile,
        resume_text=raw_text,
        resume_hash=resume_hash,
        provider=provider,
    )


@router.post("/api/resumes/{resume_id}/simulate", response_model=SimulationResult)
def post_simulate(
    resume_id: int,
    payload: SimulationRequest,
    conn: DbConn,
    provider: ProviderDep,
) -> SimulationResult:
    """Simulate adding skills or completing a project without modifying stored resume data."""
    resume_data = get_resume_data(conn, resume_id)
    if resume_data is None:
        raise HTTPException(status_code=404, detail=f"Resume {resume_id} not found.")
    job = get_job_by_id(conn, payload.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {payload.job_id} not found.")

    raw_text, resume_hash, profile, embedding, _ = resume_data
    return simulate_growth(
        conn,
        job=job,
        profile=profile,
        resume_text=raw_text,
        resume_hash=resume_hash,
        request=payload,
        resume_id=resume_id,
        resume_embedding=embedding,
        provider=provider,
    )


@router.post("/api/resumes/{resume_id}/projects/plan", response_model=ProjectPlan)
def post_project_plan(
    resume_id: int,
    conn: DbConn,
    provider: ProviderDep,
    payload: ProjectPlanRequest | None = None,
) -> ProjectPlan:
    """Recommend portfolio projects grounded in unverified skills and requirements."""
    resume_data = get_resume_data(conn, resume_id)
    if resume_data is None:
        raise HTTPException(status_code=404, detail=f"Resume {resume_id} not found.")
    raw_text, resume_hash, profile, _, _ = resume_data

    target_jobs: list[Job]
    if payload is not None and payload.job_id is not None:
        job = get_job_by_id(conn, payload.job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {payload.job_id} not found.")
        target_jobs = [job]
    else:
        target_jobs = [m.job for m in match(conn, resume_id, explain=False)[:5]]

    return build_project_plan(
        conn,
        resume_id=resume_id,
        jobs=target_jobs,
        profile=profile,
        resume_text=raw_text,
        resume_hash=resume_hash,
        provider=provider,
    )


@router.post(
    "/api/resumes/{resume_id}/jobs/{job_id}/interview",
    response_model=InterviewSession,
)
def post_start_interview(
    resume_id: int,
    job_id: int,
    conn: DbConn,
    provider: ProviderDep,
) -> InterviewSession:
    """Generate grounded interview practice questions and persist an InterviewSession."""
    resume_data = get_resume_data(conn, resume_id)
    if resume_data is None:
        raise HTTPException(status_code=404, detail=f"Resume {resume_id} not found.")
    job = get_job_by_id(conn, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    raw_text, resume_hash, profile, _, _ = resume_data
    questions = generate_questions(
        conn,
        job=job,
        profile=profile,
        resume_text=raw_text,
        resume_hash=resume_hash,
        provider=provider,
    )
    return create_interview_session(conn, resume_id, job_id, questions)


@router.post("/api/interview/{session_id}/answer", response_model=AnswerFeedback)
def post_interview_answer(
    session_id: int,
    payload: AnswerRequest,
    conn: DbConn,
    provider: ProviderDep,
) -> AnswerFeedback:
    """Evaluate a candidate's answer for a question in an existing InterviewSession."""
    session = get_interview_session(conn, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Interview session {session_id} not found.")

    question = next((q for q in session.questions if q.id == payload.question_id), None)
    if question is None:
        raise HTTPException(
            status_code=404,
            detail=f"Question {payload.question_id} not found in session {session_id}.",
        )

    feedback = evaluate_answer(question, payload.answer_text, provider=provider)
    append_interview_answer(conn, session_id, feedback)
    return feedback
