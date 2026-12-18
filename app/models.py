"""Core Pydantic models for jobs and matching."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]


class Job(BaseModel):
    """Normalized job posting stored in PostgreSQL."""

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
    """Structured candidate profile extracted from a resume."""

    name: str | None = None
    headline: str = Field(description="One-line summary of the candidate")
    skills: list[str] = Field(default_factory=list)
    years_experience: float = Field(ge=0, le=50, default=0)
    seniority: Seniority = "unknown"
    target_roles: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)


class Preferences(BaseModel):
    """Hard filters and user preferences for job retrieval."""

    resume_id: int | None = None
    remote_only: bool = False
    locations: list[str] = Field(default_factory=list)
    never_keywords: list[str] = Field(default_factory=list)
    never_companies: list[str] = Field(default_factory=list)
    min_seniority: Seniority | None = None
    max_seniority: Seniority | None = None


class Reason(BaseModel):
    """Single grounded reason explaining why a job fits a candidate."""

    claim: str = Field(description="Why this job fits, one sentence")
    evidence: str = Field(description="Exact short quote from the job or resume text")
    source: Literal["job", "resume"]


class Explanation(BaseModel):
    """LLM-generated match explanation (validated, then grounding-checked)."""

    fit_score: int = Field(ge=0, le=100)
    reasons: list[Reason] = Field(default_factory=list, max_length=4)
    missing_skills: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list, max_length=3)
    grounded: bool = True
    fallback: bool = False


class ScoreBreakdown(BaseModel):
    """Component and total hybrid ranking scores."""

    semantic: float
    skills: float
    seniority: float
    recency: float
    total: float


class Match(BaseModel):
    """Ranked job match returned by the matching pipeline."""

    job: Job
    score: ScoreBreakdown
    matched_skills: list[str]
    missing_skills: list[str]
    explanation: Explanation | None = None


class RerankResult(BaseModel):
    """Validated LLM re-ranking output containing ordered job IDs."""

    job_ids: list[int] = Field(default_factory=list)


class PreferenceUpdate(BaseModel):
    """Structured preference changes parsed from natural language."""

    remote_only: bool | None = None
    add_locations: list[str] = Field(default_factory=list)
    add_never_keywords: list[str] = Field(default_factory=list)
    add_never_companies: list[str] = Field(default_factory=list)
    min_seniority: Seniority | None = None
    max_seniority: Seniority | None = None


EvidenceStatus = Literal["supported", "partially_supported", "unverified"]


class RequirementEvidence(BaseModel):
    """Single job requirement linked to an exact resume passage (or marked unverified)."""

    requirement: str
    status: EvidenceStatus
    resume_quote: str | None = None
    job_quote: str | None = None
    skills: list[str] = Field(default_factory=list)
    rationale: str = ""


class EvidenceMap(BaseModel):
    """Structured mapping of job requirements to grounded resume evidence."""

    job_id: int
    resume_hash: str = ""
    requirements: list[RequirementEvidence] = Field(default_factory=list)
    grounded: bool = True
    fallback: bool = False


class SimulationRequest(BaseModel):
    """Input payload for simulating adding skills or completing a project."""

    job_id: int
    added_skills: list[str] = Field(default_factory=list)
    completed_project: str | None = None


class SimulatedRequirementDelta(BaseModel):
    """Requirement status change under simulated skills/projects (kept separate from real)."""

    requirement: str
    before_status: EvidenceStatus
    after_status: EvidenceStatus
    is_simulated: bool = True


class SimulationResult(BaseModel):
    """Estimated score and requirement impact of simulated skills/projects."""

    job_id: int
    before_score: ScoreBreakdown
    after_score: ScoreBreakdown
    score_delta: float
    improved_requirements: list[SimulatedRequirementDelta] = Field(default_factory=list)
    simulated_skills: list[str] = Field(default_factory=list)
    explanation: str = ""
    is_simulated: bool = True


class ProjectPlanRequest(BaseModel):
    """Optional target job_id for generating a personalized project plan."""

    job_id: int | None = None


class PortfolioProject(BaseModel):
    """Recommended portfolio project addressing unverified job requirements."""

    title: str
    summary: str
    target_skills: list[str] = Field(default_factory=list)
    addresses_requirements: list[str] = Field(default_factory=list)
    target_job_ids: list[int] = Field(default_factory=list)
    deliverables: list[str] = Field(default_factory=list)
    estimated_effort: str = "1-2 weeks"
    fallback: bool = False


class ProjectPlan(BaseModel):
    """Personalized portfolio project plan grounded in unverified skills/requirements."""

    resume_id: int
    unverified_skills: list[str] = Field(default_factory=list)
    projects: list[PortfolioProject] = Field(default_factory=list)


InterviewFocus = Literal["evidence_deep_dive", "gap_probe"]


class InterviewQuestion(BaseModel):
    """Practice question grounded in a job requirement and optional verified resume quote."""

    id: str
    question: str
    focus_type: InterviewFocus
    job_requirement: str
    resume_quote: str | None = None
    rubric_points: list[str] = Field(default_factory=list)


class InterviewQuestionSet(BaseModel):
    """Structured LLM output for a set of interview practice questions."""

    questions: list[InterviewQuestion] = Field(default_factory=list)


class AnswerRequest(BaseModel):
    """User answer submission for an interview practice question."""

    question_id: str
    answer_text: str = Field(min_length=1, max_length=5000)


class AnswerFeedback(BaseModel):
    """Structured feedback evaluating a candidate's interview answer."""

    question_id: str
    score: int = Field(ge=0, le=100)
    strengths: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)
    suggested_improvement: str = ""
    fallback: bool = False


class InterviewSession(BaseModel):
    """Persisted interview practice session for a (resume, job) pair."""

    session_id: int
    resume_id: int
    job_id: int
    questions: list[InterviewQuestion] = Field(default_factory=list)
    answers: list[AnswerFeedback] = Field(default_factory=list)
