"""Versioned prompt templates for LLM structured outputs."""

RESUME_PROFILE_VERSION = "v1"

RESUME_PROFILE_V1 = """You are extracting a structured candidate profile from a resume.

Rules:
- Extract ONLY facts explicitly stated in the resume text below.
- NEVER invent skills, degrees, roles, or years of experience.
- Use canonical lowercase skill names when obvious (e.g., "python", "postgresql", "react").
- Return valid JSON matching the requested schema and nothing else.

Resume text:
\"\"\"
{resume_text}
\"\"\"
"""

RERANK_VERSION = "v1"

RERANK_V1 = """You are re-ranking candidate jobs for a software/tech candidate.

Candidate profile:
- Headline: {headline}
- Seniority: {seniority}
- Skills: {skills}
- Target roles: {target_roles}

Candidate jobs (rank from best fit to worst fit):
{jobs_block}

Return JSON with a single key "job_ids" containing all job IDs ordered from best fit to worst fit.
"""

EXPLAIN_MATCH_VERSION = "v1"

EXPLAIN_MATCH_V1 = """You are explaining why a job posting matches a candidate's resume.

Strict rules:
- Every reason MUST include an exact short quote (<= 20 words) copied verbatim from either the job
  text or the resume text as "evidence", with "source" set to "job" or "resume".
- Do NOT invent requirements, skills, or facts not present in the texts.
- Include "missing_skills" ONLY from requirements explicitly stated in the job text that are
  absent from the resume.
- Return valid JSON matching the Explanation schema (fit_score 0-100, up to 4 reasons,
  missing_skills, up to 3 concerns).

Candidate profile:
- Headline: {headline}
- Seniority: {seniority}
- Skills: {skills}

Resume text:
\"\"\"
{resume_text}
\"\"\"

Job posting ({title} at {company}):
\"\"\"
{job_text}
\"\"\"
"""

PREFERENCE_UPDATE_VERSION = "v1"

PREFERENCE_UPDATE_V1 = """Convert the user's job-search preference note into structured JSON.

Rules:
- Only set fields explicitly requested in the note; leave unmentioned fields null or empty [].
- Valid seniority values: "intern", "junior", "mid", "senior", "lead".
- Return valid JSON matching PreferenceUpdate and nothing else.

User note:
\"\"\"
{note}
\"\"\"
"""

EVIDENCE_MAP_VERSION = "v1"

EVIDENCE_MAP_V1 = """You are mapping a job posting's key requirements to exact passages in a
candidate's resume.

Strict rules:
- Extract 4 to 8 concrete requirements from the job posting.
- For each requirement, classify status as:
  - "supported": clearly backed by an exact quote from the resume.
  - "partially_supported": related or partial evidence exists in an exact resume quote.
  - "unverified": no supporting evidence exists in the resume (set resume_quote to null).
- Every non-null resume_quote MUST be an exact short quote (<= 25 words) copied verbatim from
  the resume text.
- Every non-null job_quote MUST be an exact short quote (<= 25 words) copied verbatim from
  the job text.
- Return valid JSON matching EvidenceMap (job_id={job_id}, resume_hash="{resume_hash}").

Resume text:
\"\"\"
{resume_text}
\"\"\"

Job posting ({title} at {company}):
\"\"\"
{job_text}
\"\"\"
"""

PROJECT_PLAN_VERSION = "v1"

PROJECT_PLAN_V1 = """You are a career coach recommending 2 to 3 practical portfolio projects.

Strict rules:
- Focus ONLY on the candidate's unverified skills and requirements listed below.
- Each project MUST include: title, summary, target_skills (canonical lowercase),
  addresses_requirements (exact requirement strings from the list), target_job_ids,
  deliverables (3-4 concrete artifacts), and estimated_effort (e.g. "1-2 weeks").
- Return valid JSON matching ProjectPlan (resume_id={resume_id}).

Candidate headline: {headline}
Existing skills: {existing_skills}
Unverified skills: {unverified_skills}
Unverified requirements:
{requirements_block}
"""

INTERVIEW_COACH_VERSION = "v1"

INTERVIEW_QUESTIONS_V1 = """You are an interview coach creating 4 targeted practice questions.

Strict rules:
- Use "evidence_deep_dive" for supported requirements and include an exact short quote
  from the resume as "resume_quote".
- Use "gap_probe" for unverified requirements and set "resume_quote" to null.
- Never invent experience not present in the resume.
- Include 2-3 concise rubric_points per question.
- Return valid JSON matching InterviewQuestionSet.

Job: {title} at {company}
Evidence map summary:
{evidence_block}

Resume text:
\"\"\"
{resume_text}
\"\"\"
"""

INTERVIEW_FEEDBACK_V1 = """You are an interview coach evaluating a candidate's practice answer.

Question: {question}
Focus type: {focus_type}
Job requirement: {job_requirement}
Rubric points: {rubric_points}

Candidate answer:
\"\"\"
{answer_text}
\"\"\"

Return valid JSON matching AnswerFeedback (question_id="{question_id}", score 0-100,
strengths, missing_points, suggested_improvement).
"""
