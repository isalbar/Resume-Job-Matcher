"""Personalized portfolio project planner grounded in unverified job requirements."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.config import Settings, get_settings
from app.llm.base import LLMProvider, generate_structured
from app.llm.gemini import GeminiProvider
from app.llm.prompts import PROJECT_PLAN_V1
from app.matching.evidence import build_evidence_map
from app.models import Job, PortfolioProject, ProjectPlan, ResumeProfile
from app.nlp.skills import skill_overlap
from app.resume.profile import normalize_profile_skills

if TYPE_CHECKING:
    import psycopg

_DOMAIN_TEMPLATES: list[tuple[str, frozenset[str], str, list[str], str]] = [
    (
        "Containerized Cloud Deployment Pipeline",
        frozenset(
            {"docker", "kubernetes", "aws", "gcp", "azure", "terraform", "helm", "github actions"}
        ),
        "Build, containerize, and deploy a production-ready service with automated CI/CD and "
        "infrastructure-as-code.",
        [
            "Multi-stage Dockerfile and docker-compose local stack",
            "Terraform / Kubernetes deployment manifests with healthchecks",
            "Automated CI workflow running lint, tests, and container build",
        ],
        "1-2 weeks",
    ),
    (
        "End-to-End Analytics & SQL Warehouse Project",
        frozenset({"sql", "postgresql", "dbt", "snowflake", "bigquery", "power bi", "tableau"}),
        "Design a clean star-schema warehouse pipeline with automated data quality tests and an "
        "interactive KPI dashboard.",
        [
            "Normalized SQL schema + transformation models with data tests",
            "Reproducible seed dataset and query performance benchmarks",
            "Interactive dashboard or exported analytical report",
        ],
        "1-2 weeks",
    ),
    (
        "Grounded RAG & Evaluation Microservice",
        frozenset(
            {
                "pytorch",
                "scikit-learn",
                "hugging face",
                "sentence-transformers",
                "pgvector",
                "rag",
                "llm",
                "nlp",
            }
        ),
        "Build a retrieval-augmented service with vector search, structured JSON validation, and "
        "offline ranking/grounding metrics.",
        [
            "Vector ingestion & hybrid retrieval script",
            "Pydantic-validated structured output + grounding check",
            "Evaluation script reporting precision/recall/latency",
        ],
        "2 weeks",
    ),
    (
        "Full-Stack API & Typed Frontend Feature",
        frozenset(
            {
                "react",
                "typescript",
                "next.js",
                "vue.js",
                "fastapi",
                "django",
                "node.js",
                "graphql",
                "redis",
                "playwright",
            }
        ),
        "Ship an authenticated or stateful web feature with a typed REST/GraphQL backend, caching, "
        "and automated end-to-end tests.",
        [
            "Backend API endpoints with Pydantic/schema validation",
            "Responsive frontend UI with loading and error states",
            "Automated unit and integration test suite",
        ],
        "1-2 weeks",
    ),
]


def _collect_gaps(
    conn: psycopg.Connection | None,
    jobs: Sequence[Job],
    profile: ResumeProfile,
    resume_text: str,
    resume_hash: str,
    provider: LLMProvider | None,
    cfg: Settings,
) -> tuple[list[str], list[tuple[int, str, list[str]]]]:
    """Collect deduplicated unverified skills and (job_id, requirement, skills) tuples."""
    unverified_skills: list[str] = []
    seen_skills: set[str] = set()
    gap_reqs: list[tuple[int, str, list[str]]] = []

    for job in jobs:
        jid = job.id or 0
        ev_map = build_evidence_map(
            conn,
            job=job,
            profile=profile,
            resume_text=resume_text,
            resume_hash=resume_hash,
            provider=provider,
            settings=cfg,
        )
        for req in ev_map.requirements:
            if req.status == "unverified":
                gap_reqs.append((jid, req.requirement, list(req.skills)))
                for sk in req.skills:
                    sk_norm = sk.strip().lower()
                    if sk_norm and sk_norm not in seen_skills:
                        seen_skills.add(sk_norm)
                        unverified_skills.append(sk_norm)

        _, _, missing = skill_overlap(profile.skills, job.skills)
        for sk in missing:
            if sk not in seen_skills:
                seen_skills.add(sk)
                unverified_skills.append(sk)
                gap_reqs.append((jid, f"Experience with {sk}", [sk]))

    return unverified_skills, gap_reqs


def _fallback_projects(
    unverified_skills: list[str],
    gap_reqs: list[tuple[int, str, list[str]]],
) -> list[PortfolioProject]:
    """Generate practical portfolio projects deterministically from unverified skills."""
    if not unverified_skills:
        return []

    remaining = list(unverified_skills)
    projects: list[PortfolioProject] = []

    for title, domain_skills, summary, deliverables, effort in _DOMAIN_TEMPLATES:
        matched = [s for s in remaining if s in domain_skills]
        if not matched:
            continue
        remaining = [s for s in remaining if s not in matched]
        matched_set = set(matched)
        reqs = list(
            dict.fromkeys(
                req_text
                for _, req_text, req_skills in gap_reqs
                if set(req_skills) & matched_set
            )
        )
        if not reqs:
            reqs = [f"Experience with {s}" for s in matched[:3]]
        job_ids = list(
            dict.fromkeys(
                jid
                for jid, _, req_skills in gap_reqs
                if jid and (set(req_skills) & matched_set)
            )
        )
        projects.append(
            PortfolioProject(
                title=f"{title} ({', '.join(matched[:3])})",
                summary=summary,
                target_skills=matched[:5],
                addresses_requirements=reqs[:5],
                target_job_ids=job_ids,
                deliverables=deliverables,
                estimated_effort=effort,
                fallback=True,
            )
        )

    if remaining and len(projects) < 3:
        rem_slice = remaining[:4]
        rem_set = set(rem_slice)
        reqs = list(
            dict.fromkeys(
                req_text for _, req_text, req_skills in gap_reqs if set(req_skills) & rem_set
            )
        ) or [f"Experience with {s}" for s in rem_slice]
        job_ids = list(
            dict.fromkeys(
                jid for jid, _, req_skills in gap_reqs if jid and (set(req_skills) & rem_set)
            )
        )
        projects.append(
            PortfolioProject(
                title=f"Applied {', '.join(rem_slice[:2]).title()} Capstone",
                summary=(
                    f"Build a focused, documented repository demonstrating {', '.join(rem_slice)} "
                    "with automated tests and a clear README."
                ),
                target_skills=rem_slice,
                addresses_requirements=reqs[:5],
                target_job_ids=job_ids,
                deliverables=[
                    "Working implementation with clean CLI or API interface",
                    "Automated pytest/unit test suite",
                    "Architecture README with setup and benchmarks",
                ],
                estimated_effort="1 week",
                fallback=True,
            )
        )

    return projects[:3]


def build_project_plan(
    conn: psycopg.Connection | None,
    resume_id: int,
    jobs: Sequence[Job],
    profile: ResumeProfile,
    resume_text: str,
    resume_hash: str,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> ProjectPlan:
    """Recommend portfolio projects targeting the candidate's unverified requirements."""
    cfg = settings or get_settings()
    active_provider = provider
    if active_provider is None and cfg.has_llm_key and cfg.llm_provider == "gemini":
        active_provider = GeminiProvider()

    unverified_skills, gap_reqs = _collect_gaps(
        conn, jobs, profile, resume_text, resume_hash, active_provider, cfg
    )
    if not unverified_skills:
        return ProjectPlan(resume_id=resume_id, unverified_skills=[], projects=[])

    if active_provider is not None:
        req_lines = [
            f"- [job_id={jid}] {req_text}" for jid, req_text, _ in gap_reqs[:15]
        ]
        prompt = PROJECT_PLAN_V1.format(
            resume_id=resume_id,
            headline=profile.headline,
            existing_skills=", ".join(profile.skills) or "none",
            unverified_skills=", ".join(unverified_skills[:12]),
            requirements_block="\n".join(req_lines),
        )
        raw = generate_structured(
            active_provider,
            prompt,
            ProjectPlan,
            retries=1,
            timeout=float(cfg.llm_timeout_seconds),
        )
        if raw is not None and raw.projects:
            valid_job_ids = {j.id for j in jobs if j.id is not None}
            cleaned_projects: list[PortfolioProject] = []
            for proj in raw.projects[:3]:
                canon_skills, _ = normalize_profile_skills(proj.target_skills)
                target_skills = canon_skills or unverified_skills[:3]
                jids = [jid for jid in proj.target_job_ids if jid in valid_job_ids]
                if not jids:
                    jids = sorted(valid_job_ids)
                reqs = proj.addresses_requirements or [r for _, r, _ in gap_reqs[:3]]
                cleaned_projects.append(
                    proj.model_copy(
                        update={
                            "target_skills": target_skills,
                            "target_job_ids": jids,
                            "addresses_requirements": reqs,
                            "fallback": False,
                        }
                    )
                )
            return ProjectPlan(
                resume_id=resume_id,
                unverified_skills=unverified_skills,
                projects=cleaned_projects,
            )

    return ProjectPlan(
        resume_id=resume_id,
        unverified_skills=unverified_skills,
        projects=_fallback_projects(unverified_skills, gap_reqs),
    )
