"""Deterministic MockProvider for tests and offline/no-key mode."""

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel


class MockProvider:
    """In-memory mock LLMProvider returning canned or scripted JSON responses."""

    def __init__(self, responses: Sequence[dict[str, Any] | Exception] | None = None) -> None:
        self._responses = list(responses) if responses is not None else None
        self.calls: int = 0
        self.prompts: list[str] = []

    def generate_json(
        self,
        prompt: str,
        schema: type[BaseModel],
        timeout: float,
    ) -> dict[str, Any]:
        """Return the next scripted response/exception or a default valid payload."""
        self.calls += 1
        self.prompts.append(prompt)

        if self._responses is not None:
            if not self._responses:
                raise RuntimeError("MockProvider exhausted scripted responses")
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        if schema.__name__ == "ResumeProfile":
            return {
                "name": "Candidate",
                "headline": "Software Engineer",
                "skills": ["python", "postgresql", "fastapi"],
                "years_experience": 2.0,
                "seniority": "mid",
                "target_roles": ["Backend Engineer"],
                "locations": ["Worldwide"],
                "education": [],
            }
        if schema.__name__ == "RerankResult":
            return {"job_ids": []}
        if schema.__name__ == "Explanation":
            return {
                "fit_score": 75,
                "reasons": [],
                "missing_skills": [],
                "concerns": [],
            }
        if schema.__name__ == "PreferenceUpdate":
            return {
                "remote_only": True,
                "add_locations": [],
                "add_never_keywords": ["sales"],
                "add_never_companies": [],
                "min_seniority": "junior",
                "max_seniority": None,
            }
        if schema.__name__ == "EvidenceMap":
            return {
                "job_id": 1,
                "resume_hash": "",
                "requirements": [],
            }
        if schema.__name__ == "ProjectPlan":
            return {
                "resume_id": 1,
                "unverified_skills": [],
                "projects": [],
            }
        if schema.__name__ == "InterviewQuestionSet":
            return {"questions": []}
        if schema.__name__ == "AnswerFeedback":
            return {
                "question_id": "q1",
                "score": 78,
                "strengths": ["Clear structure and relevant technical detail."],
                "missing_points": [],
                "suggested_improvement": "Add a concrete metric or latency/scale outcome.",
            }
        return {}
