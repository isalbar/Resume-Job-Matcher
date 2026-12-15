"""LLM provider protocol and validated structured-output helper."""

import logging
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMProvider(Protocol):
    """Minimal interface every LLM backend (Gemini or Mock) must implement."""

    def generate_json(
        self,
        prompt: str,
        schema: type[BaseModel],
        timeout: float,
    ) -> dict[str, Any]:
        """Generate a JSON dictionary conforming to `schema` within `timeout` seconds."""
        ...


def generate_structured(
    provider: LLMProvider,
    prompt: str,
    schema: type[T],
    retries: int = 1,
    timeout: float | None = None,
) -> T | None:
    """Call `provider`, validate with `schema`, retry once on ValidationError, else None."""
    effective_timeout = (
        float(get_settings().llm_timeout_seconds) if timeout is None else float(timeout)
    )
    current_prompt = prompt

    for attempt in range(retries + 1):
        try:
            raw = provider.generate_json(current_prompt, schema, effective_timeout)
            result = schema.model_validate(raw)
            logger.info(
                "LLM structured output succeeded for %s (attempt %d)",
                schema.__name__,
                attempt + 1,
            )
            return result
        except ValidationError as exc:
            logger.warning(
                "LLM validation failed for %s (attempt %d/%d): %s",
                schema.__name__,
                attempt + 1,
                retries + 1,
                exc,
            )
            if attempt < retries:
                current_prompt = (
                    f"{prompt}\n\n"
                    f"Your previous output failed validation: {exc}\n"
                    "Return only valid JSON."
                )
            else:
                return None
        except Exception as exc:
            logger.warning(
                "LLM call failed for %s (attempt %d/%d): %s",
                schema.__name__,
                attempt + 1,
                retries + 1,
                exc,
            )
            return None

    return None
