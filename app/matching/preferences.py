"""Natural-language preference parsing and merging."""

from app.llm.base import LLMProvider, generate_structured
from app.llm.prompts import PREFERENCE_UPDATE_V1
from app.models import Preferences, PreferenceUpdate


def _merge_unique_ci(existing: list[str], additions: list[str]) -> list[str]:
    """Append additions that are not already present (case-insensitive)."""
    merged = list(existing)
    seen = {item.strip().lower() for item in existing if item.strip()}
    for item in additions:
        cleaned = item.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            merged.append(cleaned)
    return merged


def parse_preference_update(
    text: str,
    provider: LLMProvider | None,
) -> PreferenceUpdate | None:
    """Parse a natural-language preference note using `provider`, or None on failure."""
    cleaned = text.strip()
    if not cleaned or provider is None:
        return None
    prompt = PREFERENCE_UPDATE_V1.format(note=cleaned[:1000])
    return generate_structured(provider, prompt, PreferenceUpdate, retries=1)


def merge_preferences(current: Preferences, update: PreferenceUpdate) -> Preferences:
    """Merge a PreferenceUpdate into existing Preferences without duplicates."""
    return Preferences(
        resume_id=current.resume_id,
        remote_only=update.remote_only if update.remote_only is not None else current.remote_only,
        locations=_merge_unique_ci(current.locations, update.add_locations),
        never_keywords=_merge_unique_ci(current.never_keywords, update.add_never_keywords),
        never_companies=_merge_unique_ci(current.never_companies, update.add_never_companies),
        min_seniority=(
            update.min_seniority if update.min_seniority is not None else current.min_seniority
        ),
        max_seniority=(
            update.max_seniority if update.max_seniority is not None else current.max_seniority
        ),
    )
