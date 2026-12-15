"""Google Gemini LLMProvider implementation using google-genai."""

import json
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import get_settings


class GeminiProvider:
    """Calls Google Gemini with structured JSON schema output."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        settings = get_settings()
        self._api_key = api_key if api_key is not None else settings.gemini_api_key
        self._model = model or settings.llm_model
        if not self._api_key.strip():
            raise ValueError("GEMINI_API_KEY is empty; cannot initialize GeminiProvider.")

    def generate_json(
        self,
        prompt: str,
        schema: type[BaseModel],
        timeout: float,
    ) -> dict[str, Any]:
        """Generate structured JSON from Gemini matching `schema`."""
        timeout_ms = max(1000, int(timeout * 1000))
        client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.2,
        )
        response = client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=config,
        )
        text = response.text or "{}"
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from Gemini, got {type(parsed).__name__}")
        return parsed
