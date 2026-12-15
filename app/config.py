"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://matcher:matcher@localhost:5433/matcher"
    gemini_api_key: str = ""
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_timeout_seconds: int = 20
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    remotive_limit: int = 300
    retrieve_k: int = 200
    explain_top_n: int = 5
    w_semantic: float = 0.55
    w_skills: float = 0.25
    w_seniority: float = 0.10
    w_recency: float = 0.10

    @property
    def has_llm_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
