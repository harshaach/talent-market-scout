"""Application configuration and heuristic threshold settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    @field_validator("gemini_model", mode="before")
    @classmethod
    def _default_if_blank_gemini_model(cls, value: object) -> str:
        text = str(value).strip() if value is not None else ""
        return text or "gemini-3.5-flash-lite"

    # Adzuna API configuration
    adzuna_app_id: str = Field(default="", alias="ADZUNA_APP_ID")
    adzuna_app_key: str = Field(default="", alias="ADZUNA_APP_KEY")
    adzuna_base_url: str = Field(default="https://api.adzuna.com/v1/api/jobs")

    # Search defaults & operational bounds
    default_country_code: str = Field(default="us", alias="DEFAULT_COUNTRY_CODE")
    default_currency: str = Field(default="USD", alias="DEFAULT_CURRENCY")
    default_target_postings: int = Field(default=50, ge=5, le=500, alias="DEFAULT_TARGET_POSTINGS")
    min_postings_threshold: int = Field(default=15, ge=1, le=200, alias="MIN_POSTINGS_THRESHOLD")
    max_search_retries: int = Field(default=2, ge=0, le=5, alias="MAX_SEARCH_RETRIES")
    max_clarification_rounds: int = Field(default=2, ge=1, le=3, alias="MAX_CLARIFICATION_ROUNDS")
    max_brief_validation_retries: int = Field(
        default=2, ge=0, le=5, alias="MAX_BRIEF_VALIDATION_RETRIES"
    )
    batch_size_threshold: int = Field(default=200, ge=20, le=1000, alias="BATCH_SIZE_THRESHOLD")
    batch_chunk_size: int = Field(default=50, ge=10, le=200, alias="BATCH_CHUNK_SIZE")
    request_timeout_seconds: float = Field(
        default=15.0, ge=1.0, le=60.0, alias="REQUEST_TIMEOUT_SECONDS"
    )

    # Configurable heuristic confidence thresholds (NOT statistically validated guarantees)
    confidence_high_min_postings: int = Field(
        default=25, ge=5, alias="CONFIDENCE_HIGH_MIN_POSTINGS"
    )
    confidence_medium_min_postings: int = Field(
        default=10, ge=2, alias="CONFIDENCE_MEDIUM_MIN_POSTINGS"
    )
    confidence_high_min_salary_samples: int = Field(
        default=10, ge=2, alias="CONFIDENCE_HIGH_MIN_SALARY_SAMPLES"
    )
    confidence_medium_min_salary_samples: int = Field(
        default=3, ge=1, alias="CONFIDENCE_MEDIUM_MIN_SALARY_SAMPLES"
    )
    confidence_high_min_salary_coverage: float = Field(
        default=0.35, ge=0.0, le=1.0, alias="CONFIDENCE_HIGH_MIN_SALARY_COVERAGE"
    )
    confidence_high_max_median_age_days: int = Field(
        default=21, ge=1, alias="CONFIDENCE_HIGH_MAX_MEDIAN_AGE_DAYS"
    )

    # Persistent run-history DB (separate from LangGraph MemorySaver)
    run_history_db_path: str = Field(
        default="data/run_history.db", alias="RUN_HISTORY_DB_PATH"
    )

    def has_adzuna_credentials(self) -> bool:
        """Return True when both Adzuna credentials are configured and non-placeholder."""
        return bool(
            self.adzuna_app_id.strip()
            and self.adzuna_app_key.strip()
            and "your_adzuna" not in self.adzuna_app_id.lower()
        )

    def has_gemini_credentials(self) -> bool:
        """Return True when Gemini API key is configured and non-placeholder."""
        return bool(
            self.gemini_api_key.strip()
            and "your_gemini" not in self.gemini_api_key.lower()
        )


ConfidenceLevelLiteral = Literal["HIGH", "MEDIUM", "LOW"]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
