"""Request, clarification, and search planning schemas."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

WorkMode = Literal["remote", "hybrid", "onsite", "any"]
EmploymentType = Literal["full_time", "part_time", "contract", "permanent"]


class HiringRequest(BaseModel):
    """Validated user hiring request entering the agent."""

    role: str = Field(..., min_length=1, max_length=200)
    location: str = Field(..., min_length=1, max_length=200)
    country_code: str | None = Field(default=None, max_length=5)
    seniority: str | None = Field(default=None, max_length=100)
    work_mode: WorkMode | None = Field(default=None)
    employment_type: EmploymentType | None = Field(default=None)
    currency: str | None = Field(default=None, max_length=10)
    date_range_days: int | None = Field(default=30, ge=1, le=365)
    target_posting_count: int = Field(default=50, ge=5, le=500)

    @field_validator("role", "location")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace.")
        return cleaned

    @field_validator("seniority", "currency", "country_code")
    @classmethod
    def _strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ClarificationDecision(BaseModel):
    """Structured clarity check result from validate_request."""

    is_clear: bool
    ambiguity_reasons: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list, max_length=3)
    inferred_country_code: str = Field(default="us", min_length=2, max_length=5)
    inferred_currency: str = Field(default="USD", min_length=3, max_length=5)
    resolved_role: str | None = None
    resolved_location: str | None = None
    resolved_seniority: str | None = None

    @field_validator("questions", mode="before")
    @classmethod
    def _limit_questions(cls, questions: list[str] | None) -> list[str]:
        if not questions:
            return []
        cleaned = [str(q).strip() for q in questions if q and str(q).strip()]
        return cleaned[:3]


class SearchQuerySpec(BaseModel):
    """Single parameterized query targeted at a JobsProvider."""

    what: str = Field(..., min_length=1)
    where: str = Field(..., min_length=1)
    country: str = Field(default="us", min_length=2, max_length=5)
    max_days_old: int | None = Field(default=30, ge=1, le=365)
    employment_type: EmploymentType | None = Field(default=None)
    results_per_page: int = Field(default=50, ge=1, le=50)
    max_pages: int = Field(default=2, ge=1, le=10)
    strategy_label: str = Field(default="primary")
    filter_changes: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    """Structured search plan supporting primary search and up to two broadening retries."""

    primary_queries: list[SearchQuerySpec] = Field(..., min_length=1)
    retry_1_queries: list[SearchQuerySpec] = Field(default_factory=list)
    retry_2_queries: list[SearchQuerySpec] = Field(default_factory=list)
    min_posting_threshold: int = Field(default=15, ge=1, le=200)
    notes: list[str] = Field(default_factory=list)
