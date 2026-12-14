"""Normalized job posting and search response schemas."""

from typing import Any, Literal

from pydantic import BaseModel, Field

SalaryPeriod = Literal["annual", "monthly", "hourly", "unknown"]


class JobPosting(BaseModel):
    """Normalized representation of a job posting from any JobsProvider."""

    source_id: str = Field(..., min_length=1)
    source_provider: str = Field(default="adzuna")
    title: str = Field(..., min_length=1)
    company: str = Field(default="Unknown Employer")
    location: str = Field(default="Unknown Location")
    country_code: str = Field(default="us")
    description: str = Field(default="")
    created_at: str | None = Field(default=None)
    url: str = Field(default="")
    salary_min: float | None = Field(default=None, ge=0)
    salary_max: float | None = Field(default=None, ge=0)
    salary_currency: str | None = Field(default=None)
    salary_period: SalaryPeriod = Field(default="unknown")
    salary_period_source: str = Field(default="unavailable")
    salary_is_predicted: bool | None = Field(default=None)
    work_mode_detected: str | None = Field(default=None)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class JobSearchResult(BaseModel):
    """Normalized provider response returned by the job-search tool."""

    query_what: str
    query_where: str
    country_code: str
    total_available_count: int | None = Field(default=None, ge=0)
    fetched_count: int = Field(default=0, ge=0)
    postings: list[JobPosting] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = Field(default=None)
