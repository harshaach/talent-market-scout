"""Structured Pydantic output schemas for the final Talent Market Brief."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ConfidenceTag = Literal["HIGH", "MEDIUM", "LOW"]
AdvertisedDemandSignalLabel = Literal[
    "Low Advertised Demand",
    "Moderate Advertised Demand",
    "High Advertised Demand",
    "Insufficient Data / Cannot Determine",
]
HiringOutlookLabel = Literal[
    "Favourable",
    "Competitive",
    "High Advertised Demand",
    "Insufficient Data / Cannot Determine",
]


class InsightItem(BaseModel):
    """Single evidence-backed market insight."""

    finding: str = Field(..., min_length=5)
    confidence: ConfidenceTag
    supporting_postings_count: int = Field(..., ge=0)
    evidence_refs: list[str] = Field(default_factory=list)


class Recommendations(BaseModel):
    """Actionable hiring recommendations grounded in retrieved postings."""

    suggested_job_title: str = Field(..., min_length=2)
    suggested_salary_band: str = Field(default="Unavailable — insufficient disclosed salary data.")
    top_skills_to_emphasize: list[str] = Field(default_factory=list)
    rationale: str = Field(default="")


class HiringOutlook(BaseModel):
    """Evidence-based advertised demand signal & hiring outlook with demand-only limitation."""

    classification: HiringOutlookLabel
    advertised_demand_signal: AdvertisedDemandSignalLabel | None = Field(default=None)
    reason: str = Field(..., min_length=5)
    evidence_basis: list[str] = Field(default_factory=list)
    supply_limitation_note: str = Field(
        default=(
            "Job-posting data reflects advertised employer demand only; "
            "it does not directly measure candidate supply, applicant competition, or talent scarcity."
        )
    )


class RunNotes(BaseModel):
    """Audit trail of the agent execution."""

    original_request: dict[str, Any] = Field(default_factory=dict)
    questions_asked: list[str] = Field(default_factory=list)
    answers_received: list[str] = Field(default_factory=list)
    postings_analysed: int = Field(default=0, ge=0)
    search_retries: int = Field(default=0, ge=0)
    search_attempt_details: list[dict[str, Any]] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)
    warnings_or_failures: list[str] = Field(default_factory=list)


class TalentMarketBrief(BaseModel):
    """Mandatory structured output model for the final report."""

    summary: str = Field(..., min_length=20)
    insights: list[InsightItem] = Field(..., min_length=1)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes

    @field_validator("summary")
    @classmethod
    def _clean_summary(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 20:
            raise ValueError("Summary must be a substantive 2-3 sentence market overview.")
        return cleaned
