"""Tests for configuration settings and Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.config.settings import Settings
from app.schemas.job import JobPosting
from app.schemas.report import (
    HiringOutlook,
    InsightItem,
    Recommendations,
    RunNotes,
    TalentMarketBrief,
)
from app.schemas.request import ClarificationDecision, HiringRequest


def test_hiring_request_strips_and_validates() -> None:
    req = HiringRequest(role="  Data Analyst  ", location="  Bangalore ", seniority="  ")
    assert req.role == "Data Analyst"
    assert req.location == "Bangalore"
    assert req.seniority is None

    with pytest.raises(ValidationError):
        HiringRequest(role="   ", location="Bangalore")


def test_clarification_decision_limits_questions_to_three() -> None:
    decision = ClarificationDecision(
        is_clear=False,
        questions=["Q1?", "Q2?", "Q3?", "Q4?"],
    )
    assert len(decision.questions) == 3


def test_job_posting_defaults_unknown_salary_period() -> None:
    posting = JobPosting(source_id="123", title="Data Analyst")
    assert posting.salary_period == "unknown"
    assert posting.salary_period_source == "unavailable"


def test_talent_market_brief_enforces_valid_enums() -> None:
    brief = TalentMarketBrief(
        summary="Demand for Data Analysts in Bangalore shows steady hiring across fintech and SaaS.",
        insights=[
            InsightItem(
                finding="SQL appears in 80% of sampled postings.",
                confidence="HIGH",
                supporting_postings_count=20,
                evidence_refs=["https://example.com/job/1"],
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst (SQL & BI)",
            top_skills_to_emphasize=["SQL", "Python", "Tableau"],
        ),
        hiring_outlook=HiringOutlook(
            classification="Competitive",
            reason="Multiple employers are competing for mid-level analytics skills.",
        ),
        run_notes=RunNotes(postings_analysed=25, search_retries=0),
    )
    assert brief.hiring_outlook.classification == "Competitive"
    assert "does not directly measure candidate supply" in brief.hiring_outlook.supply_limitation_note

    with pytest.raises(ValidationError):
        HiringOutlook(classification="Impossible", reason="Invalid classification.")


def test_settings_credential_detection_ignores_placeholders() -> None:
    cfg = Settings(
        GEMINI_API_KEY="your_gemini_api_key_here",
        ADZUNA_APP_ID="your_adzuna_app_id_here",
        ADZUNA_APP_KEY="",
    )
    assert not cfg.has_gemini_credentials()
    assert not cfg.has_adzuna_credentials()
    assert cfg.confidence_high_min_postings == 25


def test_settings_gemini_model_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    default_cfg = Settings(_env_file=None)
    assert default_cfg.gemini_model == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    override_cfg = Settings(_env_file=None)
    assert override_cfg.gemini_model == "gemini-2.5-pro"
