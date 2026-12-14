"""LangGraph state definitions for the Talent Market Scout Agent."""

import operator
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    """Typed graph state shared across LangGraph nodes.

    Only graph-execution state belongs here; permanent business run history
    is persisted separately in SQLite outside the checkpointer.
    """

    # Original and normalized hiring request parameters
    raw_request: dict[str, Any]
    role: str
    location: str
    country_code: str
    country_explicit: bool
    seniority: str | None
    work_mode: str | None
    employment_type: str | None
    currency: str | None
    currency_explicit: bool
    date_range: int | None
    target_posting_count: int

    # Human-in-the-loop clarification state
    request_is_clear: bool
    ambiguity_reasons: list[str]
    clarification_questions: list[str]
    clarification_questions_history: Annotated[list[str], operator.add]
    clarification_answers: list[str]
    latest_clarification_answers: list[str]
    clarification_rounds: int
    assumptions: Annotated[list[str], operator.add]

    # Search planning, retrieval, and deduplication
    search_plan: dict[str, Any]
    search_queries: list[dict[str, Any]]
    executed_queries: Annotated[list[dict[str, Any]], operator.add]
    search_attempts: Annotated[list[dict[str, Any]], operator.add]
    last_fetch_raw_count: int
    last_fetch_queries: list[dict[str, Any]]
    raw_job_postings: Annotated[list[dict[str, Any]], operator.add]
    deduplicated_postings: list[dict[str, Any]]
    posting_count: int
    search_retry_count: int
    min_posting_threshold: int
    insufficient_data_reason: str | None
    search_fatal_error: bool

    # Parallel batch analysis (>200 postings via Send API)
    batch_results: Annotated[list[dict[str, Any]], operator.add]

    # Deterministic market analysis outputs
    market_analysis: dict[str, Any]
    compensation_analysis: dict[str, Any]
    skills_analysis: dict[str, Any]
    confidence_assessment: dict[str, Any]
    hiring_outlook_decision: dict[str, Any]

    # Structured Pydantic brief & bounded validation loop
    structured_brief: dict[str, Any] | None
    markdown_brief: str | None
    brief_generation_mode: str | None
    brief_candidate_raw: Any
    brief_candidate_error: str | None
    brief_last_invalid_output: str | None
    brief_validation_attempts: int
    brief_validation_error: str | None

    # Audit trail & resilience logs
    errors: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    run_notes: Annotated[list[str], operator.add]


class BatchWorkerState(TypedDict):
    """Payload dispatched via LangGraph Send() to analyse_batch_worker."""

    batch_index: int
    total_batches: int
    postings: list[dict[str, Any]]
    target_currency: str | None
