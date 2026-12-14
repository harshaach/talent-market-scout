"""Conditional edge routing functions for the Talent Market Scout StateGraph."""

from typing import Literal

from langgraph.constants import END
from langgraph.types import Send

from app.config.settings import Settings, get_settings
from app.graph.state import ScoutState


def route_after_validate(
    state: ScoutState,
    settings: Settings | None = None,
) -> Literal["clarify_request", "plan_search"]:
    """Route to clarification pause or search planning based on request clarity."""
    cfg = settings or get_settings()
    if state.get("request_is_clear", False):
        return "plan_search"

    rounds = state.get("clarification_rounds", 0)
    if rounds >= cfg.max_clarification_rounds:
        return "plan_search"

    return "clarify_request"


def route_after_deduplication(
    state: ScoutState,
    settings: Settings | None = None,
) -> str | list[Send]:
    """Decide whether to broaden search (max 2 retries), batch-analyse (>200), or analyse directly."""
    cfg = settings or get_settings()
    posting_count = state.get("posting_count", 0)
    min_threshold = state.get("min_posting_threshold", cfg.min_postings_threshold)
    retry_count = state.get("search_retry_count", 0)
    fatal_error = state.get("search_fatal_error", False)

    if not fatal_error and posting_count < min_threshold and retry_count < cfg.max_search_retries:
        return "broaden_search"

    if posting_count > cfg.batch_size_threshold:
        postings = state.get("deduplicated_postings", [])
        chunk_size = cfg.batch_chunk_size
        chunks = [postings[i : i + chunk_size] for i in range(0, len(postings), chunk_size)]
        total_batches = len(chunks)
        target_currency = state.get("currency")
        return [
            Send(
                "analyse_batch_worker",
                {
                    "batch_index": idx,
                    "total_batches": total_batches,
                    "postings": chunk,
                    "target_currency": target_currency,
                },
            )
            for idx, chunk in enumerate(chunks)
        ]

    return "analyse_market"


def route_after_validate_brief(
    state: ScoutState,
    settings: Settings | None = None,
) -> str:
    """Retry brief generation on Pydantic validation failure up to configured bound."""
    cfg = settings or get_settings()
    validation_error = state.get("brief_validation_error")
    attempts = state.get("brief_validation_attempts", 0)

    if validation_error and attempts < cfg.max_brief_validation_retries:
        return "generate_brief"

    return END
