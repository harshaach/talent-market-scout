"""Foundation tests for ScoutState, conditional routing, and StateGraph compilation."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END
from langgraph.types import Send

from app.config.settings import Settings
from app.graph.builder import build_scout_graph
from app.graph.routing import (
    route_after_deduplication,
    route_after_validate,
    route_after_validate_brief,
)


def test_route_after_validate_behavior() -> None:
    cfg = Settings(max_clarification_rounds=2)
    assert route_after_validate({"request_is_clear": True}, cfg) == "plan_search"
    assert (
        route_after_validate({"request_is_clear": False, "clarification_rounds": 0}, cfg)
        == "clarify_request"
    )
    assert (
        route_after_validate({"request_is_clear": False, "clarification_rounds": 2}, cfg)
        == "plan_search"
    )


def test_route_after_deduplication_retry_and_batch_send() -> None:
    cfg = Settings(min_postings_threshold=15, max_search_retries=2, batch_size_threshold=200, batch_chunk_size=50)

    # Insufficient postings with retries remaining -> broaden_search
    assert (
        route_after_deduplication({"posting_count": 5, "search_retry_count": 0}, cfg)
        == "broaden_search"
    )
    assert (
        route_after_deduplication({"posting_count": 5, "search_retry_count": 1}, cfg)
        == "broaden_search"
    )

    # At max retries (2), proceed to analyse_market even if count < threshold
    assert (
        route_after_deduplication({"posting_count": 5, "search_retry_count": 2}, cfg)
        == "analyse_market"
    )

    # Fatal search error -> do not waste retries
    assert (
        route_after_deduplication(
            {"posting_count": 0, "search_retry_count": 0, "search_fatal_error": True}, cfg
        )
        == "analyse_market"
    )

    # >200 postings -> LangGraph Send fan-out with disjoint slices
    postings = [{"source_id": f"id-{i}", "title": "Data Analyst"} for i in range(215)]
    routes = route_after_deduplication(
        {"posting_count": 215, "search_retry_count": 0, "deduplicated_postings": postings},
        cfg,
    )
    assert isinstance(routes, list)
    assert len(routes) == 5
    assert all(isinstance(item, Send) and item.node == "analyse_batch_worker" for item in routes)
    total_dispatched = sum(len(item.arg["postings"]) for item in routes)
    assert total_dispatched == 215


def test_route_after_validate_brief() -> None:
    cfg = Settings(max_brief_validation_retries=2)
    assert route_after_validate_brief({"brief_validation_error": None}, cfg) == END
    assert (
        route_after_validate_brief(
            {"brief_validation_error": "Invalid JSON", "brief_validation_attempts": 1}, cfg
        )
        == "generate_brief"
    )
    assert (
        route_after_validate_brief(
            {"brief_validation_error": "Invalid JSON", "brief_validation_attempts": 2}, cfg
        )
        == END
    )


def test_foundation_graph_clear_request_retries_max_twice() -> None:
    cfg = Settings(min_postings_threshold=15, max_search_retries=2)
    graph = build_scout_graph(
        checkpointer=MemorySaver(),
        settings=cfg,
        node_overrides={
            "fetch_jobs": lambda s: {
                "executed_queries": s.get("search_queries", []),
                "raw_job_postings": [],
            }
        },
    )
    result = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "foundation-clear-1"}},
    )
    assert result["request_is_clear"] is True
    assert result["clarification_rounds"] == 0
    assert result["search_retry_count"] == 2
    assert result["posting_count"] == 0


def test_foundation_graph_send_batching_for_over_200_postings() -> None:
    cfg = Settings(min_postings_threshold=15, batch_size_threshold=200, batch_chunk_size=50)

    def fake_fetch(state):
        return {
            "executed_queries": state.get("search_queries", []),
            "raw_job_postings": [{"source_id": f"job-{i}", "title": "Analyst"} for i in range(215)],
        }

    graph = build_scout_graph(
        checkpointer=MemorySaver(),
        settings=cfg,
        node_overrides={"fetch_jobs": fake_fetch},
    )
    result = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "foundation-batch-215"}},
    )
    assert result["posting_count"] == 215
    assert result["market_analysis"]["total_postings"] == 215
    assert result["market_analysis"]["batches_merged"] == 5
