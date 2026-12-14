"""Tests for AdzunaJobsProvider, @tool search_jobs_adzuna, and LLM bind_tools loop."""

import json
import os
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.config.settings import Settings
from app.graph.builder import build_scout_graph
from app.graph.nodes import fetch_jobs
from app.schemas.job import JobSearchResult
from app.schemas.request import SearchQuerySpec
from app.services.jobs_service import (
    AdzunaJobsProvider,
    JobsAuthError,
    JobsProviderError,
    JobsRateLimitError,
)
from app.tools.adzuna_tool import create_adzuna_search_tool
from tests.fixtures.adzuna_sample import (
    ADZUNA_BANGALORE_PAGE_1,
    ADZUNA_US_HOURLY_AND_UNKNOWN,
)


def _valid_settings() -> Settings:
    return Settings(
        ADZUNA_APP_ID="test_app_id",
        ADZUNA_APP_KEY="test_app_key",
        GEMINI_API_KEY="",
        REQUEST_TIMEOUT_SECONDS=5.0,
    )


class _ControlledToolCallingLLM:
    """Deterministic fake LLM supporting bind_tools() and emitting real AIMessage tool_calls."""

    def __init__(self, scripted_responses: list[AIMessage]) -> None:
        self._responses = list(scripted_responses)
        self.bound_tools: list[Any] = []
        self.invocations: list[list[Any]] = []

    def bind_tools(self, tools: list[Any]):
        self.bound_tools = list(tools)
        parent = self

        class _BoundModel:
            def invoke(self, messages: list[Any]) -> AIMessage:
                parent.invocations.append(list(messages))
                if not parent._responses:
                    return AIMessage(content="Search complete.")
                return parent._responses.pop(0)

        return _BoundModel()


def test_adzuna_normalization_and_country_endpoints() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if "/in/search/" in request.url.path:
            return httpx.Response(200, json=ADZUNA_BANGALORE_PAGE_1)
        if "/us/search/" in request.url.path:
            return httpx.Response(200, json=ADZUNA_US_HOURLY_AND_UNKNOWN)
        return httpx.Response(404, json={"error": "unexpected country"})

    provider = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(handler),
        backoff_base_seconds=0.0,
    )

    in_res = provider.search_jobs(
        SearchQuerySpec(what="Data Analyst", where="Bangalore", country="in", results_per_page=10, max_pages=1)
    )
    assert "/v1/api/jobs/in/search/1" in requested_urls[0]
    assert in_res.fetched_count == 2
    first = in_res.postings[0]
    assert first.source_id == "adz-in-1001"
    assert first.title == "Data Analyst"  # HTML <strong> stripped
    assert first.company == "FinScale Analytics"
    assert first.location == "Bangalore, Karnataka"
    assert first.salary_currency == "INR"
    assert first.salary_period == "annual"
    assert first.salary_period_source == "explicit_text"
    assert first.raw_metadata["contract_time"] == "full_time"

    # Missing salary, company, and location fields handled safely (never 0)
    second = in_res.postings[1]
    assert second.company == "Unknown Employer"
    assert second.location == "Unknown Location"
    assert second.salary_min is None
    assert second.salary_max is None
    assert second.salary_period == "unknown"
    assert second.work_mode_detected == "hybrid"

    # US endpoint + explicit hourly vs unknown period (never numeric-only guess)
    us_res = provider.search_jobs(
        SearchQuerySpec(what="Software Engineer", where="Texas", country="us", results_per_page=10, max_pages=1)
    )
    assert "/v1/api/jobs/us/search/1" in requested_urls[1]
    assert us_res.postings[0].salary_period == "hourly"
    assert us_res.postings[1].salary_period == "unknown"
    assert us_res.postings[1].salary_period_source == "unavailable"


def test_adzuna_pagination_and_empty_results() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search/1"):
            return httpx.Response(
                200,
                json={
                    "count": 3,
                    "results": [
                        {"id": "p1-1", "title": "Analyst 1"},
                        {"id": "p1-2", "title": "Analyst 2"},
                    ],
                },
            )
        if request.url.path.endswith("/search/2"):
            return httpx.Response(
                200,
                json={"count": 3, "results": [{"id": "p2-1", "title": "Analyst 3"}]},
            )
        return httpx.Response(200, json={"count": 0, "results": []})

    provider = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(handler),
        backoff_base_seconds=0.0,
    )
    res = provider.search_jobs(
        SearchQuerySpec(what="Data Analyst", where="Bangalore", country="in", results_per_page=2, max_pages=3)
    )
    assert res.total_available_count == 3
    assert res.fetched_count == 3
    assert [p.source_id for p in res.postings] == ["p1-1", "p1-2", "p2-1"]

    # Empty response
    empty_provider = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"count": 0, "results": []})),
        backoff_base_seconds=0.0,
    )
    empty_res = empty_provider.search_jobs(
        SearchQuerySpec(what="Niche Role", where="SmallTown", country="us", results_per_page=10, max_pages=2)
    )
    assert empty_res.fetched_count == 0
    assert empty_res.postings == []


def test_adzuna_auth_rate_limit_5xx_and_timeout_errors() -> None:
    # Missing / placeholder credentials
    no_creds = AdzunaJobsProvider(settings=Settings(ADZUNA_APP_ID="", ADZUNA_APP_KEY=""))
    with pytest.raises(JobsAuthError):
        no_creds.search_jobs(SearchQuerySpec(what="Analyst", where="Austin", country="us"))

    # HTTP 401 rejected immediately without retries
    calls_401 = 0

    def handler_401(req: httpx.Request) -> httpx.Response:
        nonlocal calls_401
        calls_401 += 1
        return httpx.Response(401, json={"error": "unauthorized"})

    p401 = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(handler_401),
        max_http_retries=2,
        backoff_base_seconds=0.0,
    )
    with pytest.raises(JobsAuthError):
        p401.search_jobs(SearchQuerySpec(what="Analyst", where="Austin", country="us"))
    assert calls_401 == 1

    # HTTP 429 transient then succeeds
    attempts_429 = 0

    def handler_429_recover(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_429
        attempts_429 += 1
        if attempts_429 == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"count": 1, "results": [{"id": "ok-1", "title": "Analyst"}]})

    p429_ok = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(handler_429_recover),
        max_http_retries=2,
        backoff_base_seconds=0.0,
    )
    res_ok = p429_ok.search_jobs(SearchQuerySpec(what="Analyst", where="Austin", country="us", max_pages=1))
    assert attempts_429 == 2
    assert res_ok.fetched_count == 1

    # Persistent HTTP 429 raises JobsRateLimitError
    p429_fail = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(lambda req: httpx.Response(429)),
        max_http_retries=1,
        backoff_base_seconds=0.0,
    )
    with pytest.raises(JobsRateLimitError):
        p429_fail.search_jobs(SearchQuerySpec(what="Analyst", where="Austin", country="us"))

    # Persistent HTTP 5xx
    p500 = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(lambda req: httpx.Response(503)),
        max_http_retries=1,
        backoff_base_seconds=0.0,
    )
    with pytest.raises(JobsProviderError):
        p500.search_jobs(SearchQuerySpec(what="Analyst", where="Austin", country="us"))

    # Timeout
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=req)

    ptimeout = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(timeout_handler),
        max_http_retries=1,
        backoff_base_seconds=0.0,
    )
    with pytest.raises(JobsProviderError, match="timed out"):
        ptimeout.search_jobs(SearchQuerySpec(what="Analyst", where="Austin", country="us"))


def test_langchain_tool_and_llm_bind_tools_multiple_calls_and_self_correction() -> None:
    provider = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json=ADZUNA_BANGALORE_PAGE_1 if "/in/" in req.url.path else ADZUNA_US_HOURLY_AND_UNKNOWN,
            )
        ),
        backoff_base_seconds=0.0,
    )
    tool = create_adzuna_search_tool(provider)
    assert tool.name == "search_jobs_adzuna"

    # Iteration 1: one malformed tool call (results_per_page=999 > 50) + one valid call
    # Iteration 2: corrected call after seeing ToolMessage error
    # Iteration 3: final assistant text without tool calls
    fake_llm = _ControlledToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs_adzuna",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "results_per_page": 999},
                        "id": "call-bad-args",
                    },
                    {
                        "name": "search_jobs_adzuna",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "results_per_page": 10, "max_pages": 1},
                        "id": "call-in-1",
                    },
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs_adzuna",
                        "args": {"what": "Software Engineer", "where": "Texas", "country": "us", "results_per_page": 10, "max_pages": 1},
                        "id": "call-us-2",
                    }
                ],
            ),
            AIMessage(content="Executed both planned searches."),
        ]
    )

    state = {
        "search_queries": [
            {"what": "Data Analyst", "where": "Bangalore", "country": "in", "results_per_page": 10, "max_pages": 1}
        ],
        "search_retry_count": 0,
        "target_posting_count": 50,
    }
    result = fetch_jobs(state, settings=_valid_settings(), llm=fake_llm, jobs_provider=provider)

    assert len(fake_llm.bound_tools) == 1
    assert fake_llm.bound_tools[0].name == "search_jobs_adzuna"
    assert len(fake_llm.invocations) == 3

    # Verify ToolMessage error feedback was actually passed back to the LLM on iteration 2
    iter2_msgs = fake_llm.invocations[1]
    tool_msgs = [m for m in iter2_msgs if isinstance(m, ToolMessage)]
    assert any("Malformed tool arguments" in m.content for m in tool_msgs)

    # Both valid tool calls executed and returned 2 + 2 = 4 postings
    assert len(result["raw_job_postings"]) == 4
    assert len(result["executed_queries"]) == 2
    assert any("LLM invoked tool 'search_jobs_adzuna'" in note for note in result["run_notes"])
    assert any("argument validation failed" in note for note in result["run_notes"])


def test_tool_calling_loop_is_strictly_bounded() -> None:
    provider = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=ADZUNA_BANGALORE_PAGE_1)),
        backoff_base_seconds=0.0,
    )
    endless_calls = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs_adzuna",
                    "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "max_pages": 1},
                    "id": f"call-{i}",
                }
            ],
        )
        for i in range(10)
    ]
    fake_llm = _ControlledToolCallingLLM(endless_calls)

    result = fetch_jobs(
        {"search_queries": [{"what": "Data Analyst", "where": "Bangalore", "country": "in"}]},
        settings=_valid_settings(),
        llm=fake_llm,
        jobs_provider=provider,
    )

    # Bounded strictly at 4 iterations
    assert len(fake_llm.invocations) == 4
    assert len(result["executed_queries"]) == 4
    assert any("maximum iteration limit (4)" in note for note in result["run_notes"])


def test_tool_runtime_failures_and_auth_error_propagation() -> None:
    # 1. Unknown tool name + provider 503 failure returned gracefully via ToolMessage
    failing_provider = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(lambda req: httpx.Response(503)),
        max_http_retries=0,
        backoff_base_seconds=0.0,
    )
    fake_llm = _ControlledToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "nonexistent_tool", "args": {}, "id": "call-unknown"},
                    {
                        "name": "search_jobs_adzuna",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "max_pages": 1},
                        "id": "call-503",
                    },
                ],
            ),
            AIMessage(content="Handled errors."),
        ]
    )
    res_err = fetch_jobs(
        {"search_queries": [{"what": "Data Analyst", "where": "Bangalore", "country": "in"}]},
        settings=_valid_settings(),
        llm=fake_llm,
        jobs_provider=failing_provider,
    )
    assert res_err["search_fatal_error"] is False
    assert any("Unknown tool requested" in w for w in res_err["warnings"])
    assert any("PROVIDER_ERROR" in e for e in res_err["errors"])

    # 2. HTTP 401 auth failure marks search_fatal_error=True so retries stop immediately
    auth_provider = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(lambda req: httpx.Response(401)),
        max_http_retries=0,
        backoff_base_seconds=0.0,
    )
    auth_llm = _ControlledToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs_adzuna",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "max_pages": 1},
                        "id": "call-401",
                    }
                ],
            ),
        ]
    )
    res_auth = fetch_jobs(
        {"search_queries": [{"what": "Data Analyst", "where": "Bangalore", "country": "in"}]},
        settings=_valid_settings(),
        llm=auth_llm,
        jobs_provider=auth_provider,
    )
    assert res_auth["search_fatal_error"] is True
    assert any("AUTH_ERROR" in e for e in res_auth["errors"])


def test_graph_end_to_end_with_mocked_adzuna_and_llm_tool_calling() -> None:
    provider = AdzunaJobsProvider(
        settings=_valid_settings(),
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=ADZUNA_BANGALORE_PAGE_1)),
        backoff_base_seconds=0.0,
    )
    fake_llm = _ControlledToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs_adzuna",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "max_pages": 1},
                        "id": "call-graph-1",
                    }
                ],
            ),
            AIMessage(content="Done."),
        ]
    )

    cfg = Settings(
        ADZUNA_APP_ID="test_id",
        ADZUNA_APP_KEY="test_key",
        MIN_POSTINGS_THRESHOLD=2,
        MAX_SEARCH_RETRIES=2,
    )
    graph = build_scout_graph(
        checkpointer=MemorySaver(),
        settings=cfg,
        llm=fake_llm,
        jobs_provider=provider,
    )
    final_state = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "phase4-e2e-1"}},
    )
    assert final_state["posting_count"] == 2
    assert final_state["search_retry_count"] == 0
    assert any("LLM invoked tool 'search_jobs_adzuna'" in n for n in final_state["run_notes"])


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Live Adzuna integration test skipped unless RUN_LIVE_TESTS=1 with real credentials.",
)
def test_live_adzuna_api_integration() -> None:
    provider = AdzunaJobsProvider()
    res = provider.search_jobs(
        SearchQuerySpec(what="Data Analyst", where="Bangalore", country="in", results_per_page=5, max_pages=1)
    )
    assert res.error is None
    assert res.fetched_count > 0
    assert isinstance(JobSearchResult.model_validate(res.model_dump()), JobSearchResult)
