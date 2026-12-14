"""Tests for Phase 6 LLM qualitative synthesis, validation retry loop, fallback, and SQLite history."""

import sqlite3
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.config.settings import Settings
from app.graph.builder import build_scout_graph
from app.main import resume_scout_run, start_scout_run
from app.schemas.report import (
    HiringOutlook,
    InsightItem,
    Recommendations,
    RunNotes,
    TalentMarketBrief,
)
from app.services.history_store import HistoryStoreError, SQLiteRunHistoryStore, sanitize_for_storage
from app.services.jobs_service import AdzunaJobsProvider
from tests.fixtures.adzuna_sample import ADZUNA_BANGALORE_PAGE_1


class _ScriptedBriefLLM:
    """Fake chat model supporting .with_structured_output(TalentMarketBrief, include_raw=True)."""

    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self._responses = list(responses)
        self.prompts_seen: list[str] = []

    def with_structured_output(self, schema: Any, include_raw: bool = False):
        parent = self

        class _Runnable:
            def invoke(self, messages: Any):
                prompt_text = "\n".join(str(getattr(m, "content", m)) for m in messages)
                parent.prompts_seen.append(prompt_text)
                if not parent._responses:
                    raise RuntimeError("No more scripted responses.")
                next_item = parent._responses.pop(0)
                if isinstance(next_item, Exception):
                    raise next_item
                if include_raw:
                    return next_item
                return next_item.get("parsed")

        return _Runnable()


def _base_state(total_postings: int = 20, comp_status: str = "available") -> dict[str, Any]:
    return {
        "raw_request": {"role": "Data Analyst", "location": "Bangalore"},
        "role": "Data Analyst",
        "location": "Bangalore",
        "currency": "INR",
        "posting_count": total_postings,
        "search_retry_count": 0,
        "market_analysis": {
            "total_postings": total_postings,
            "unique_employers": 8,
            "top_employers": [{"name": "FinScale Analytics", "count": 4}],
            "location_distribution": [{"location": "Bangalore, Karnataka", "count": total_postings}],
            "top_titles": [{"title": "Data Analyst", "count": 10}],
            "evidence_refs": [
                {
                    "source_id": "adz-in-1001",
                    "title": "Data Analyst",
                    "company": "FinScale Analytics",
                    "location": "Bangalore",
                    "url": "https://www.adzuna.in/jobs/details/1001",
                }
            ],
        },
        "compensation_analysis": {
            "status": comp_status,
            "currency": "INR",
            "valid_sample_count": 8 if comp_status == "available" else 0,
            "disclosed_percentage": 40.0 if comp_status == "available" else 0.0,
            "min_salary": 1000000.0 if comp_status == "available" else None,
            "p25_salary": 1200000.0 if comp_status == "available" else None,
            "median_salary": 1400000.0 if comp_status == "available" else None,
            "p75_salary": 1600000.0 if comp_status == "available" else None,
            "max_salary": 1800000.0 if comp_status == "available" else None,
            "limitations": [],
        },
        "skills_analysis": {
            "observed_skills": [
                {"skill": "SQL", "category": "Databases & Data Platforms", "posting_count": 16, "percentage": 80.0},
                {"skill": "Python", "category": "Programming & Scripting", "posting_count": 12, "percentage": 60.0},
            ],
            "empty_description_count": 0,
        },
        "confidence_assessment": {
            "overall": "MEDIUM",
            "demand": "MEDIUM",
            "compensation": "MEDIUM" if comp_status == "available" else "LOW",
            "skills": "MEDIUM",
            "heuristic_note": "Heuristic thresholds applied.",
        },
        "hiring_outlook_decision": {
            "classification": "Competitive",
            "reason": "8 employers are competing for SQL and Python analyst profiles.",
            "evidence_basis": ["20 unique postings across 8 employers"],
            "supply_limitation_note": (
                "Job-posting data reflects employer demand only; it does not directly measure candidate supply."
            ),
        },
    }


def _valid_brief(total_postings: int = 20, salary_band: str = "INR 1,200,000 - 1,600,000") -> TalentMarketBrief:
    return TalentMarketBrief(
        summary=(
            "Qualitative synthesis: Bangalore shows active demand for Data Analysts across 8 employers, "
            "with SQL and Python forming the core technical bar."
        ),
        insights=[
            InsightItem(
                finding="FinScale Analytics leads observed demand alongside 7 other employers.",
                confidence="MEDIUM",
                supporting_postings_count=total_postings,
                evidence_refs=["https://www.adzuna.in/jobs/details/1001"],
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst (SQL & Python)",
            suggested_salary_band=salary_band,
            top_skills_to_emphasize=["SQL", "Python"],
            rationale="Aligned with 80% SQL and 60% Python posting prevalence.",
        ),
        hiring_outlook=HiringOutlook(
            classification="Competitive",
            reason="Multiple employers seek overlapping SQL and Python analytics skills.",
            supply_limitation_note=(
                "Job-posting data reflects employer demand only; it does not directly measure candidate supply."
            ),
        ),
        run_notes=RunNotes(postings_analysed=total_postings, search_retries=0),
    )


def _graph_with_brief_llm(llm: Any, *, max_retries: int = 2, comp_status: str = "available"):
    base = _base_state(total_postings=20, comp_status=comp_status)
    cfg = Settings(max_brief_validation_retries=max_retries, min_postings_threshold=5)

    def fake_fetch(state):
        return {"executed_queries": state.get("search_queries", []), "raw_job_postings": []}

    def fake_dedup(state):
        return {"deduplicated_postings": [], "posting_count": 20}

    def fake_analyse(state):
        return {
            "market_analysis": base["market_analysis"],
            "compensation_analysis": base["compensation_analysis"],
            "skills_analysis": base["skills_analysis"],
            "confidence_assessment": base["confidence_assessment"],
            "hiring_outlook_decision": base["hiring_outlook_decision"],
        }

    return build_scout_graph(
        checkpointer=MemorySaver(),
        settings=cfg,
        llm=llm,
        node_overrides={
            "validate_request": lambda s: {"request_is_clear": True},
            "fetch_jobs": fake_fetch,
            "deduplicate_jobs": fake_dedup,
            "analyse_market": fake_analyse,
        },
    )


def test_valid_llm_structured_output_synthesis() -> None:
    brief = _valid_brief()
    llm = _ScriptedBriefLLM([{"raw": AIMessage(content="{}"), "parsed": brief, "parsing_error": None}])
    graph = _graph_with_brief_llm(llm)

    res = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "p6-valid-llm"}},
    )

    assert res["brief_generation_mode"] == "llm_synthesized"
    assert res["brief_validation_attempts"] == 1
    assert "Qualitative synthesis" in res["structured_brief"]["summary"]
    assert "LLM-Synthesized Qualitative Narrative" in res["markdown_brief"]


def test_invalid_json_validation_retry_and_self_correction() -> None:
    valid_brief = _valid_brief()
    llm = _ScriptedBriefLLM(
        [
            {
                "raw": AIMessage(content='{"summary": "too short", "bad_field": 123}'),
                "parsed": None,
                "parsing_error": ValueError("1 validation error for TalentMarketBrief: invalid JSON"),
            },
            {
                "raw": AIMessage(content=valid_brief.model_dump_json()),
                "parsed": valid_brief,
                "parsing_error": None,
            },
        ]
    )
    graph = _graph_with_brief_llm(llm, max_retries=2)

    res = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "p6-retry-success"}},
    )

    assert res["brief_generation_mode"] == "llm_synthesized"
    assert res["brief_validation_attempts"] == 2
    assert len(llm.prompts_seen) == 2
    # Retry prompt includes both previous validation error and previous invalid output
    assert "PREVIOUS OUTPUT FAILED VALIDATION" in llm.prompts_seen[1]
    assert "bad_field" in llm.prompts_seen[1]
    assert any("Brief validation attempt 1 failed" in n for n in res["run_notes"])
    assert any("passed on attempt 2" in n for n in res["run_notes"])


def test_exhausted_retry_limit_triggers_deterministic_fallback() -> None:
    bad_1 = {"raw": AIMessage(content="{bad1}"), "parsed": None, "parsing_error": ValueError("bad json 1")}
    bad_2 = {"raw": AIMessage(content="{bad2}"), "parsed": None, "parsing_error": ValueError("bad json 2")}
    llm = _ScriptedBriefLLM([bad_1, bad_2])
    graph = _graph_with_brief_llm(llm, max_retries=2)

    res = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "p6-retry-exhausted"}},
    )

    assert res["brief_validation_attempts"] == 2
    assert res["brief_generation_mode"] == "deterministic_fallback"
    assert res["brief_validation_error"] is None
    validated = TalentMarketBrief.model_validate(res["structured_brief"])
    assert validated.run_notes.postings_analysed == 20
    assert "[Deterministic Fallback Brief]" in validated.summary
    assert "Deterministic Fallback" in res["markdown_brief"]
    assert any("validation retries exhausted" in n.lower() for n in res["run_notes"])


def test_llm_timeout_and_provider_failure_fallback() -> None:
    timeout_llm = _ScriptedBriefLLM([TimeoutError("Gemini request timed out after 15s")])
    graph = _graph_with_brief_llm(timeout_llm, max_retries=2)

    res = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "p6-timeout-fallback"}},
    )

    assert res["brief_generation_mode"] == "deterministic_fallback"
    validated = TalentMarketBrief.model_validate(res["structured_brief"])
    assert validated.run_notes.postings_analysed == 20
    assert any("TimeoutError" in w for w in validated.run_notes.warnings_or_failures)


def test_no_invented_statistics_or_fabricated_salary_allowed() -> None:
    # Attempt 1: LLM hallucinates supporting_postings_count=500 (>20 analysed)
    hallucinated_count = _valid_brief(total_postings=500)
    # Attempt 2: LLM fabricates a numeric salary band despite comp_status="unavailable"
    fabricated_salary = _valid_brief(total_postings=20, salary_band="$150,000 - $180,000")

    llm = _ScriptedBriefLLM(
        [
            {"raw": AIMessage(content=hallucinated_count.model_dump_json()), "parsed": hallucinated_count, "parsing_error": None},
            {"raw": AIMessage(content=fabricated_salary.model_dump_json()), "parsed": fabricated_salary, "parsing_error": None},
        ]
    )
    graph = _graph_with_brief_llm(llm, max_retries=2, comp_status="unavailable")

    res = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "p6-anti-hallucination"}},
    )

    # Both hallucinated attempts rejected -> safe deterministic fallback with no fabricated salary
    assert res["brief_generation_mode"] == "deterministic_fallback"
    assert "exceeds total analysed postings" in llm.prompts_seen[1]
    assert "Unavailable" in res["structured_brief"]["recommendations"]["suggested_salary_band"]


def test_zero_postings_rejects_fabricated_competitive_outlook() -> None:
    # LLM attempts to label 0-posting market as "Competitive" -> rejected, fallback sets Insufficient Data
    bad_outlook_brief = _valid_brief(total_postings=0, salary_band="Unavailable")
    llm = _ScriptedBriefLLM(
        [
            {"raw": AIMessage(content=bad_outlook_brief.model_dump_json()), "parsed": bad_outlook_brief, "parsing_error": None},
            {"raw": AIMessage(content=bad_outlook_brief.model_dump_json()), "parsed": bad_outlook_brief, "parsing_error": None},
        ]
    )

    cfg = Settings(max_brief_validation_retries=2, min_postings_threshold=5)
    graph = build_scout_graph(
        checkpointer=MemorySaver(),
        settings=cfg,
        llm=llm,
        node_overrides={
            "validate_request": lambda s: {"request_is_clear": True},
            "fetch_jobs": lambda s: {"executed_queries": s.get("search_queries", []), "raw_job_postings": []},
            "deduplicate_jobs": lambda s: {"deduplicated_postings": [], "posting_count": 0},
        },
    )
    res = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "p7-zero-outlook-guard"}},
    )
    assert res["brief_generation_mode"] == "deterministic_fallback"
    assert res["structured_brief"]["hiring_outlook"]["classification"] == "Insufficient Data / Cannot Determine"
    assert "0 usable job postings" in res["structured_brief"]["hiring_outlook"]["reason"]


def test_sqlite_run_history_completed_interrupted_secrets_and_errors(tmp_path) -> None:
    db_file = tmp_path / "history.db"
    cfg = Settings(
        GEMINI_API_KEY="AIzaFakeSuperSecretKey1234567890",
        ADZUNA_APP_ID="secret_app_id_999",
        ADZUNA_APP_KEY="secret_app_key_888",
        RUN_HISTORY_DB_PATH=str(db_file),
        MIN_POSTINGS_THRESHOLD=1,
    )
    store = SQLiteRunHistoryStore(db_path=db_file, settings=cfg)

    provider = AdzunaJobsProvider(
        settings=cfg,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=ADZUNA_BANGALORE_PAGE_1)),
        backoff_base_seconds=0.0,
    )
    saver = MemorySaver()
    # Inject a failing LLM that echoes a secret in its error string to verify scrubbing!
    leaking_llm = _ScriptedBriefLLM(
        [RuntimeError("Provider failed with app_key=secret_app_key_888 and AIzaFakeSuperSecretKey1234567890")]
    )
    graph = build_scout_graph(checkpointer=saver, settings=cfg, llm=leaking_llm, jobs_provider=provider)

    # 1. Interrupted run persisted to SQLite
    paused = start_scout_run(
        graph,
        {"role": "Engineer", "location": "Texas"},
        thread_id="hist-thread-1",
        history_store=store,
    )
    assert paused.status == "interrupted"
    interrupted_record = store.get_run(paused.run_id)
    assert interrupted_record is not None
    assert interrupted_record["status"] == "interrupted"
    assert len(interrupted_record["clarification_questions"]) >= 1

    # 2. Resumed run updates record cleanly to completed
    resumed = resume_scout_run(
        graph,
        thread_id="hist-thread-1",
        answers=["Software Engineer", "Austin, TX", "Senior"],
        history_store=store,
    )
    assert resumed.status == "completed"
    completed_record = store.get_run_by_thread("hist-thread-1")
    assert completed_record is not None
    assert completed_record["run_id"] == paused.run_id
    assert completed_record["status"] == "completed"
    assert completed_record["clarification_answers"] == ["Software Engineer", "Austin, TX", "Senior"]
    assert completed_record["unique_postings_count"] == 2
    assert completed_record["brief_generation_mode"] == "deterministic_fallback"
    assert completed_record["structured_brief"] is not None
    assert len(store.list_runs()) == 1

    # 3. Verify NO secrets were stored anywhere in raw SQLite file
    with sqlite3.connect(db_file) as conn:
        raw_rows = str(conn.execute("SELECT * FROM scout_runs").fetchall())
    assert "secret_app_key_888" not in raw_rows
    assert "secret_app_id_999" not in raw_rows
    assert "AIzaFakeSuperSecretKey1234567890" not in raw_rows
    assert "[REDACTED]" in raw_rows

    # 4. Sanitizer also scrubs nested secret keys
    scrubbed = sanitize_for_storage({"api_key": "abc", "nested": {"token": "xyz", "ok": "keep"}})
    assert scrubbed["api_key"] == "[REDACTED]"
    assert scrubbed["nested"]["token"] == "[REDACTED]"
    assert scrubbed["nested"]["ok"] == "keep"

    # 5. Database error handling (invalid directory path raises HistoryStoreError; runner catches safely)
    bad_path = tmp_path / "blocked_file"
    bad_path.write_text("not a directory")
    with pytest.raises(HistoryStoreError):
        SQLiteRunHistoryStore(db_path=bad_path / "sub.db", settings=cfg)

    class _FailingStore(SQLiteRunHistoryStore):
        def save_run(self, **kwargs):
            raise HistoryStoreError("Simulated disk full")

    failing_store = _FailingStore(db_path=":memory:", settings=cfg)
    safe_res = start_scout_run(
        graph,
        {"role": "Data Analyst", "location": "Bangalore"},
        thread_id="hist-db-fail-safe",
        history_store=failing_store,
    )
    assert safe_res.status == "completed"
    assert any("Run history persistence warning" in w for w in safe_res.state["warnings"])


def test_bare_numeric_salary_band_rejected_when_compensation_unavailable() -> None:
    from app.services.report_service import validate_and_ground_brief

    unavail_state = _base_state(total_postings=20, comp_status="unavailable")
    for bare_band in ("120,000–150,000", "120000 - 150000", "120k - 150k", "14 LPA", "65/hr"):
        bad_brief = _valid_brief(total_postings=20, salary_band=bare_band)
        with pytest.raises(ValueError, match="numeric salary band"):
            validate_and_ground_brief(bad_brief, unavail_state)

    # Also verify end-to-end graph retry rejects bare numeric band and falls back safely
    bare_1 = _valid_brief(total_postings=20, salary_band="120,000–150,000")
    bare_2 = _valid_brief(total_postings=20, salary_band="120k - 150k")
    llm = _ScriptedBriefLLM(
        [
            {"raw": AIMessage(content=bare_1.model_dump_json()), "parsed": bare_1, "parsing_error": None},
            {"raw": AIMessage(content=bare_2.model_dump_json()), "parsed": bare_2, "parsing_error": None},
        ]
    )
    graph = _graph_with_brief_llm(llm, max_retries=2, comp_status="unavailable")
    res = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "p6-bare-numeric-guard"}},
    )
    assert res["brief_generation_mode"] == "deterministic_fallback"
    assert "Unavailable" in res["structured_brief"]["recommendations"]["suggested_salary_band"]

    # Confirm valid salary recommendation is preserved when compensation IS available
    avail_state = _base_state(total_postings=20, comp_status="available")
    valid_brief = _valid_brief(total_postings=20, salary_band="INR 1,200,000 – INR 1,600,000 per year")
    validated = validate_and_ground_brief(valid_brief, avail_state)
    assert validated.recommendations.suggested_salary_band == "INR 1,200,000 – INR 1,600,000 per year"


def test_hard_to_fill_rejected_and_insight_evidence_refs_required() -> None:
    from pydantic import ValidationError
    from app.services.report_service import validate_and_ground_brief

    with pytest.raises(ValidationError):
        HiringOutlook(
            classification="Hard to fill",
            reason="Unsupported label",
        )

    avail_state = _base_state(total_postings=20, comp_status="available")
    ungrounded = _valid_brief(total_postings=20)
    ungrounded = ungrounded.model_copy(
        update={
            "insights": [
                InsightItem(
                    finding="Claim without evidence refs",
                    confidence="MEDIUM",
                    supporting_postings_count=10,
                    evidence_refs=[],
                )
            ]
        }
    )
    with pytest.raises(ValueError, match="without traceable evidence_refs"):
        validate_and_ground_brief(ungrounded, avail_state)
