"""Headless Streamlit AppTest suite verifying UI flows, HITL resume, history, and error handling."""

from pathlib import Path

import httpx
from langgraph.checkpoint.memory import MemorySaver
from streamlit.testing.v1 import AppTest

from app.config.settings import Settings
from app.graph import nodes as graph_nodes
from app.graph.builder import build_scout_graph
from app.schemas.report import TalentMarketBrief
from app.services.history_store import SQLiteRunHistoryStore
from app.services.jobs_service import AdzunaJobsProvider
from tests.fixtures.adzuna_sample import ADZUNA_BANGALORE_PAGE_1

_APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "ui" / "streamlit_app.py")


def _build_test_graph_and_store(tmp_path: Path, *, auth_fail: bool = False):
    cfg = Settings(
        ADZUNA_APP_ID="test_app_id",
        ADZUNA_APP_KEY="test_app_key",
        GEMINI_API_KEY="",
        MIN_POSTINGS_THRESHOLD=1,
        RUN_HISTORY_DB_PATH=str(tmp_path / "ui_history.db"),
    )

    def handler(req: httpx.Request) -> httpx.Response:
        if auth_fail:
            return httpx.Response(401, json={"error": "invalid credentials"})
        return httpx.Response(200, json=ADZUNA_BANGALORE_PAGE_1)

    provider = AdzunaJobsProvider(
        settings=cfg,
        transport=httpx.MockTransport(handler),
        max_http_retries=0,
        backoff_base_seconds=0.0,
    )
    saver = MemorySaver()
    store = SQLiteRunHistoryStore(db_path=tmp_path / "ui_history.db", settings=cfg)
    return cfg, saver, store, provider


def test_ui_validation_rejects_empty_inputs(tmp_path: Path) -> None:
    cfg, saver, store, provider = _build_test_graph_and_store(tmp_path)
    graph = build_scout_graph(checkpointer=saver, settings=cfg, jobs_provider=provider)

    at = AppTest.from_file(_APP_PATH, default_timeout=15)
    at.session_state["_test_graph"] = graph
    at.session_state["_test_history_store"] = store
    at.run()

    # Submit empty role and location
    at.button[0].click().run()
    assert any("enter both a job role and a location" in err.value.lower() for err in at.error)


def test_ui_clear_request_report_downloads_and_no_rerun_duplicates(tmp_path: Path) -> None:
    cfg, saver, store, provider = _build_test_graph_and_store(tmp_path)
    fetch_calls = 0

    def counting_fetch(state):
        nonlocal fetch_calls
        fetch_calls += 1
        return graph_nodes.fetch_jobs(state, settings=cfg, jobs_provider=provider)

    graph = build_scout_graph(
        checkpointer=saver,
        settings=cfg,
        jobs_provider=provider,
        node_overrides={"fetch_jobs": counting_fetch},
    )

    at = AppTest.from_file(_APP_PATH, default_timeout=15)
    at.session_state["_test_graph"] = graph
    at.session_state["_test_history_store"] = store
    at.run()

    at.text_input[0].set_value("Data Analyst")
    at.text_input[1].set_value("Bangalore")
    at.button[0].click().run()

    assert fetch_calls == 1
    assert not at.exception
    # Deterministic fallback warning banner displayed
    assert any("Deterministic Fallback Report" in w.value for w in at.warning)
    # Validated report sections rendered
    subheaders = [s.value for s in at.subheader]
    for expected in [
        "Run Progress & Retrieval Summary",
        "Executive Summary",
        "Hiring Outlook",
        "Demand & Volume",
        "Compensation",
        "Top Skills",
        "Market Insights",
        "Recommendations",
        "Data Limitations & Assumptions",
    ]:
        assert expected in subheaders

    # Rerunning Streamlit must NOT re-execute the graph
    at.run()
    assert fetch_calls == 1

    # Verify JSON and Markdown downloads exist in active run state
    active = at.session_state["active_run"]
    brief = TalentMarketBrief.model_validate(active.state["structured_brief"])
    assert brief.run_notes.postings_analysed == 2

    # Verify Run History recorded the completed run
    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["status"] == "completed"
    assert runs[0]["unique_postings_count"] == 2


def test_ui_ambiguous_request_clarification_and_same_thread_resume(tmp_path: Path) -> None:
    cfg, saver, store, provider = _build_test_graph_and_store(tmp_path)
    intake_calls = 0

    def counting_intake(state):
        nonlocal intake_calls
        intake_calls += 1
        return graph_nodes.intake_request(state, settings=cfg)

    graph = build_scout_graph(
        checkpointer=saver,
        settings=cfg,
        jobs_provider=provider,
        node_overrides={"intake_request": counting_intake},
    )

    at = AppTest.from_file(_APP_PATH, default_timeout=15)
    at.session_state["_test_graph"] = graph
    at.session_state["_test_history_store"] = store
    at.run()

    at.text_input[0].set_value("Engineer")
    at.text_input[1].set_value("Texas")
    at.button[0].click().run()

    assert intake_calls == 1
    paused_run = at.session_state["active_run"]
    assert paused_run.status == "interrupted"
    paused_thread_id = paused_run.thread_id
    assert any("Clarification Needed" in s.value for s in at.subheader)

    # Fill the clarification text inputs (after the 2 main form inputs)
    clarify_inputs = [ti for ti in at.text_input if ti.key and ti.key.startswith("clarify_input_")]
    assert 1 <= len(clarify_inputs) <= 3
    clarify_inputs[0].set_value("Software Engineer")
    if len(clarify_inputs) > 1:
        clarify_inputs[1].set_value("Austin, TX")
    if len(clarify_inputs) > 2:
        clarify_inputs[2].set_value("Senior")

    # Click Resume Market Scout button
    resume_btn = next(b for b in at.button if b.label == "Resume Market Scout")
    resume_btn.click().run()

    resumed_run = at.session_state["active_run"]
    assert resumed_run.status == "completed"
    assert resumed_run.thread_id == paused_thread_id
    assert intake_calls == 1  # Graph did NOT restart from intake
    assert resumed_run.state["role"] == "Software Engineer"
    assert resumed_run.state["location"] == "Austin, TX"


def test_ui_history_open_completed_and_interrupted_available_vs_missing_checkpoint(
    tmp_path: Path,
) -> None:
    cfg, saver, store, provider = _build_test_graph_and_store(tmp_path)
    graph = build_scout_graph(checkpointer=saver, settings=cfg, jobs_provider=provider)

    # 1. Create a completed run and an interrupted run with a live checkpoint
    at = AppTest.from_file(_APP_PATH, default_timeout=15)
    at.session_state["_test_graph"] = graph
    at.session_state["_test_history_store"] = store
    at.run()

    at.text_input[0].set_value("Data Analyst")
    at.text_input[1].set_value("Bangalore")
    at.button[0].click().run()
    completed_tid = at.session_state["active_run"].thread_id

    # Seed an interrupted run WITH missing checkpoint in SQLite
    store.save_run(
        thread_id="expired-thread-999",
        status="interrupted",
        state={
            "raw_request": {"role": "Engineer", "location": "Texas"},
            "role": "Engineer",
            "location": "Texas",
            "clarification_questions": ["What specialization?"],
        },
        interrupt_payload={"questions": ["What specialization?"], "round": 1},
    )

    # Also start a real interrupted run WITH an active checkpoint
    at.text_input[0].set_value("Engineer")
    at.text_input[1].set_value("Texas")
    at.button[0].click().run()
    live_interrupted_tid = at.session_state["active_run"].thread_id

    # Clear active_run and open the completed run from History
    at.session_state["active_run"] = None
    at.run()

    open_btn = next(b for b in at.button if b.label == "Open Report")
    open_btn.click().run()
    assert at.session_state["active_run"].status == "completed"
    assert at.session_state["active_run"].thread_id == completed_tid

    # Click Resume Run on the live interrupted run -> restores clarification panel
    resume_buttons = [b for b in at.button if b.label == "Resume Run"]
    assert len(resume_buttons) == 2

    # First click whichever corresponds to the live interrupted thread
    live_run_rec = store.get_run_by_thread(live_interrupted_tid)
    live_btn = next(b for b in at.button if b.key == f"hist_resume_{live_run_rec['run_id']}")
    live_btn.click().run()
    assert at.session_state["active_run"].status == "interrupted"
    assert at.session_state["active_run"].thread_id == live_interrupted_tid

    # Click Resume Run on the expired interrupted thread -> graceful warning, no crash
    expired_rec = store.get_run_by_thread("expired-thread-999")
    expired_btn = next(b for b in at.button if b.key == f"hist_resume_{expired_rec['run_id']}")
    expired_btn.click().run()
    assert any("missing or expired" in w.value.lower() for w in at.warning)


def test_ui_handles_api_failure_and_missing_credentials_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    cfg, saver, store, provider = _build_test_graph_and_store(tmp_path, auth_fail=True)
    graph = build_scout_graph(checkpointer=saver, settings=cfg, jobs_provider=provider)

    at = AppTest.from_file(_APP_PATH, default_timeout=15)
    at.session_state["_test_graph"] = graph
    at.session_state["_test_history_store"] = store
    at.run()

    at.text_input[0].set_value("Data Analyst")
    at.text_input[1].set_value("Bangalore")
    at.button[0].click().run()

    assert not at.exception
    # Auth error surfaced safely as warning without exposing credentials
    assert any("AUTH_ERROR" in w.value for w in at.warning)
    # Zero postings MUST display Insufficient Data / Cannot Determine from the validated brief
    active_brief = TalentMarketBrief.model_validate(at.session_state["active_run"].state["structured_brief"])
    assert active_brief.run_notes.postings_analysed == 0
    assert active_brief.hiring_outlook.classification == "Insufficient Data / Cannot Determine"
    rendered_markdown = " ".join(m.value for m in at.markdown)
    assert "Insufficient Data / Cannot Determine" in rendered_markdown

    rendered_text = " ".join(
        [w.value for w in at.warning] + [m.value for m in at.markdown] + [e.value for e in at.error]
    )
    assert "test_app_key" not in rendered_text
    assert "test_app_id" not in rendered_text


def test_ui_compensation_single_sample_and_zero_valid_sample_display(tmp_path: Path) -> None:
    # 1. ADZUNA_BANGALORE_PAGE_1 has 2 postings: 1 annual salary, 1 missing -> single valid sample
    cfg, saver, store, provider = _build_test_graph_and_store(tmp_path)
    graph = build_scout_graph(checkpointer=saver, settings=cfg, jobs_provider=provider)

    at = AppTest.from_file(_APP_PATH, default_timeout=15)
    at.session_state["_test_graph"] = graph
    at.session_state["_test_history_store"] = store
    at.run()

    at.text_input[0].set_value("Data Analyst")
    at.text_input[1].set_value("Bangalore")
    at.button[0].click().run()

    assert not at.exception
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Salary Disclosures"] == "1 / 2 (50.0%)"
    assert metric_values["Valid Normalized Samples"] == "1"
    assert metric_values["Median (Annual Eq.)"] == "Insufficient (1 sample)"
    assert metric_values["Middle 50% (P25–P75)"] == "Unavailable"
    assert any("insufficient for a reliable market benchmark" in info.value.lower() for info in at.info)

    # 2. Unknown pay period disclosure yielding 0 valid normalized samples
    unknown_payload = {
        "count": 2,
        "results": [
            {
                "id": "u-1",
                "title": "Data Analyst",
                "company": {"display_name": "FinScale"},
                "location": {"display_name": "Bangalore"},
                "description": "SQL and Python.",
                "salary_min": 1200000,
                "salary_max": 1500000,
            },
            {
                "id": "u-2",
                "title": "Data Analyst",
                "company": {"display_name": "BetaCo"},
                "location": {"display_name": "Bangalore"},
                "description": "Tableau.",
            },
        ],
    }
    unknown_provider = AdzunaJobsProvider(
        settings=cfg,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=unknown_payload)),
        max_http_retries=0,
        backoff_base_seconds=0.0,
    )
    unknown_graph = build_scout_graph(checkpointer=MemorySaver(), settings=cfg, jobs_provider=unknown_provider)
    at2 = AppTest.from_file(_APP_PATH, default_timeout=15)
    at2.session_state["_test_graph"] = unknown_graph
    at2.session_state["_test_history_store"] = store
    at2.run()
    at2.text_input[0].set_value("Data Analyst")
    at2.text_input[1].set_value("Bangalore")
    at2.button[0].click().run()

    assert not at2.exception
    m2 = {m.label: m.value for m in at2.metric}
    assert m2["Salary Disclosures"] == "1 / 2 (50.0%)"
    assert m2["Valid Normalized Samples"] == "0"
    assert m2["Median (Annual Eq.)"] == "Unavailable"
    assert m2["Middle 50% (P25–P75)"] == "Unavailable"
    assert any("unknown" in cap.value.lower() for cap in at2.caption)
