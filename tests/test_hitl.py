"""Integration and unit tests for Phase 3 Human-in-the-Loop (interrupt / Command(resume))."""

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.config.settings import Settings
from app.graph import nodes as graph_nodes
from app.graph.builder import build_scout_graph
from app.main import resume_scout_run, start_scout_run
from app.schemas.request import ClarificationDecision
from app.ui.session_state import (
    ensure_session_thread_id,
    get_shared_checkpointer,
    get_shared_graph,
)


class _FakeStructuredLLM:
    """Minimal fake chat model supporting .with_structured_output() for tests."""

    def __init__(self, decision: ClarificationDecision | Exception) -> None:
        self._decision = decision

    def with_structured_output(self, schema: Any):
        parent = self

        class _Runnable:
            def invoke(self, messages: Any):
                if isinstance(parent._decision, Exception):
                    raise parent._decision
                return parent._decision

        return _Runnable()


def test_clear_request_skips_clarification() -> None:
    saver = MemorySaver()
    graph = build_scout_graph(checkpointer=saver, settings=Settings(min_postings_threshold=15))

    outcome = start_scout_run(
        graph,
        {"role": "Data Analyst", "location": "Bangalore"},
        thread_id="hitl-clear-1",
    )

    assert outcome.status == "completed"
    assert outcome.interrupt_payload is None
    assert outcome.state["request_is_clear"] is True
    assert outcome.state["clarification_rounds"] == 0
    assert outcome.state["country_code"] == "in"
    assert outcome.state["currency"] == "INR"
    assert outcome.state["search_queries"][0]["what"] == "Data Analyst"
    assert outcome.state["search_queries"][0]["where"] == "Bangalore"


def test_ambiguous_request_pauses_with_interrupt_and_targeted_questions() -> None:
    saver = MemorySaver()
    graph = build_scout_graph(checkpointer=saver)

    outcome = start_scout_run(
        graph,
        {"role": "Engineer", "location": "Texas"},
        thread_id="hitl-ambiguous-1",
    )

    assert outcome.status == "interrupted"
    assert outcome.interrupt_payload is not None
    questions = outcome.interrupt_payload["questions"]
    assert 1 <= len(questions) <= 3
    joined = " ".join(questions).lower()
    assert "engineer" in joined
    assert "texas" in joined or "city" in joined
    assert "seniority" in joined

    snapshot = graph.get_state({"configurable": {"thread_id": "hitl-ambiguous-1"}})
    assert len(snapshot.interrupts) == 1
    assert snapshot.next == ("clarify_request",)


def test_command_resume_same_thread_incorporates_answers_without_restarting_intake() -> None:
    intake_calls = 0

    def counting_intake(state):
        nonlocal intake_calls
        intake_calls += 1
        return graph_nodes.intake_request(state)

    saver = MemorySaver()
    graph = build_scout_graph(
        checkpointer=saver,
        node_overrides={"intake_request": counting_intake},
    )

    thread_id = "hitl-resume-1"
    paused = start_scout_run(
        graph,
        {"role": "Engineer", "location": "Texas"},
        thread_id=thread_id,
    )
    assert paused.status == "interrupted"
    assert intake_calls == 1

    resumed = resume_scout_run(
        graph,
        thread_id=thread_id,
        answers=["Software Engineer", "Austin, TX", "Senior"],
    )

    assert resumed.status == "completed"
    assert intake_calls == 1  # Must NOT restart from intake_request
    assert resumed.state["clarification_rounds"] == 1
    assert resumed.state["clarification_answers"] == ["Software Engineer", "Austin, TX", "Senior"]
    assert resumed.state["role"] == "Software Engineer"
    assert resumed.state["location"] == "Austin, TX"
    assert resumed.state["seniority"] == "Senior"
    assert resumed.state["country_code"] == "us"
    assert resumed.state["request_is_clear"] is True
    assert resumed.state["search_queries"][0]["what"] == "Senior Software Engineer"
    assert resumed.state["search_queries"][0]["where"] == "Austin, TX"


def test_direct_command_resume_integration_with_memory_saver() -> None:
    saver = MemorySaver()
    graph = build_scout_graph(checkpointer=saver)
    config = {"configurable": {"thread_id": "hitl-direct-cmd"}}

    first = graph.invoke({"raw_request": {"role": "Engineer", "location": "Texas"}}, config=config)
    assert "__interrupt__" in first

    second = graph.invoke(
        Command(resume=["Data Engineer", "Dallas, TX", "Mid-level"]),
        config=config,
    )
    assert "__interrupt__" not in second
    assert second["role"] == "Data Engineer"
    assert second["location"] == "Dallas, TX"
    assert second["seniority"] == "Mid-level"
    assert second["search_queries"][0]["where"] == "Dallas, TX"


def test_vague_answers_are_handled_safely_and_rounds_are_bounded() -> None:
    saver = MemorySaver()
    cfg = Settings(max_clarification_rounds=2)
    graph = build_scout_graph(checkpointer=saver, settings=cfg)
    thread_id = "hitl-vague-bounded"

    r1 = start_scout_run(graph, {"role": "Engineer", "location": "Texas"}, thread_id=thread_id)
    assert r1.status == "interrupted"
    assert r1.interrupt_payload["round"] == 1

    # Round 1 vague answer triggers bounded round 2 pause
    r2 = resume_scout_run(graph, thread_id=thread_id, answers=["idk", "not sure", ""])
    assert r2.status == "interrupted"
    assert r2.interrupt_payload["round"] == 2
    assert any("vague or incomplete" in w.lower() for w in r2.state["warnings"])

    # Round 2 also vague -> hits max_clarification_rounds=2 and proceeds safely to plan_search
    r3 = resume_scout_run(graph, thread_id=thread_id, answers=["??", "whatever", "skip"])
    assert r3.status == "completed"
    assert r3.state["clarification_rounds"] == 2
    assert r3.state["search_queries"]
    assert any("maximum clarification rounds" in w.lower() for w in r3.state["warnings"])
    assert any("broad request defaults" in a.lower() for a in r3.state["assumptions"])


def test_missing_checkpoint_and_invalid_resume_handled_gracefully() -> None:
    saver = MemorySaver()
    graph = build_scout_graph(checkpointer=saver)

    missing = resume_scout_run(graph, thread_id="does-not-exist", answers=["Software"])
    assert missing.status == "error"
    assert "No checkpoint found" in (missing.error or "")

    blank = resume_scout_run(graph, thread_id="", answers=["Software"])
    assert blank.status == "error"
    assert "Missing thread_id" in (blank.error or "")

    # Completed run cannot be resumed as an interrupt
    completed = start_scout_run(
        graph,
        {"role": "Data Analyst", "location": "Bangalore"},
        thread_id="hitl-already-done",
    )
    assert completed.status == "completed"
    already_done = resume_scout_run(graph, thread_id="hitl-already-done", answers=["anything"])
    assert already_done.status == "error"
    assert "not paused" in (already_done.error or "")


def test_llm_assisted_validation_and_deterministic_safeguard_fallback() -> None:
    # Case 1: Permissive LLM claims "Engineer, Texas" is clear -> deterministic safeguard overrides it
    permissive_llm = _FakeStructuredLLM(
        ClarificationDecision(is_clear=True, questions=[], inferred_country_code="us", inferred_currency="USD")
    )
    graph_1 = build_scout_graph(checkpointer=MemorySaver(), llm=permissive_llm)
    res_1 = start_scout_run(graph_1, {"role": "Engineer", "location": "Texas"}, thread_id="llm-override-1")
    assert res_1.status == "interrupted"
    assert any("Deterministic safeguard enforced clarification" in w for w in res_1.state["warnings"])

    # Case 2: LLM raises provider error -> deterministic validation completes safely with warning
    failing_llm = _FakeStructuredLLM(RuntimeError("Simulated Gemini outage"))
    graph_2 = build_scout_graph(checkpointer=MemorySaver(), llm=failing_llm)
    res_2 = start_scout_run(
        graph_2,
        {"role": "Data Analyst", "location": "Bangalore"},
        thread_id="llm-error-fallback",
    )
    assert res_2.status == "completed"
    assert any("fallback triggered" in w.lower() for w in res_2.state["warnings"])


def test_streamlit_session_and_shared_memory_saver_persistence() -> None:
    saver_1 = get_shared_checkpointer()
    saver_2 = get_shared_checkpointer()
    assert saver_1 is saver_2

    graph_1 = get_shared_graph()
    graph_2 = get_shared_graph()
    assert graph_1 is graph_2

    session_state: dict[str, Any] = {}
    tid_first = ensure_session_thread_id(session_state)
    tid_rerun = ensure_session_thread_id(session_state)
    assert tid_first == tid_rerun

    tid_new = ensure_session_thread_id(session_state, force_new=True)
    assert tid_new != tid_first


def test_unknown_location_does_not_silently_default_to_us_and_prompts_country() -> None:
    # Verify _infer_geo_defaults never silently defaults unknown cities or false-matches "us" in "Columbus"
    assert graph_nodes._infer_geo_defaults("Zurich") == (None, None)
    assert graph_nodes._infer_geo_defaults("Columbus") == (None, None)
    assert graph_nodes._infer_geo_defaults("Bangalore") == ("in", "INR")

    saver = MemorySaver()
    graph = build_scout_graph(checkpointer=saver)
    tid = "hitl-unknown-country-zurich"

    paused = start_scout_run(
        graph,
        {"role": "Data Analyst", "location": "Zurich"},
        thread_id=tid,
    )
    assert paused.status == "interrupted"
    questions = paused.interrupt_payload["questions"]
    assert any("country" in q.lower() and "zurich" in q.lower() for q in questions)

    resumed = resume_scout_run(graph, thread_id=tid, answers=["Switzerland"])
    assert resumed.status == "completed"
    assert resumed.state["country_code"] == "ch"
    assert resumed.state["currency"] == "CHF"
    assert resumed.state["search_queries"][0]["country"] == "ch"


def test_explicit_country_always_takes_precedence_over_location_inference() -> None:
    # "London" alone infers "gb", but explicit country_code="ca" (London, Ontario) must win
    graph = build_scout_graph(checkpointer=MemorySaver())
    outcome = start_scout_run(
        graph,
        {"role": "Data Analyst", "location": "London", "country_code": "ca"},
        thread_id="explicit-country-ca",
    )
    assert outcome.status == "completed"
    assert outcome.state["country_code"] == "ca"
    assert outcome.state["currency"] == "CAD"
    assert outcome.state["search_queries"][0]["country"] == "ca"


def test_unrecognized_location_with_vague_country_answers_discloses_fallback() -> None:
    cfg = Settings(max_clarification_rounds=2, default_country_code="us", default_currency="USD")
    graph = build_scout_graph(checkpointer=MemorySaver(), settings=cfg)
    tid = "hitl-unknown-country-vague"

    r1 = start_scout_run(graph, {"role": "Data Analyst", "location": "Atlantis"}, thread_id=tid)
    assert r1.status == "interrupted"

    r2 = resume_scout_run(graph, thread_id=tid, answers=["idk"])
    assert r2.status == "interrupted"

    r3 = resume_scout_run(graph, thread_id=tid, answers=["not sure"])
    assert r3.status == "completed"
    assert r3.state["country_code"] == "us"
    assert r3.state["currency"] == "USD"
    assert any("explicitly falling back to default country='us'" in w for w in r3.state["warnings"])
    assert any("applied configured fallback country='us'" in a.lower() for a in r3.state["assumptions"])
