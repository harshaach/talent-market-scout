"""Application runner and HITL thread/checkpoint lifecycle management."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.config.settings import Settings, get_settings
from app.graph.builder import build_scout_graph
from app.services.history_store import HistoryStoreError, SQLiteRunHistoryStore, sanitize_for_storage


@dataclass
class ScoutRunResult:
    """Structured outcome returned by start_run and resume_run."""

    status: Literal["interrupted", "completed", "error"]
    thread_id: str
    interrupt_payload: dict[str, Any] | None = None
    state: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    run_id: str | None = None


def _extract_interrupt_payload(graph: Any, config: dict[str, Any], raw_result: dict[str, Any]) -> dict[str, Any] | None:
    """Extract active interrupt payload from graph snapshot or invoke output."""
    snapshot = graph.get_state(config)
    if snapshot and getattr(snapshot, "interrupts", None):
        first = snapshot.interrupts[0]
        value = getattr(first, "value", first)
        return value if isinstance(value, dict) else {"value": value}

    interrupts = raw_result.get("__interrupt__") if isinstance(raw_result, dict) else None
    if interrupts:
        first = interrupts[0]
        value = getattr(first, "value", first)
        return value if isinstance(value, dict) else {"value": value}

    return None


def create_default_runner_graph(settings: Settings | None = None) -> tuple[Any, MemorySaver]:
    """Create a compiled graph paired with a MemorySaver checkpointer."""
    saver = MemorySaver()
    graph = build_scout_graph(checkpointer=saver, settings=settings or get_settings())
    return graph, saver


def _persist_history_safely(
    history_store: SQLiteRunHistoryStore | None,
    outcome: ScoutRunResult,
) -> ScoutRunResult:
    if history_store is None:
        return outcome
    try:
        outcome.run_id = history_store.save_run(
            thread_id=outcome.thread_id,
            status=outcome.status,
            state=outcome.state,
            interrupt_payload=outcome.interrupt_payload,
            error=outcome.error,
        )
    except HistoryStoreError as exc:
        outcome.state.setdefault("warnings", [])
        if isinstance(outcome.state["warnings"], list):
            outcome.state["warnings"].append(f"Run history persistence warning: {exc}")
    return outcome


def _safe_error_message(exc: Exception, settings: Settings | None = None) -> str:
    cfg = settings or get_settings()
    secrets = [cfg.gemini_api_key, cfg.adzuna_app_id, cfg.adzuna_app_key]
    return str(sanitize_for_storage(f"{type(exc).__name__}: {exc}", secrets))


def get_checkpoint_status(graph: Any, thread_id: str) -> tuple[bool, dict[str, Any] | None]:
    """Check whether a thread_id has an active paused interrupt checkpoint in MemorySaver."""
    if not thread_id:
        return False, None
    try:
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    except Exception:
        return False, None
    if snapshot is None or not getattr(snapshot, "values", None):
        return False, None
    if getattr(snapshot, "interrupts", None):
        first = snapshot.interrupts[0]
        val = getattr(first, "value", first)
        return True, (val if isinstance(val, dict) else {"value": val})
    return False, None


def _run_graph_with_optional_stream(
    graph: Any,
    input_payload: Any,
    config: dict[str, Any],
    on_progress: Callable[[str], None] | None,
) -> dict[str, Any]:
    if on_progress is None:
        return graph.invoke(input_payload, config=config)

    last_chunk: dict[str, Any] = {}
    for chunk in graph.stream(input_payload, config=config, stream_mode="updates"):
        if isinstance(chunk, dict):
            last_chunk = chunk
            for node_name in chunk:
                if node_name != "__interrupt__":
                    on_progress(str(node_name))
    return last_chunk


def start_scout_run(
    graph: Any,
    raw_request: dict[str, Any],
    thread_id: str | None = None,
    history_store: SQLiteRunHistoryStore | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ScoutRunResult:
    """Start a new Talent Market Scout graph execution."""
    active_thread_id = thread_id or str(uuid4())
    config = {"configurable": {"thread_id": active_thread_id}}

    try:
        result = _run_graph_with_optional_stream(
            graph, {"raw_request": raw_request}, config, on_progress
        )
    except Exception as exc:
        outcome = ScoutRunResult(
            status="error",
            thread_id=active_thread_id,
            state={"raw_request": raw_request},
            error=f"Failed to execute agent run: {_safe_error_message(exc)}",
        )
        return _persist_history_safely(history_store, outcome)

    payload = _extract_interrupt_payload(graph, config, result)
    snapshot = graph.get_state(config)
    values = dict(snapshot.values) if snapshot and snapshot.values else dict(result)

    if payload is not None:
        outcome = ScoutRunResult(
            status="interrupted",
            thread_id=active_thread_id,
            interrupt_payload=payload,
            state=values,
        )
        return _persist_history_safely(history_store, outcome)

    outcome = ScoutRunResult(
        status="completed",
        thread_id=active_thread_id,
        state=values,
    )
    return _persist_history_safely(history_store, outcome)


def resume_scout_run(
    graph: Any,
    thread_id: str,
    answers: Any,
    history_store: SQLiteRunHistoryStore | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ScoutRunResult:
    """Resume an interrupted graph execution on the exact same thread_id."""
    if not thread_id or not str(thread_id).strip():
        return ScoutRunResult(
            status="error",
            thread_id="",
            error="Missing thread_id: cannot resume an unspecified execution.",
        )

    config = {"configurable": {"thread_id": thread_id}}
    try:
        snapshot = graph.get_state(config)
    except Exception as exc:
        return ScoutRunResult(
            status="error",
            thread_id=thread_id,
            error=f"Unable to load checkpoint for thread '{thread_id}': {_safe_error_message(exc)}",
        )

    if snapshot is None or not getattr(snapshot, "values", None):
        return ScoutRunResult(
            status="error",
            thread_id=thread_id,
            error=(
                f"No checkpoint found for thread_id '{thread_id}'. "
                "The session may have expired or been reset; please start a new run."
            ),
        )

    if not getattr(snapshot, "interrupts", None) and not getattr(snapshot, "next", None):
        return ScoutRunResult(
            status="error",
            thread_id=thread_id,
            state=dict(snapshot.values),
            error=f"Thread '{thread_id}' is not paused for clarification.",
        )

    try:
        result = _run_graph_with_optional_stream(
            graph, Command(resume=answers), config, on_progress
        )
    except Exception as exc:
        outcome = ScoutRunResult(
            status="error",
            thread_id=thread_id,
            state=dict(snapshot.values),
            error=f"Failed to resume thread '{thread_id}': {_safe_error_message(exc)}",
        )
        return _persist_history_safely(history_store, outcome)

    payload = _extract_interrupt_payload(graph, config, result)
    updated_snapshot = graph.get_state(config)
    values = dict(updated_snapshot.values) if updated_snapshot and updated_snapshot.values else dict(result)

    if payload is not None:
        outcome = ScoutRunResult(
            status="interrupted",
            thread_id=thread_id,
            interrupt_payload=payload,
            state=values,
        )
        return _persist_history_safely(history_store, outcome)

    outcome = ScoutRunResult(
        status="completed",
        thread_id=thread_id,
        state=values,
    )
    return _persist_history_safely(history_store, outcome)
