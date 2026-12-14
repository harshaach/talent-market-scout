"""LangGraph StateGraph builder with MemorySaver checkpointing."""

from functools import partial
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph

from app.config.settings import Settings, get_settings
from app.graph import nodes as default_nodes
from app.graph.routing import (
    route_after_deduplication,
    route_after_validate,
    route_after_validate_brief,
)
from app.graph.state import ScoutState
from app.services.jobs_service import JobsProvider


def build_scout_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    jobs_provider: JobsProvider | None = None,
    node_overrides: dict[str, Callable[..., dict[str, Any]]] | None = None,
):
    """Compile and return the Talent Market Scout StateGraph.

    Args:
        checkpointer: LangGraph checkpointer (defaults to a new MemorySaver).
            Callers like Streamlit should pass a cached MemorySaver instance so
            interrupted threads persist across script reruns.
        settings: Optional Settings override for testing or custom thresholds.
        llm: Optional BaseChatModel injection for deterministic/mocked tests.
        jobs_provider: Optional JobsProvider injection for mocked API tests.
        node_overrides: Optional node replacements for unit/integration tests.
    """
    cfg = settings or get_settings()
    overrides = node_overrides or {}
    saver = checkpointer if checkpointer is not None else MemorySaver()

    def _node(name: str, fallback_fn: Callable[..., dict[str, Any]]):
        return overrides.get(name, fallback_fn)

    builder = StateGraph(ScoutState)

    builder.add_node("intake_request", _node("intake_request", partial(default_nodes.intake_request, settings=cfg)))
    builder.add_node(
        "validate_request",
        _node("validate_request", partial(default_nodes.validate_request, settings=cfg, llm=llm)),
    )
    builder.add_node("clarify_request", _node("clarify_request", default_nodes.clarify_request))
    builder.add_node("plan_search", _node("plan_search", partial(default_nodes.plan_search, settings=cfg)))
    builder.add_node(
        "fetch_jobs",
        _node(
            "fetch_jobs",
            partial(default_nodes.fetch_jobs, settings=cfg, llm=llm, jobs_provider=jobs_provider),
        ),
    )
    builder.add_node("deduplicate_jobs", _node("deduplicate_jobs", default_nodes.deduplicate_jobs))
    builder.add_node("broaden_search", _node("broaden_search", partial(default_nodes.broaden_search, settings=cfg)))
    builder.add_node("analyse_market", _node("analyse_market", partial(default_nodes.analyse_market, settings=cfg)))
    builder.add_node("analyse_batch_worker", _node("analyse_batch_worker", default_nodes.analyse_batch_worker))
    builder.add_node(
        "merge_batch_analyses",
        _node("merge_batch_analyses", partial(default_nodes.merge_batch_analyses, settings=cfg)),
    )
    builder.add_node(
        "generate_brief",
        _node("generate_brief", partial(default_nodes.generate_brief, settings=cfg, llm=llm)),
    )
    builder.add_node(
        "validate_brief",
        _node("validate_brief", partial(default_nodes.validate_brief, settings=cfg)),
    )

    builder.add_edge(START, "intake_request")
    builder.add_edge("intake_request", "validate_request")

    builder.add_conditional_edges(
        "validate_request",
        partial(route_after_validate, settings=cfg),
        {
            "clarify_request": "clarify_request",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify_request", "validate_request")

    builder.add_edge("plan_search", "fetch_jobs")
    builder.add_edge("fetch_jobs", "deduplicate_jobs")

    builder.add_conditional_edges(
        "deduplicate_jobs",
        partial(route_after_deduplication, settings=cfg),
        ["broaden_search", "analyse_market", "analyse_batch_worker"],
    )
    builder.add_edge("broaden_search", "fetch_jobs")
    builder.add_edge("analyse_batch_worker", "merge_batch_analyses")
    builder.add_edge("analyse_market", "generate_brief")
    builder.add_edge("merge_batch_analyses", "generate_brief")
    builder.add_edge("generate_brief", "validate_brief")

    builder.add_conditional_edges(
        "validate_brief",
        partial(route_after_validate_brief, settings=cfg),
        {
            "generate_brief": "generate_brief",
            END: END,
        },
    )

    return builder.compile(checkpointer=saver)
