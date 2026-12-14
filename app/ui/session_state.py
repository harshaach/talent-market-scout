"""Streamlit persistence helpers ensuring MemorySaver, history store, and thread_id survive reruns."""

from collections.abc import MutableMapping
from typing import Any
from uuid import uuid4

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver

from app.config.settings import get_settings
from app.graph.builder import build_scout_graph
from app.services.history_store import SQLiteRunHistoryStore


@st.cache_resource
def get_shared_checkpointer() -> MemorySaver:
    """Return a single cached MemorySaver shared across all Streamlit reruns."""
    return MemorySaver()


@st.cache_resource
def get_shared_graph():
    """Return a single compiled StateGraph bound to the cached MemorySaver."""
    return build_scout_graph(
        checkpointer=get_shared_checkpointer(),
        settings=get_settings(),
    )


@st.cache_resource
def get_shared_history_store(db_path: str | None = None) -> SQLiteRunHistoryStore:
    """Return a cached SQLiteRunHistoryStore shared across Streamlit reruns."""
    cfg = get_settings()
    return SQLiteRunHistoryStore(db_path=db_path or cfg.run_history_db_path, settings=cfg)


def ensure_session_thread_id(
    session_state: MutableMapping[str, Any],
    force_new: bool = False,
) -> str:
    """Preserve an active thread_id across reruns unless starting a brand-new run."""
    if force_new or not session_state.get("thread_id"):
        session_state["thread_id"] = str(uuid4())
    return str(session_state["thread_id"])
