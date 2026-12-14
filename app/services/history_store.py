"""Persistent SQLite run-history repository (separate from LangGraph MemorySaver)."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any
from uuid import uuid4

from app.config.settings import Settings, get_settings

_SENSITIVE_KEYS = {
    "api_key",
    "app_id",
    "app_key",
    "gemini_api_key",
    "adzuna_app_id",
    "adzuna_app_key",
    "secret",
    "token",
    "password",
    "authorization",
}

_INLINE_SECRET_PATTERNS = (
    (re.compile(r"(app_key=)[^&\s\"']+", re.I), r"\1[REDACTED]"),
    (re.compile(r"(app_id=)[^&\s\"']+", re.I), r"\1[REDACTED]"),
    (re.compile(r"(api_key=)[^&\s\"']+", re.I), r"\1[REDACTED]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._-]+", re.I), r"\1[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_GOOGLE_KEY]"),
)


class HistoryStoreError(RuntimeError):
    """Raised when SQLite persistence fails and cannot recover."""


def sanitize_for_storage(value: Any, secret_values: list[str] | None = None) -> Any:
    """Recursively redact sensitive keys and credential strings before persistence."""
    secrets = [s for s in (secret_values or []) if s and len(s.strip()) >= 4 and "your_" not in s.lower()]

    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if str(k).lower() in _SENSITIVE_KEYS:
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = sanitize_for_storage(v, secrets)
        return cleaned

    if isinstance(value, list):
        return [sanitize_for_storage(item, secrets) for item in value]

    if isinstance(value, str):
        out = value
        for secret in secrets:
            out = out.replace(secret, "[REDACTED]")
        for pattern, replacement in _INLINE_SECRET_PATTERNS:
            out = pattern.sub(replacement, out)
        return out

    return value


class SQLiteRunHistoryStore:
    """SQLite storage for completed and interrupted Talent Market Scout runs."""

    def __init__(self, db_path: str | Path | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.db_path = str(db_path if db_path is not None else self.settings.run_history_db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        try:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            return conn
        except (sqlite3.Error, OSError) as exc:
            raise HistoryStoreError(f"Failed to connect to SQLite DB '{self.db_path}': {exc}") from exc

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS scout_runs (
                        run_id TEXT PRIMARY KEY,
                        thread_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        role TEXT,
                        location TEXT,
                        original_request_json TEXT NOT NULL,
                        clarification_questions_json TEXT NOT NULL,
                        clarification_answers_json TEXT NOT NULL,
                        search_queries_json TEXT NOT NULL,
                        search_retries INTEGER NOT NULL,
                        unique_postings_count INTEGER NOT NULL,
                        analysis_summary_json TEXT NOT NULL,
                        evidence_refs_json TEXT NOT NULL,
                        structured_brief_json TEXT,
                        markdown_brief TEXT,
                        brief_generation_mode TEXT,
                        errors_json TEXT NOT NULL,
                        warnings_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_scout_runs_thread_id ON scout_runs (thread_id)"
                )
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"Failed to initialize SQLite run history DB: {exc}") from exc

    def _secrets_list(self) -> list[str]:
        return [
            self.settings.gemini_api_key,
            self.settings.adzuna_app_id,
            self.settings.adzuna_app_key,
        ]

    def save_run(
        self,
        *,
        thread_id: str,
        status: str,
        state: dict[str, Any],
        interrupt_payload: dict[str, Any] | None = None,
        error: str | None = None,
        run_id: str | None = None,
    ) -> str:
        """Persist or update a run record using parameterized SQL with secret scrubbing."""
        secrets = self._secrets_list()
        now = datetime.now(timezone.utc).isoformat()

        existing = self.get_run_by_thread(thread_id) if thread_id else None
        active_run_id = run_id or (existing["run_id"] if existing else str(uuid4()))
        created_at = existing["created_at"] if existing else now

        questions = (
            state.get("clarification_questions_history")
            or state.get("clarification_questions")
            or (interrupt_payload.get("questions") if interrupt_payload else [])
            or []
        )
        answers = state.get("clarification_answers") or []
        executed_queries = state.get("executed_queries") or state.get("search_queries") or []
        market = state.get("market_analysis") or {}
        comp = state.get("compensation_analysis") or {}
        skills = state.get("skills_analysis") or {}
        evidence_refs = market.get("evidence_refs") or []

        analysis_summary = {
            "market_analysis": {k: v for k, v in market.items() if k != "evidence_refs"},
            "compensation_analysis": comp,
            "skills_analysis": skills,
            "hiring_outlook_decision": state.get("hiring_outlook_decision") or {},
        }

        errors_list = list(state.get("errors") or [])
        if error:
            errors_list.append(error)
        warnings_list = list(state.get("warnings") or [])

        structured_brief = state.get("structured_brief")
        markdown_brief = state.get("markdown_brief")

        # Sanitize every payload before JSON serialization
        orig_req_json = json.dumps(sanitize_for_storage(state.get("raw_request") or {}, secrets))
        questions_json = json.dumps(sanitize_for_storage(questions, secrets))
        answers_json = json.dumps(sanitize_for_storage(answers, secrets))
        queries_json = json.dumps(sanitize_for_storage(executed_queries, secrets))
        analysis_json = json.dumps(sanitize_for_storage(analysis_summary, secrets))
        evidence_json = json.dumps(sanitize_for_storage(evidence_refs, secrets))
        brief_json = (
            json.dumps(sanitize_for_storage(structured_brief, secrets))
            if structured_brief is not None
            else None
        )
        clean_markdown = sanitize_for_storage(markdown_brief, secrets) if markdown_brief else None
        errors_json = json.dumps(sanitize_for_storage(errors_list, secrets))
        warnings_json = json.dumps(sanitize_for_storage(warnings_list, secrets))

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO scout_runs (
                        run_id, thread_id, status, created_at, updated_at,
                        role, location, original_request_json,
                        clarification_questions_json, clarification_answers_json,
                        search_queries_json, search_retries, unique_postings_count,
                        analysis_summary_json, evidence_refs_json,
                        structured_brief_json, markdown_brief, brief_generation_mode,
                        errors_json, warnings_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        status = excluded.status,
                        updated_at = excluded.updated_at,
                        role = excluded.role,
                        location = excluded.location,
                        clarification_questions_json = excluded.clarification_questions_json,
                        clarification_answers_json = excluded.clarification_answers_json,
                        search_queries_json = excluded.search_queries_json,
                        search_retries = excluded.search_retries,
                        unique_postings_count = excluded.unique_postings_count,
                        analysis_summary_json = excluded.analysis_summary_json,
                        evidence_refs_json = excluded.evidence_refs_json,
                        structured_brief_json = excluded.structured_brief_json,
                        markdown_brief = excluded.markdown_brief,
                        brief_generation_mode = excluded.brief_generation_mode,
                        errors_json = excluded.errors_json,
                        warnings_json = excluded.warnings_json
                    """,
                    (
                        active_run_id,
                        thread_id,
                        status,
                        created_at,
                        now,
                        sanitize_for_storage(state.get("role"), secrets),
                        sanitize_for_storage(state.get("location"), secrets),
                        orig_req_json,
                        questions_json,
                        answers_json,
                        queries_json,
                        int(state.get("search_retry_count", 0)),
                        int(state.get("posting_count", 0)),
                        analysis_json,
                        evidence_json,
                        brief_json,
                        clean_markdown,
                        state.get("brief_generation_mode"),
                        errors_json,
                        warnings_json,
                    ),
                )
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"Failed to persist run '{active_run_id}': {exc}") from exc

        return active_run_id

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "thread_id": row["thread_id"],
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "role": row["role"],
            "location": row["location"],
            "original_request": json.loads(row["original_request_json"]),
            "clarification_questions": json.loads(row["clarification_questions_json"]),
            "clarification_answers": json.loads(row["clarification_answers_json"]),
            "search_queries": json.loads(row["search_queries_json"]),
            "search_retries": row["search_retries"],
            "unique_postings_count": row["unique_postings_count"],
            "analysis_summary": json.loads(row["analysis_summary_json"]),
            "evidence_refs": json.loads(row["evidence_refs_json"]),
            "structured_brief": (
                json.loads(row["structured_brief_json"]) if row["structured_brief_json"] else None
            ),
            "markdown_brief": row["markdown_brief"],
            "brief_generation_mode": row["brief_generation_mode"],
            "errors": json.loads(row["errors_json"]),
            "warnings": json.loads(row["warnings_json"]),
        }

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Retrieve a persisted run by run_id."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM scout_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                return self._row_to_dict(row) if row else None
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"Failed to retrieve run '{run_id}': {exc}") from exc

    def get_run_by_thread(self, thread_id: str) -> dict[str, Any] | None:
        """Retrieve the most recent run record for a given thread_id."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM scout_runs WHERE thread_id = ? ORDER BY updated_at DESC LIMIT 1",
                    (thread_id,),
                ).fetchone()
                return self._row_to_dict(row) if row else None
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"Failed to retrieve thread '{thread_id}': {exc}") from exc

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent runs ordered newest first."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM scout_runs ORDER BY updated_at DESC LIMIT ?",
                    (max(1, limit),),
                ).fetchall()
                return [self._row_to_dict(r) for r in rows]
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"Failed to list runs: {exc}") from exc
