"""Streamlit UI for the Talent Market Scout Agent."""

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/ui/streamlit_app.py`
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config.settings import get_settings
from app.main import (
    ScoutRunResult,
    get_checkpoint_status,
    resume_scout_run,
    start_scout_run,
)
from app.schemas.report import TalentMarketBrief
from app.services.history_store import HistoryStoreError, SQLiteRunHistoryStore, sanitize_for_storage
from app.services.report_service import render_brief_json, render_brief_markdown
from app.ui.session_state import (
    ensure_session_thread_id,
    get_shared_graph,
    get_shared_history_store,
)

_NODE_TO_STAGE: list[tuple[str, str, str]] = [
    ("validate_request", "1. Validating request", "validate_request"),
    ("plan_search", "2. Planning searches", "plan_search"),
    ("fetch_jobs", "3. Fetching job postings", "fetch_jobs"),
    ("deduplicate_jobs", "4. Deduplicating postings", "deduplicate_jobs"),
    ("broaden_search", "5. Broadening search, if needed", "broaden_search"),
    ("analyse_market", "6. Analysing market data", "analyse_market"),
    ("generate_brief", "7. Generating the market brief", "generate_brief"),
    ("validate_brief", "8. Validating and saving the report", "validate_brief"),
]

_COUNTRY_OPTIONS = [
    "Auto-detect from location",
    "us",
    "in",
    "gb",
    "ca",
    "au",
    "de",
    "fr",
    "nl",
    "sg",
    "nz",
    "za",
    "ch",
    "ie",
    "es",
    "it",
]


def _get_active_graph() -> Any:
    override = st.session_state.get("_test_graph")
    return override if override is not None else get_shared_graph()


def _get_active_history_store() -> SQLiteRunHistoryStore | None:
    override = st.session_state.get("_test_history_store")
    if override is not None:
        return override
    try:
        return get_shared_history_store()
    except HistoryStoreError as exc:
        st.warning(f"Run history database unavailable: {exc}")
        return None


def _compute_stage_statuses(
    executed_nodes: set[str],
    status: str | None,
    state: dict[str, Any],
) -> list[tuple[str, str]]:
    """Derive truthful stage statuses from observed node completions and state."""
    ran_analysis = (
        "analyse_market" in executed_nodes
        or "merge_batch_analyses" in executed_nodes
        or bool(state.get("market_analysis"))
    )
    ran_broaden = "broaden_search" in executed_nodes or state.get("search_retry_count", 0) > 0
    ran_plan = "plan_search" in executed_nodes or bool(state.get("search_plan"))
    ran_fetch = "fetch_jobs" in executed_nodes or bool(state.get("executed_queries"))
    ran_dedup = "deduplicate_jobs" in executed_nodes or "posting_count" in state
    ran_gen = "generate_brief" in executed_nodes or bool(state.get("structured_brief"))
    ran_val_brief = "validate_brief" in executed_nodes or (
        status == "completed" and bool(state.get("structured_brief"))
    )

    if status == "interrupted":
        return [
            ("1. Validating request", "Paused for user clarification"),
            ("2. Planning searches", "Pending"),
            ("3. Fetching job postings", "Pending"),
            ("4. Deduplicating postings", "Pending"),
            ("5. Broadening search, if needed", "Pending"),
            ("6. Analysing market data", "Pending"),
            ("7. Generating the market brief", "Pending"),
            ("8. Validating and saving the report", "Pending"),
        ]

    return [
        ("1. Validating request", "Completed" if (ran_plan or "validate_request" in executed_nodes) else "Pending"),
        ("2. Planning searches", "Completed" if ran_plan else "Pending"),
        ("3. Fetching job postings", "Completed" if ran_fetch else "Pending"),
        ("4. Deduplicating postings", "Completed" if ran_dedup else "Pending"),
        (
            "5. Broadening search, if needed",
            f"Executed ({state.get('search_retry_count', 0)} retry)"
            if ran_broaden
            else ("Not needed" if ran_analysis else "Pending"),
        ),
        ("6. Analysing market data", "Completed" if ran_analysis else "Pending"),
        ("7. Generating the market brief", "Completed" if ran_gen else "Pending"),
        ("8. Validating and saving the report", "Completed" if ran_val_brief else "Pending"),
    ]


def _render_progress_summary(outcome: ScoutRunResult, executed_nodes: set[str]) -> None:
    state = outcome.state or {}
    st.subheader("Run Progress & Retrieval Summary")

    raw_count = len(state.get("raw_job_postings") or [])
    unique_count = state.get("posting_count", 0)
    search_attempts = len(state.get("executed_queries") or [])
    retries = state.get("search_retry_count", 0)
    broadened_label = f"Yes ({retries} retry)" if retries > 0 else "No"
    brief_mode = state.get("brief_generation_mode")
    mode_label = (
        "LLM Synthesized"
        if brief_mode == "llm_synthesized"
        else ("Deterministic Fallback" if brief_mode == "deterministic_fallback" else "Pending")
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Postings Retrieved", raw_count)
    c2.metric("Unique Postings", unique_count)
    c3.metric("Search Attempts", search_attempts)
    c4.metric("Broadened Search", broadened_label)
    c5.metric("Report Mode", mode_label)

    with st.expander("Pipeline Stages", expanded=(outcome.status == "interrupted")):
        for label, stage_state in _compute_stage_statuses(executed_nodes, outcome.status, state):
            st.write(f"- **{label}:** {stage_state}")


def _render_clarification_panel(
    outcome: ScoutRunResult,
    graph: Any,
    history_store: SQLiteRunHistoryStore | None,
) -> None:
    payload = outcome.interrupt_payload or {}
    questions: list[str] = payload.get("questions") or []
    reasons: list[str] = payload.get("ambiguity_reasons") or []
    round_num = payload.get("round", 1)

    st.subheader("Clarification Needed")
    st.info(
        f"Execution paused on thread `{outcome.thread_id}` (Round {round_num}). "
        "Please answer the targeted questions below to resume the same run."
    )
    if reasons:
        st.caption("Why clarification was requested: " + " | ".join(reasons))

    with st.form(key=f"clarification_form_{outcome.thread_id}_{round_num}"):
        answers: list[str] = []
        for idx, question in enumerate(questions):
            ans = st.text_input(
                f"Q{idx + 1}: {question}",
                key=f"clarify_input_{outcome.thread_id}_{round_num}_{idx}",
            )
            answers.append(ans)
        submitted = st.form_submit_button("Resume Market Scout", type="primary")

    if submitted:
        executed_nodes: set[str] = set(st.session_state.get("executed_nodes") or [])
        with st.status("Resuming Talent Market Scout...", expanded=True) as status_box:
            def _on_node(node_name: str) -> None:
                executed_nodes.add(node_name)
                status_box.write(f"Completed step: `{node_name}`")

            resumed = resume_scout_run(
                graph,
                thread_id=outcome.thread_id,
                answers=answers,
                history_store=history_store,
                on_progress=_on_node,
            )
            status_box.update(
                label="Clarification resumed" if resumed.status != "error" else "Resume failed",
                state="complete" if resumed.status == "completed" else "running",
            )
        st.session_state["active_run"] = resumed
        st.session_state["executed_nodes"] = list(executed_nodes)
        st.rerun()


def _render_completed_report(
    brief_dict: dict[str, Any],
    analysis_state: dict[str, Any],
    brief_mode: str | None,
    thread_id: str,
) -> None:
    brief = TalentMarketBrief.model_validate(brief_dict)
    markdown_text = render_brief_markdown(brief, generation_mode=brief_mode)
    json_text = render_brief_json(brief)

    if brief_mode == "deterministic_fallback":
        st.warning(
            "**Deterministic Fallback Report:** Generated directly from verified market statistics "
            "because LLM synthesis was unavailable or failed validation."
        )

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        label="Download Report (JSON)",
        data=json_text,
        file_name=f"talent_market_brief_{thread_id[:8]}.json",
        mime="application/json",
    )
    dl2.download_button(
        label="Download Report (Markdown)",
        data=markdown_text,
        file_name=f"talent_market_brief_{thread_id[:8]}.md",
        mime="text/markdown",
    )

    st.subheader("Executive Summary")
    st.write(brief.summary)

    st.subheader("Hiring Outlook")
    outlook = brief.hiring_outlook
    signal_label = outlook.advertised_demand_signal or outlook.classification
    st.markdown(
        f"**Advertised Demand Signal:** `{signal_label}` | **Outlook Category:** `{outlook.classification}`"
    )
    st.write(outlook.reason)
    if outlook.evidence_basis:
        st.caption("Evidence basis: " + "; ".join(outlook.evidence_basis))
    st.info(outlook.supply_limitation_note)

    market = analysis_state.get("market_analysis") or {}
    comp = analysis_state.get("compensation_analysis") or {}
    skills = analysis_state.get("skills_analysis") or {}

    st.subheader("Demand & Volume")
    d1, d2, d3 = st.columns(3)
    d1.metric("Analysed Postings", brief.run_notes.postings_analysed)
    d2.metric("Unique Employers", market.get("unique_employers", 0))
    median_age = market.get("median_age_days")
    d3.metric("Median Posting Age", f"{median_age} days" if median_age is not None else "N/A")

    top_employers = market.get("top_employers") or []
    location_dist = market.get("location_distribution") or []
    col_emp, col_loc = st.columns(2)
    with col_emp:
        st.markdown("**Top Hiring Employers**")
        if top_employers:
            emp_df = pd.DataFrame(top_employers)
            st.bar_chart(emp_df.set_index("name")["count"])
            st.dataframe(emp_df, hide_index=True, use_container_width=True)
        else:
            st.caption("No employer data available.")
    with col_loc:
        st.markdown("**Location Distribution**")
        if location_dist:
            st.dataframe(pd.DataFrame(location_dist), hide_index=True, use_container_width=True)
        else:
            st.caption("No location breakdown available.")

    st.subheader("Compensation")
    if comp:
        currency = comp.get("currency", "USD")
        comp_status = comp.get("status", "unavailable")
        total_p = comp.get("total_postings", brief.run_notes.postings_analysed)
        disclosed_n = comp.get("disclosed_salary_count", 0)
        parsed_n = comp.get("parsed_salary_count", disclosed_n)
        disclosed_pct = comp.get("disclosed_percentage", 0.0)
        valid_n = comp.get("normalized_salary_count", comp.get("valid_sample_count", 0))
        excluded_n = comp.get(
            "total_excluded_count",
            comp.get("excluded_invalid_amount_count", 0)
            + comp.get("excluded_unknown_period_count", 0)
            + comp.get("excluded_currency_mismatch_count", 0),
        )
        med = comp.get("median_salary")
        p25, p75 = comp.get("p25_salary"), comp.get("p75_salary")

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Salary Disclosures", f"{disclosed_n} / {total_p} ({disclosed_pct}%)")
        f2.metric("Parsed Salaries", parsed_n)
        f3.metric("Valid Normalized Samples", valid_n)
        f4.metric("Excluded Salaries", excluded_n)

        m1, m2 = st.columns(2)
        if comp_status == "available" and valid_n >= 2:
            m1.metric("Median (Annual Eq.)", f"{currency} {med:,.0f}" if med is not None else "Unavailable")
            m2.metric(
                "Middle 50% (P25–P75)",
                f"{currency} {p25:,.0f}–{p75:,.0f}" if p25 is not None and p75 is not None else "Unavailable",
            )
        elif comp_status == "limited_single_sample" and valid_n == 1:
            m1.metric("Median (Annual Eq.)", "Insufficient (1 sample)")
            m2.metric("Middle 50% (P25–P75)", "Unavailable")
            if med is not None:
                st.info(
                    f"Single observed normalized salary: **{currency} {med:,.0f}/yr** — "
                    "insufficient for a reliable market benchmark."
                )
        else:
            m1.metric("Median (Annual Eq.)", "Unavailable")
            m2.metric("Middle 50% (P25–P75)", "Unavailable")
            st.info(
                f"Compensation benchmarks are unavailable because **{valid_n} normalized sample(s)** "
                f"remained out of **{disclosed_n}** disclosed ({parsed_n} parsed, {excluded_n} excluded)."
            )

        for reason in comp.get("exclusion_reasons") or []:
            st.caption(f"Exclusion / coverage note: {reason}")
        if not comp.get("exclusion_reasons") and comp.get("excluded_unknown_period_count", 0) > 0:
            st.caption(
                f"Excluded {comp['excluded_unknown_period_count']} salary posting(s) with unknown pay period."
            )
    else:
        st.caption("Compensation breakdown unavailable.")

    st.subheader("Top Skills")
    observed_skills = skills.get("observed_skills") or []
    if observed_skills:
        skills_df = pd.DataFrame(observed_skills)
        st.bar_chart(skills_df.head(10).set_index("skill")["posting_count"])
        st.dataframe(skills_df, hide_index=True, use_container_width=True)
    else:
        st.caption("No canonical skills observed in the available job descriptions.")
    inferred_cats = skills.get("inferred_categories") or []
    if inferred_cats:
        st.caption(
            "Inferred skill categories: "
            + " | ".join(f"{c['category']}: {', '.join(c['skills'])}" for c in inferred_cats)
        )

    st.subheader("Market Insights")
    for idx, insight in enumerate(brief.insights, start=1):
        st.markdown(
            f"**{idx}. [{insight.confidence}]** {insight.finding} "
            f"*(Supporting postings: {insight.supporting_postings_count})*"
        )
        if insight.evidence_refs:
            st.caption("Evidence: " + ", ".join(insight.evidence_refs))

    st.subheader("Recommendations")
    st.markdown(f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}")
    st.markdown(f"- **Suggested Salary Band:** {brief.recommendations.suggested_salary_band}")
    st.markdown(
        "- **Top Skills to Emphasize:** "
        + (", ".join(brief.recommendations.top_skills_to_emphasize) or "Unavailable")
    )
    if brief.recommendations.rationale:
        st.caption(brief.recommendations.rationale)

    st.subheader("Data Limitations & Assumptions")
    if brief.run_notes.data_limitations:
        for lim in brief.run_notes.data_limitations:
            st.write(f"- {lim}")
    else:
        st.caption("No additional limitations reported.")
    if brief.run_notes.assumptions:
        st.markdown("**Assumptions**")
        for a in brief.run_notes.assumptions:
            st.write(f"- {a}")

    with st.expander("Run Notes & Evidence Links", expanded=False):
        if brief.run_notes.search_attempt_details:
            st.markdown("**Search Attempts & Broadening Filter Changes**")
            for att in brief.run_notes.search_attempt_details:
                changes = "; ".join(att.get("filter_changes") or []) or "none"
                st.write(
                    f"- Attempt {att.get('attempt', 0)} ({att.get('phase', 'initial')}): "
                    f"{att.get('raw_fetched_in_attempt', 0)} raw fetched, "
                    f"{att.get('cumulative_unique_postings', 0)} cumulative unique — filters: {changes}"
                )
        st.json(brief.run_notes.model_dump())
        refs = market.get("evidence_refs") or []
        if refs:
            st.markdown("**Sample Posting Links**")
            for ref in refs:
                if ref.get("url"):
                    st.markdown(f"- [{ref.get('title')} — {ref.get('company')}]({ref['url']})")


def _render_history_tab(
    graph: Any,
    history_store: SQLiteRunHistoryStore | None,
) -> None:
    st.subheader("Previous Runs")
    if history_store is None:
        st.info("Run history store is currently unavailable.")
        return

    if st.session_state.get("history_notice"):
        st.warning(st.session_state["history_notice"])

    try:
        runs = history_store.list_runs(limit=25)
    except HistoryStoreError as exc:
        st.error(f"Could not load run history: {exc}")
        return

    if not runs:
        st.caption("No runs recorded yet. Submit a hiring request in the Market Scout tab.")
        return

    for run in runs:
        role = run.get("role") or (run.get("original_request") or {}).get("role", "Unknown Role")
        loc = run.get("location") or (run.get("original_request") or {}).get("location", "Unknown Location")
        status = run.get("status", "unknown")
        count = run.get("unique_postings_count", 0)
        ts = run.get("updated_at", "")[:19].replace("T", " ")

        with st.container(border=True):
            c1, c2, c3 = st.columns([4, 2, 2])
            c1.markdown(f"**{role}** — {loc}")
            c1.caption(f"Run `{run['run_id'][:8]}` | Thread `{run['thread_id'][:8]}` | Updated: {ts} UTC")
            c2.markdown(f"Status: `{status}`\n\nPostings: **{count}**")

            if status == "interrupted":
                if c3.button("Resume Run", key=f"hist_resume_{run['run_id']}"):
                    has_ckpt, payload = get_checkpoint_status(graph, run["thread_id"])
                    if has_ckpt and payload is not None:
                        st.session_state["thread_id"] = run["thread_id"]
                        st.session_state["active_run"] = ScoutRunResult(
                            status="interrupted",
                            thread_id=run["thread_id"],
                            interrupt_payload=payload,
                            state={
                                "raw_request": run.get("original_request") or {},
                                "role": role,
                                "location": loc,
                                "clarification_questions": run.get("clarification_questions") or [],
                            },
                            run_id=run["run_id"],
                        )
                        st.session_state["history_notice"] = None
                        st.rerun()
                    else:
                        st.session_state["history_notice"] = (
                            f"Checkpoint for interrupted run '{run['thread_id'][:8]}' is missing or expired "
                            "(e.g., server restarted). Please submit a new search."
                        )
                        st.rerun()
            elif run.get("structured_brief"):
                if c3.button("Open Report", key=f"hist_open_{run['run_id']}"):
                    analysis = run.get("analysis_summary") or {}
                    market_summary = dict(analysis.get("market_analysis") or {})
                    market_summary["evidence_refs"] = run.get("evidence_refs") or []
                    st.session_state["active_run"] = ScoutRunResult(
                        status="completed",
                        thread_id=run["thread_id"],
                        run_id=run["run_id"],
                        state={
                            "role": role,
                            "location": loc,
                            "posting_count": count,
                            "executed_queries": run.get("search_queries") or [],
                            "search_retry_count": run.get("search_retries", 0),
                            "brief_generation_mode": run.get("brief_generation_mode"),
                            "market_analysis": market_summary,
                            "compensation_analysis": analysis.get("compensation_analysis") or {},
                            "skills_analysis": analysis.get("skills_analysis") or {},
                            "structured_brief": run["structured_brief"],
                            "markdown_brief": run.get("markdown_brief"),
                        },
                    )
                    st.session_state["history_notice"] = None
                    st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Talent Market Scout",
        page_icon="🧭",
        layout="wide",
    )

    cfg = get_settings()
    graph = _get_active_graph()
    history_store = _get_active_history_store()

    st.title("Talent Market Scout")
    st.markdown(
        "Evidence-backed talent market research agent for Joveo CSMs and recruiting teams. "
        "Converts a hiring request into demand, compensation, and skills intelligence."
    )

    cred_col1, cred_col2 = st.columns(2)
    cred_col1.caption(
        "Adzuna API: **Configured**"
        if cfg.has_adzuna_credentials()
        else "Adzuna API: **Not configured** (live search disabled until `.env` credentials are added)"
    )
    cred_col2.caption(
        f"Gemini LLM ({cfg.gemini_model}): **Configured**"
        if cfg.has_gemini_credentials()
        else "Gemini LLM: **Not configured** (deterministic fallback mode active)"
    )

    tab_scout, tab_history = st.tabs(["Market Scout", "Run History"])

    with tab_scout:
        with st.form("hiring_request_form"):
            col_a, col_b, col_c = st.columns([2, 2, 1])
            role = col_a.text_input("Role / Job Title *", placeholder="e.g., Data Analyst")
            location = col_b.text_input("Location *", placeholder="e.g., Bangalore or Austin, TX")
            country_choice = col_c.selectbox(
                "Country",
                _COUNTRY_OPTIONS,
                index=0,
                help="Select explicitly or leave on Auto-detect (unrecognized locations will ask via HITL clarification).",
            )

            col_d, col_e, col_f, col_g, col_h = st.columns(5)
            seniority = col_d.selectbox(
                "Seniority",
                ["Any", "Junior", "Mid-level", "Senior", "Lead", "Staff", "Principal"],
            )
            work_mode = col_e.selectbox("Work Mode", ["Any", "remote", "hybrid", "onsite"])
            employment_type = col_f.selectbox(
                "Employment Type",
                ["Any", "full_time", "part_time", "contract", "permanent"],
            )
            currency = col_g.selectbox(
                "Currency",
                ["Auto", "USD", "INR", "GBP", "EUR", "CAD", "AUD", "SGD"],
            )
            date_range_days = col_h.selectbox("Date Range (days)", [7, 14, 30, 60, 90], index=2)

            target_posting_count = st.number_input(
                "Target Posting Count",
                min_value=5,
                max_value=300,
                value=cfg.default_target_postings,
                step=5,
            )
            submitted = st.form_submit_button("Run Market Scout", type="primary")

        if submitted:
            if not role.strip() or not location.strip():
                st.error("Please enter both a job role and a location before running.")
            else:
                new_tid = ensure_session_thread_id(st.session_state, force_new=True)
                raw_request = {
                    "role": role.strip(),
                    "location": location.strip(),
                    "country_code": None if country_choice == "Auto-detect from location" else country_choice,
                    "seniority": None if seniority == "Any" else seniority,
                    "work_mode": None if work_mode == "Any" else work_mode,
                    "employment_type": None if employment_type == "Any" else employment_type,
                    "currency": None if currency == "Auto" else currency,
                    "date_range_days": int(date_range_days),
                    "target_posting_count": int(target_posting_count),
                }
                executed_nodes: set[str] = set()
                with st.status("Running Talent Market Scout...", expanded=True) as status_box:
                    def _on_node(node_name: str) -> None:
                        executed_nodes.add(node_name)
                        status_box.write(f"Completed step: `{node_name}`")

                    outcome = start_scout_run(
                        graph,
                        raw_request=raw_request,
                        thread_id=new_tid,
                        history_store=history_store,
                        on_progress=_on_node,
                    )
                    status_box.update(
                        label=(
                            "Paused for clarification"
                            if outcome.status == "interrupted"
                            else ("Completed" if outcome.status == "completed" else "Run failed")
                        ),
                        state="complete" if outcome.status != "error" else "error",
                    )
                st.session_state["active_run"] = outcome
                st.session_state["executed_nodes"] = list(executed_nodes)

        active_run: ScoutRunResult | None = st.session_state.get("active_run")
        if active_run is not None:
            executed_set = set(st.session_state.get("executed_nodes") or [])
            _render_progress_summary(active_run, executed_set)

            if active_run.status == "error" and active_run.error:
                secrets = [cfg.gemini_api_key, cfg.adzuna_app_id, cfg.adzuna_app_key]
                st.error(sanitize_for_storage(active_run.error, secrets))
            elif active_run.status == "interrupted":
                _render_clarification_panel(active_run, graph, history_store)
            elif active_run.status == "completed":
                brief_dict = active_run.state.get("structured_brief")
                if brief_dict:
                    if active_run.state.get("errors"):
                        st.warning(
                            "Run completed with warnings/errors: "
                            + " | ".join(active_run.state["errors"])
                        )
                    _render_completed_report(
                        brief_dict=brief_dict,
                        analysis_state=active_run.state,
                        brief_mode=active_run.state.get("brief_generation_mode"),
                        thread_id=active_run.thread_id,
                    )

    with tab_history:
        _render_history_tab(graph, history_store)


if __name__ == "__main__":
    main()
