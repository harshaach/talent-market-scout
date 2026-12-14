# Talent Market Scout Agent — Architecture & Design Write-Up

## 1. Project Overview
Talent Market Scout is an evidence-backed, human-in-the-loop (HITL) **LangGraph** agent for Joveo Customer Success Managers (CSMs) and recruiting teams. Given a hiring request (role, location, and optional country, seniority, work mode, employment type, currency, date window, and target posting count), it resolves ambiguity, retrieves and deduplicates job postings, computes deterministic demand, compensation, and skill metrics, and produces a validated JSON/Markdown brief grounded in posting evidence.

## 2. Architecture and Technology Stack
The Streamlit UI invokes the Python 3.11+ / 3.13 graph runner (`app/main.py`) in-process (no separate FastAPI tier):
- **Orchestration & State (`app/graph/`):** LangGraph `StateGraph` (`build_scout_graph`) over typed `ScoutState` and `BatchWorkerState` (`TypedDict`) with `operator.add` reducers on append-only logs (`executed_queries`, `search_attempts`, `raw_job_postings`, `batch_results`, `assumptions`, `errors`, `warnings`, `run_notes`).
- **Jobs & Tool Calling (`app/services/jobs_service.py`, `app/tools/adzuna_tool.py`):** `JobsProvider` ABC wraps `AdzunaJobsProvider` (`httpx` timeouts, country endpoints, pagination, `JobPosting` normalization); `@tool("search_jobs_adzuna", args_schema=AdzunaSearchInput)` binds via `model.bind_tools()`.
- **LLM & Briefs (`app/services/llm_factory.py`, `app/schemas/`, `app/services/report_service.py`):** `ChatGoogleGenerativeAI` via `Settings` (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`) populates `ClarificationDecision` and `TalentMarketBrief`, checked by `validate_and_ground_brief()` and rendered to JSON/Markdown.
- **UI & Storage (`app/ui/`, `app/services/history_store.py`):** Streamlit renders inputs, streaming stage updates, clarification forms, charts, and downloads. `@st.cache_resource` retains one `MemorySaver`, compiled graph, and `SQLiteRunHistoryStore` (`data/run_history.db`, parameterized SQL + secret redaction), while `st.session_state` preserves `thread_id`.

## 3. Workflow and Graph Design

```mermaid
flowchart TD
    U(["User Input"]) --> I["Intake (intake_request)"]
    I --> V["Validation (validate_request)"]
    V -->|"Ambiguous, rounds < 2"| H["HITL Clarification (clarify_request)"]
    H -->|"User Answer via Command(resume)"| V
    V -->|"Clear or round limit"| P["Search Planning (plan_search)"]
    P --> F["Adzuna Retrieval (fetch_jobs @tool)"]
    F --> D["Deduplication (deduplicate_jobs)"]
    D -->|"< threshold, retries < 2"| B["broaden_search"] --> F
    D -->|"<= 200 or max retries"| M["Market Analysis (analyse_market)"]
    D -->|"> 200 via Send()"| W["analyse_batch_worker -> merge_batch_analyses"]
    M --> R["Report Synthesis (generate_brief)"]
    W --> R
    R --> VB["Validation (validate_brief)"]
    VB -->|"Invalid, attempts < 2"| R
    VB -->|"Valid or fallback"| O(["JSON / Markdown Output"])
```

`intake_request` validates `HiringRequest` and infers country/currency only for recognized locations. `validate_request` runs LLM + deterministic ambiguity checks. `plan_search` builds primary and two broadening tiers; `fetch_jobs` executes a bounded (`<= 4` iterations) tool-calling loop with deterministic fallback; `deduplicate_jobs` removes duplicates by `(source_provider, source_id)`, normalized URL, and `(title, company, location)` fallback while logging `search_attempts`. Analytics compute a 4-stage compensation funnel (`disclosed` -> `parsed` -> `normalized` -> `excluded`), ~58 canonical skills (once per posting), heuristic confidence tags (`HIGH`/`MEDIUM`/`LOW`), and `HiringOutlook`, before `generate_brief` and `validate_brief` validate grounding rules (`supporting_postings_count <= total_postings`, `evidence_refs`, no unbacked salary bands).

## 4. Human-in-the-Loop (HITL)
When `route_after_validate` selects `clarify_request`, the node calls LangGraph `interrupt()` with 1–3 targeted questions before any side effects, saving state in `MemorySaver` under `thread_id`. `resume_scout_run()` verifies the checkpoint via `graph.get_state(config)` and resumes the same thread with `Command(resume=answers)` directly from `clarify_request` back to `validate_request` (without restarting `intake_request`). Answers update `role`, `location`, `seniority`, and `country_code`/`currency`; vague answers allow one follow-up before `max_clarification_rounds` (`2`) advances to `plan_search` with logged assumptions.

## 5. Failure Handling and Data Limitations
`AdzunaJobsProvider` enforces timeouts, bounded retries (`429`/`5xx`/timeouts), and immediate `AUTH_ERROR` failure on missing/`401`/`403` keys. Below `min_postings_threshold` (`15`), `broaden_search` executes at most `2` retries; `0` or `< 3` postings return `"Insufficient Data / Cannot Determine"`. LLM outages, timeouts, or exhausted retries (`max_brief_validation_retries = 2`) trigger `build_deterministic_brief()` (`deterministic_fallback`). Missing salaries remain `None` (never `0`), periods normalize strictly from explicit metadata/text (`annual`, `monthly * 12`, `hourly * 2080`), and `unknown` periods, invalid bounds, and mismatched currencies are excluded. `HiringOutlook` reports **advertised employer demand** (`advertised_demand_signal` + `classification`) and explicitly notes that postings do **not** measure candidate supply or applicant competition.

## 6. Future Improvements
- Replace in-memory `MemorySaver` with `SqliteSaver` or `PostgresSaver` so paused HITL checkpoints survive server restarts.
- Add LangGraph `Store` for cross-session CSM defaults and an optional second HITL approval gate on `SearchPlan`.
- Support additional `JobsProvider` connectors (e.g., Greenhouse/Lever) and a containerized FastAPI deployment tier.
