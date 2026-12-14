# Talent Market Scout Agent — Architecture Specification

## 1. Overview
The Talent Market Scout Agent is a stateful, human-in-the-loop **LangGraph `StateGraph`** application that transforms a hiring request into a structured, evidence-backed **Pydantic** talent market brief (`TalentMarketBrief`).

All mandatory assessment requirements take priority over UI polish or optional extras.

---

## 2. LangGraph StateGraph Topology

```text
START
  |
  v
intake_request
  |
  v
validate_request
  |
  +--[clarification_needed]--> clarify_request (interrupt() + MemorySaver)
  |                                   |
  |                            Command(resume=...)
  |                                   |
  |                                   +--> validate_request
  |
  +--[ready]-----------------> plan_search
                                      |
                                      v
                                  fetch_jobs (LLM tool-calling via @tool search_jobs_adzuna)
                                      |
                                      v
                               deduplicate_jobs
                                      |
          +--[insufficient & retries < 2]--> broaden_search --> fetch_jobs
          |
          +--[sufficient OR retries >= 2]--+
                                           |
                    +--[postings > 200]----+----[postings <= 200]--+
                    |                                              |
                    v                                              v
           dispatch_batches (Send API)                      analyse_market
                    |                                              |
                    v                                              |
           analyse_batch_worker (parallel)                         |
                    |                                              |
                    v                                              |
           merge_batch_analyses <----------------------------------+
                    |
                    v
             generate_brief (Pydantic structured output)
                    |
                    v
             validate_brief
                    |
                    +--[invalid & retries < 2]--> generate_brief (with validation feedback)
                    |
                    +--[valid OR fallback]------> END
```

---

## 3. Typed Graph State (`ScoutState`)
Defined in `app/graph/state.py` as a `TypedDict` keeping only graph-execution state:
- **Normalized Request:** `role`, `location`, `country_code`, `seniority`, `work_mode`, `currency`, `date_range`, `target_posting_count`.
- **HITL Clarification:** `request_is_clear`, `ambiguity_reasons`, `clarification_questions`, `clarification_answers`, `clarification_rounds`.
- **Search & Retrieval:** `search_plan`, `search_queries`, `executed_queries`, `raw_job_postings`, `deduplicated_postings`, `posting_count`, `search_retry_count`, `min_posting_threshold`, `insufficient_data_reason`.
- **Batching (>200 Postings):** `batch_results` (reducer-backed list from `Send` workers).
- **Analytics & Output:** `market_analysis`, `compensation_analysis`, `skills_analysis`, `structured_brief`, `brief_validation_attempts`, `brief_validation_error`.
- **Audit & Resilience:** `errors`, `warnings`, `run_notes` (reducer-backed append-only lists).

---

## 4. Key Architectural Refinements & Design Rules

### 4.1 Explicit Salary-Period Normalization (No Heuristic-Only Guessing)
- Salary normalization **never** relies solely on numerical magnitude heuristics (e.g., guessing `$120` is hourly and `$120,000` is annual without metadata).
- The normalizer inspects explicit salary-period metadata (`salary_period`, `salary_is_predicted`, structured API flags, or explicit description/title unit indicators such as `"per hour"`, `"/hr"`, `"hourly"`, `"per annum"`, `"/year"`, `"annual"`, `"per month"`, `"/month"`).
- Known periods are normalized to annual equivalents (`hourly * 2080`, `monthly * 12`) while preserving the raw period and conversion assumption in `run_notes`.
- **If the salary period cannot be established reliably, it is classified as `unknown` and excluded from annual compensation statistics** (reported transparently as unnormalized/excluded count rather than mixed into incompatible comparisons).
- Missing salaries are never coerced to `0`. Different currencies are never merged blindly; statistics are computed in the dominant/target currency with excluded currency counts noted.

### 4.2 Explainable, Evidence-Based Advertised Demand Signal & Hiring Outlook
- The LLM is **not** allowed to invent the `hiring_outlook` classification (`Favourable`, `Competitive`, `High Advertised Demand`, `Insufficient Data / Cannot Determine`) or `advertised_demand_signal` (`Low Advertised Demand`, `Moderate Advertised Demand`, `High Advertised Demand`, `Insufficient Data / Cannot Determine`) independently.
- A deterministic rule engine in `app/services/market_analysis.py` computes the `HiringOutlookDecision` from observable posting signals:
  - Total deduplicated posting volume vs. threshold
  - Posting recency (share of active postings aged >= 21 days or fresh <= 7 days)
  - Employer concentration (unique employers / HHI-style top-employer share)
  - Compensation transparency & spread
- **Explicit Evidence Limitation:** Every hiring outlook rationale explicitly states that **job-posting data measures employer demand and advertised openings only—it does not directly measure candidate supply, applicant volume, or offer acceptance rates**.

### 4.3 Configurable Heuristic Confidence Thresholds
- Confidence labels (`HIGH`, `MEDIUM`, `LOW`) are **configurable heuristic thresholds** in `app/config/settings.py` (`.env` overridable), **not** statistically validated guarantees.
- Confidence evaluation considers four dimensions:
  1. **Sample size** (`posting_count` and salary sample count `n`)
  2. **Data quality** (description completeness, unknown-period/currency exclusions)
  3. **Recency** (median posting age in days / share with valid `created` timestamps)
  4. **Coverage** (salary disclosure rate, employer metadata completeness)
- If posting volume is high but salary disclosure or recency is weak, compensation/demand insights are downgraded accordingly with explicit caveats.

### 4.4 True Batching for >200 Postings via LangGraph `Send`
- When `posting_count > BATCH_SIZE_THRESHOLD` (default `200`), `route_after_deduplication` fans out deterministic chunks (`BATCH_CHUNK_SIZE = 50`) using LangGraph's `Send("analyse_batch_worker", payload)`.
- Each worker processes a disjoint slice of deduplicated postings (computing per-chunk employer counts, location counts, recency buckets, skill presence sets, and salary samples).
- `merge_batch_analyses` aggregates worker outputs without double-counting (postings are partitioned cleanly by index after global deduplication) and preserves the exact `posting_count`.

### 4.5 Genuine LLM Tool Calling (`@tool`)
- `search_jobs_adzuna` is implemented with LangChain `@tool` and a Pydantic `args_schema`, bound to the LLM via `llm.bind_tools([search_jobs_adzuna])`.
- In `fetch_jobs`, the LLM reads the current `SearchPlan` step and emits real `AIMessage.tool_calls` which are executed via tool invocation (and verified in tests by asserting actual model `tool_calls` were produced and dispatched, never bypassed by direct hardcoded Python HTTP calls).
- The underlying `JobsProvider` interface in `app/services/jobs_service.py` keeps Adzuna replaceable and testable with fixtures.

### 4.6 Human-in-the-Loop & Streamlit Persistence
- `clarify_request` calls `interrupt()` before any side effects and resumes via `Command(resume=...)` on the same `thread_id`.
- A single `MemorySaver` instance (and compiled graph) is cached in Streamlit via `@st.cache_resource`, while `thread_id` and active UI step persist in `st.session_state` so Streamlit script reruns never orphan an interrupted checkpoint.
- Completed briefs are stored separately in SQLite (`app/services/history_store.py`), cleanly separated from `MemorySaver` graph state.
