# Talent Market Scout Agent

An evidence-backed, human-in-the-loop **LangGraph** AI agent built for Joveo Customer Success Managers (CSMs) and recruiting teams. It transforms a hiring request (role, location, and optional filters) into a structured **Pydantic** talent market intelligence brief covering demand, compensation, skills, advertised demand signal, recommendations, and traceable evidence.

---

## Key Capabilities
- **LangGraph** `StateGraph` Orchestration: Explicit typed state (`ScoutState`), conditional routing, bounded retry loops (`MAX_SEARCH_RETRIES=2`), and parallel `Send()` batching when postings exceed `200`.
- **Human-in-the-Loop (HITL) Clarification:** Detects ambiguous requests (e.g., `"Engineer, Texas"`) or unrecognized locations lacking an explicit country, pauses via LangGraph `interrupt()` with `MemorySaver`, asks 1–3 targeted questions, and resumes the exact same `thread_id` using `Command(resume=...)` without restarting from intake.
- **Genuine LLM Tool Calling (`@tool`):** Exposes Adzuna job search via `@tool("search_jobs_adzuna", args_schema=AdzunaSearchInput)` bound to the configured Gemini chat model with `bind_tools()`, bounded tool-calling iterations, and explicit validation feedback.
- **Replaceable Jobs API + Deduplication:** `JobsProvider` ABC with `AdzunaJobsProvider` (`httpx` timeouts, country-specific endpoints, pagination, `429`/`5xx`/timeout retries, immediate `401`/`403` failure) and multi-key deduplication (`source_id`, normalized URL, and `(title, company, location)` fallback).
- **Transparent Search Broadening:** Records `search_attempt_details` per search pass, including exact `filter_changes`, `raw_fetched_in_attempt`, `new_unique_in_attempt`, and `cumulative_unique_postings`.
- **Deterministic Market Analytics:**
  - **Demand & Volume:** Unique postings, employer counts, location distribution, recency buckets, median posting age.
  - **Compensation Funnel:** Separately reports `disclosed` → `parsed` → `normalized` → `excluded` with explicit exclusion reasons; enforces strict explicit salary-period normalization (`annual`, `monthly * 12`, `hourly * 2080`), excludes `unknown` periods, invalid bounds, and mismatched currencies, and computes `min`, `P25`, `median`, `P75`, `max`, sample count `n`, and disclosure `%`.
  - **Skills:** Canonical normalization across ~58 technical skills (e.g., `Postgres`/`psql` → `PostgreSQL`, `JS` → `JavaScript`, `TS` → `TypeScript`, `GA4` → `Google Analytics`, `PyTorch`), counted at most once per posting, separating observed skills from inferred categories.
  - **Advertised Demand Signal:** Replaces unsupported candidate-scarcity labels with an evidence-based `Advertised Demand Signal` (`Low Advertised Demand` / `Moderate Advertised Demand` / `High Advertised Demand` / `Insufficient Data / Cannot Determine`) while explicitly disclosing that job-posting data does not measure candidate supply.
  - **Batching (`>200` postings):** Uses LangGraph `Send()` to process disjoint chunks in parallel and merges raw salary samples and unique posting IDs without double counting.
- **Structured Pydantic Output & Fallback:** Enforces `TalentMarketBrief` schema + anti-hallucination and per-insight `evidence_refs` grounding checks with bounded validation retries, falling back cleanly to a deterministic evidence-based brief if the LLM is unavailable or fails validation.
- **Streamlit UI & SQLite History:** Interactive web UI with live node progress, HITL resume, JSON/Markdown downloads, and separate SQLite run-history persistence (`SQLiteRunHistoryStore`) with secret scrubbing.

---

## Architecture Overview

```text
START -> intake_request -> validate_request
                              |--[ambiguous]--> clarify_request [interrupt()] --Command(resume)--> validate_request
                              |--[clear]------> plan_search -> fetch_jobs (@tool bind_tools loop) -> deduplicate_jobs
                                                                  |--[< threshold & retries < 2]--> broaden_search -> fetch_jobs
                                                                  |--[> 200 postings]-------------> Send(analyse_batch_worker) -> merge_batch_analyses
                                                                  |--[<= 200 or max retries]------> analyse_market
                                                                                                        v
                                                                                                  generate_brief -> validate_brief -> END
```

See [architecture.md](docs/architecture.md) and [architecture_writeup.md](docs/architecture_writeup.md) for architecture details and design decisions.

---

## Project Structure

```text
talent-market-scout/
├── app/
│   ├── main.py                     # Agent runner (start_scout_run, resume_scout_run, stream progress)
│   ├── config/settings.py          # Pydantic Settings & configurable heuristic thresholds
│   ├── schemas/                    # request.py, job.py, report.py
│   ├── tools/adzuna_tool.py        # @tool search_jobs_adzuna with AdzunaSearchInput
│   ├── services/
│   │   ├── jobs_service.py         # JobsProvider ABC & AdzunaJobsProvider
│   │   ├── deduplication.py        # Multi-key deduplicator
│   │   ├── market_analysis.py      # Demand, compensation funnel, skills, Send() merge, demand signal & confidence
│   │   ├── report_service.py       # Grounding validator, deterministic fallback, JSON/MD renderers
│   │   ├── history_store.py        # Parameterized SQLite run history + secret scrubber
│   │   └── llm_factory.py          # Modular Gemini chat model factory
│   ├── graph/                      # state.py, prompts.py, routing.py, nodes.py, builder.py
│   └── ui/                         # streamlit_app.py, session_state.py
├── tests/                          # Unit, HITL, tool-calling, analysis, grounding, and Streamlit AppTest suite
├── samples/                        # Clear & ambiguous simulated sample runs (brief.json, brief.md, run_notes.md)
├── docs/                           # architecture.md, architecture_writeup.md
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── run.py
```

---

## Setup Instructions (Windows PowerShell)

Commands below run in **Windows PowerShell** from the `talent-market-scout` repository root and invoke the virtual environment interpreter directly via `.\.venv\Scripts\python.exe`.

1. **Create the virtual environment and install dependencies (Python 3.11+ / 3.13):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Optional on macOS/Linux: `python3 -m venv .venv && ./.venv/bin/python -m pip install -r requirements.txt`.)*

2. **Configure environment variables:**
   Copy [`.env.example`](.env.example) to `.env` and populate your API credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
   Required variables for live execution:
   - `GEMINI_API_KEY` — Google Gemini API key
   - `GEMINI_MODEL` — Defaults to `gemini-3.5-flash-lite` in [`.env.example`](.env.example) (verified working in the latest live application run; you may set any Gemini model supported by your Gemini API account)
   - `ADZUNA_APP_ID` & `ADZUNA_APP_KEY` — Credentials from the [Adzuna Developer Portal](https://developer.adzuna.com/)

   *(Never commit `.env` or real API keys; [`.gitignore`](.gitignore) excludes `.env`, `.env.*`, `.venv/`, local databases, and `.pdf` files. Without live keys, the offline automated test suite still runs with mocks/fixtures and the application uses its documented deterministic fallback.)*

3. **Launch the Streamlit UI:**
   ```powershell
   .\.venv\Scripts\python.exe run.py
   ```
   Or invoke Streamlit directly via the virtual environment Python:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/ui/streamlit_app.py
   ```

---

## Testing vs. Live Execution

- **Offline Automated Test Suite (Mocks & Fixtures):**
  The automated `pytest` suite (`66 passed, 1 skipped` in the offline suite) uses `httpx.MockTransport` HTTP fixtures and scripted/deterministic test models so runs are repeatable without external credentials:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/ -v
  ```
  *Note: Live Adzuna and Gemini integrations are **not** verified by this offline mocked test suite.*

- **Live Integrations (Verified Separately):**
  - **Live Adzuna API integration** has been tested separately (`tests/test_tools.py::test_live_adzuna_api_integration` is skipped by default unless `RUN_LIVE_TESTS=1` is set with valid Adzuna credentials in `.env`):
    ```powershell
    $env:RUN_LIVE_TESTS="1"; .\.venv\Scripts\python.exe -m pytest tests/ -k live -v
    ```
  - **Live Gemini synthesis** (using `GEMINI_MODEL=gemini-3.5-flash-lite`) has been verified separately through a real end-to-end application run.

---

## Assessment Deliverables

1. **Repository Source Code & Configuration:**
   - Complete modular LangGraph agent source under `app/`, test suite under `tests/`, dependency definitions ([`pyproject.toml`](pyproject.toml), [`requirements.txt`](requirements.txt)), launcher ([`run.py`](run.py)), environment template ([`.env.example`](.env.example)), and hygiene rules ([`.gitignore`](.gitignore)).
2. **Two Sample Runs (Simulated Test Data):**
   Both sample runs were generated by executing the compiled LangGraph pipeline (`build_scout_graph` + `MemorySaver`) against simulated Adzuna HTTP fixtures (`httpx.MockTransport`) and deterministic fallback synthesis; **they represent simulated test data, not live market findings**:
   - **Clear Request (`Data Analyst, Bangalore` — no clarification pause):**
     - [`samples/clear_request/brief.json`](samples/clear_request/brief.json) | [`samples/clear_request/brief.md`](samples/clear_request/brief.md) | [`samples/clear_request/run_notes.md`](samples/clear_request/run_notes.md)
   - **Ambiguous Request (`Engineer, Texas` → resumed same `thread_id` with `Software Engineer`, `Austin, TX`, `Senior`):**
     - [`samples/ambiguous_request/brief.json`](samples/ambiguous_request/brief.json) | [`samples/ambiguous_request/brief.md`](samples/ambiguous_request/brief.md) | [`samples/ambiguous_request/run_notes.md`](samples/ambiguous_request/run_notes.md)
3. **Technical Write-Up & Architecture Documentation:**
   - One-page assessment write-up: [`docs/architecture_writeup.md`](docs/architecture_writeup.md)
   - Detailed architecture & refinements: [`docs/architecture.md`](docs/architecture.md)
4. **2–3 Minute Demo Walkthrough Script:**
   - Demo recording: add the video link here after uploading.

---

## Known Limitations
- **Demand-only evidence:** Job-posting data reflects advertised employer demand only; it does not directly measure candidate supply, applicant volume, competition per applicant, or offer acceptance rates.
- **In-memory HITL checkpoints:** `MemorySaver` keeps paused checkpoints in process memory; restarting the Streamlit server expires active interrupted checkpoints (SQLite run history retains run metadata and warns cleanly when a checkpoint is missing).
- **Heuristic confidence thresholds:** `HIGH` / `MEDIUM` / `LOW` tags reflect configurable heuristic thresholds in [`app/config/settings.py`](app/config/settings.py), not statistical confidence intervals.
- **Salary period & currency rules:** Postings lacking explicit salary-period metadata or text cues are classified as `unknown` and excluded from annual comparisons rather than inferred solely from numeric magnitude; mixed currencies are never merged blindly.
- **Local prototype scope:** Intended for local assessment execution and walkthroughs via Streamlit; no cloud deployment or production SLA is claimed.
