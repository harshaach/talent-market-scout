# Sample Run Notes — Clear Request (Data Analyst, Bangalore)

> **Simulated Test Data Notice:** This sample was executed end-to-end through the real `build_scout_graph` + `MemorySaver` pipeline using simulated Adzuna HTTP fixtures (`httpx.MockTransport`) and deterministic fallback synthesis because live API keys were not used.

- **Thread ID:** `sample-clear-data-analyst-bangalore`
- **Original Request:** `{'role': 'Data Analyst', 'location': 'Bangalore', 'country_code': None, 'seniority': None, 'work_mode': None, 'employment_type': None, 'currency': None, 'date_range_days': 30, 'target_posting_count': 20}`
- **Brief Generation Mode:** `deterministic_fallback`
- **Postings Analysed:** 16
- **Search Retries:** 0
- **Advertised Demand Signal:** `Moderate Advertised Demand` (`Competitive`)

## Clarification Interaction
- Skipped (initial request validated as sufficiently clear).

## Search Attempts & Filter Changes
- Attempt 0 (`initial`): fetched 17 raw -> 16 unique | filters: Initial search filters (no broadening applied)

## Execution Log (`ScoutState.run_notes`)
- Intake validated hiring request for role='Data Analyst', location='Bangalore'.
- Inferred country='in' and currency='INR' from recognized location 'Bangalore'.
- Request validated as clear; skipping clarification.
- Search plan initialized (country='in', min_posting_threshold=15, max_retries=2).
- Deterministic fallback invoked tool 'search_jobs_adzuna': what='Data Analyst', where='Bangalore', country='in' -> 17 posting(s).
- Attempt 0 (initial): fetched 17 raw -> 16 cumulative unique (+16 new); filters=Initial search filters (no broadening applied); dedup removed 1 (id=1, url=0, fingerprint=0).
- Single-pass deterministic analysis completed on 16 posting(s).
- Brief generation attempt 1 deterministic fallback: LLM credentials unavailable.
- Brief validation confirmed deterministic fallback output.

## Assumptions
- None

## Data Limitations
- Excluded 1 disclosed salary posting(s) because the pay period (hourly/monthly/annual) was unknown and cannot be safely converted.
- Confidence levels use configurable heuristic thresholds (HIGH >= 25 postings / >= 10 salary samples; MEDIUM >= 10 postings / >= 3 salary samples), not statistically validated confidence intervals.
