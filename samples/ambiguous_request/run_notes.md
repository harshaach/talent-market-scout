# Sample Run Notes — Ambiguous Request (Engineer, Texas -> Software Engineer, Austin, TX, Senior)

> **Simulated Test Data Notice:** This sample was executed end-to-end through the real `build_scout_graph` + `MemorySaver` + `interrupt()`/`Command(resume=...)` pipeline using simulated Adzuna HTTP fixtures (`httpx.MockTransport`) and deterministic fallback synthesis because live API keys were not used.

- **Thread ID:** `sample-ambiguous-engineer-texas`
- **Original Request:** `{'role': 'Engineer', 'location': 'Texas', 'country_code': None, 'seniority': None, 'work_mode': None, 'employment_type': None, 'currency': None, 'date_range_days': 30, 'target_posting_count': 20}`
- **Brief Generation Mode:** `deterministic_fallback`
- **Postings Analysed:** 13
- **Search Retries:** 2
- **Advertised Demand Signal:** `Moderate Advertised Demand` (`Competitive`)

## Clarification Interaction
- **Questions Asked:**
  1. What type of Engineer are you hiring for (e.g., software, mechanical, civil, data, or another specialization)?
  2. Do you mean the entire region of Texas or a specific city?
  3. What seniority level are you targeting (e.g., junior, mid-level, senior)?
- **Answers Received:**
  1. Software Engineer
  2. Austin, TX
  3. Senior

## Search Attempts & Filter Changes
- Attempt 0 (`initial`): fetched 10 raw -> 10 unique | filters: Initial search filters (no broadening applied)
- Attempt 1 (`retry_1`): fetched 3 raw -> 13 unique | filters: what: 'Senior Software Engineer' -> 'Software Engineer' (removed seniority constraint); max_days_old: 30 -> 60
- Attempt 2 (`retry_2`): fetched 3 raw -> 13 unique | filters: where: 'Austin, TX' -> 'TX' (broadened geography); max_days_old: 60 -> 90

## Execution Log (`ScoutState.run_notes`)
- Intake validated hiring request for role='Engineer', location='Texas'.
- Inferred country='us' and currency='USD' from recognized location 'Texas'.
- Request flagged as ambiguous (3 question(s) prepared).
- Clarification round 1 resumed with 3 answer(s): ['Software Engineer', 'Austin, TX', 'Senior']
- Incorporated clarification answers -> role='Software Engineer', location='Austin, TX', country='us', seniority='Senior'.
- Search plan initialized (country='us', min_posting_threshold=15, max_retries=2).
- Deterministic fallback invoked tool 'search_jobs_adzuna': what='Senior Software Engineer', where='Austin, TX', country='us' -> 10 posting(s).
- Attempt 0 (initial): fetched 10 raw -> 10 cumulative unique (+10 new); filters=Initial search filters (no broadening applied); dedup removed 0 (id=0, url=0, fingerprint=0).
- Broadening search (retry 1/2): only 10 unique posting(s) found (< threshold 15). Filter changes: ["what: 'Senior Software Engineer' -> 'Software Engineer' (removed seniority constraint)", 'max_days_old: 30 -> 60']. Next queries: [('Software Engineer', 'Austin, TX', 'us')].
- Deterministic fallback invoked tool 'search_jobs_adzuna': what='Software Engineer', where='Austin, TX', country='us' -> 3 posting(s).
- Attempt 1 (retry_1): fetched 3 raw -> 13 cumulative unique (+3 new); filters=what: 'Senior Software Engineer' -> 'Software Engineer' (removed seniority constraint); max_days_old: 30 -> 60; dedup removed 0 (id=0, url=0, fingerprint=0).
- Broadening search (retry 2/2): only 13 unique posting(s) found (< threshold 15). Filter changes: ["where: 'Austin, TX' -> 'TX' (broadened geography)", 'max_days_old: 60 -> 90']. Next queries: [('Software Engineer', 'TX', 'us')].
- Deterministic fallback invoked tool 'search_jobs_adzuna': what='Software Engineer', where='TX', country='us' -> 3 posting(s).
- Attempt 2 (retry_2): fetched 3 raw -> 13 cumulative unique (+0 new); filters=where: 'Austin, TX' -> 'TX' (broadened geography); max_days_old: 60 -> 90; dedup removed 3 (id=3, url=0, fingerprint=0).
- Single-pass deterministic analysis completed on 13 posting(s).
- Brief generation attempt 1 deterministic fallback: LLM credentials unavailable.
- Brief validation confirmed deterministic fallback output.

## Assumptions
- Retry 1 relaxed seniority/recency filters or used a closely related role title variant. Exact changes: what: 'Senior Software Engineer' -> 'Software Engineer' (removed seniority constraint); max_days_old: 30 -> 60.
- Retry 2 broadened the geographic search area and expanded date window to 90 days while keeping the requested role. Exact changes: where: 'Austin, TX' -> 'TX' (broadened geography); max_days_old: 60 -> 90.

## Data Limitations
- Excluded 1 disclosed salary posting(s) because the pay period (hourly/monthly/annual) was unknown and cannot be safely converted.
- Explicit hourly/monthly salaries were normalized to annual equivalents (2080 hrs/yr, 12 mos/yr).
- Confidence levels use configurable heuristic thresholds (HIGH >= 25 postings / >= 10 salary samples; MEDIUM >= 10 postings / >= 3 salary samples), not statistically validated confidence intervals.
- Insufficient posting volume: 13 unique posting(s) found after 2 retry(ies) (threshold=15). Findings are directional only; no missing postings were fabricated.
