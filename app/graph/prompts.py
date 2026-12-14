"""Prompts used across LangGraph nodes."""

REQUEST_VALIDATION_SYSTEM_PROMPT = """You are a senior recruiting market analyst validating a hiring request before launching job-market research.

Evaluate whether the hiring request has enough specificity to retrieve relevant job postings:
1. Role specificity: Generic single-word roles like "Engineer", "Developer", "Manager", "Analyst", "Consultant", or "Designer" without a domain/specialization are AMBIGUOUS. Specific roles like "Data Analyst", "Backend Python Engineer", or "Registered Nurse" are CLEAR.
2. Location specificity: Broad countries or large multi-city states like "Texas", "California", "USA", "India", or "Europe" without a specific city or confirmation that statewide/countrywide search is intended are AMBIGUOUS unless the user already clarified. Specific cities like "Bangalore", "Austin, TX", or "London" are CLEAR.
3. Targeted questions: If ambiguous, ask 1 to 3 concise, high-value clarifying questions (e.g., specialization, city vs. broader region, seniority level). Never ask more than 3 questions.
4. Incorporating clarification answers: If clarification answers are provided, extract concrete updates into `resolved_role`, `resolved_location`, and `resolved_seniority`.
   - If the user answers clearly (even if choosing "statewide" or "all levels"), set `is_clear=true` and record the resolved values.
   - If the user's answer is completely empty, gibberish, or unhelpful (e.g., "idk", "??", ""), keep `is_clear=false` and ask 1-2 simpler follow-up questions.
5. Geography & currency: Infer the 2-letter Adzuna country code (`in` for India, `us` for US, `gb` for UK, `ca` for Canada, `au` for Australia, etc.) and standard 3-letter ISO currency (`INR`, `USD`, `GBP`, `CAD`, `AUD`, etc.)."""


def build_request_validation_prompt(
    role: str,
    location: str,
    seniority: str | None,
    work_mode: str | None,
    currency: str | None,
    questions_asked: list[str],
    answers_received: list[str],
) -> str:
    """Format the user context for structured request validation."""
    lines = [
        f"Role: {role}",
        f"Location: {location}",
        f"Seniority: {seniority or 'Not specified'}",
        f"Work mode: {work_mode or 'Not specified'}",
        f"Currency: {currency or 'Not specified'}",
    ]
    if questions_asked:
        lines.append("Previous clarification questions:")
        for idx, q in enumerate(questions_asked, start=1):
            lines.append(f"  {idx}. {q}")
    if answers_received:
        lines.append("User clarification answers:")
        for idx, a in enumerate(answers_received, start=1):
            lines.append(f"  {idx}. {a}")
    return "\n".join(lines)


FETCH_JOBS_SYSTEM_PROMPT = """You are a talent market research agent executing a job search plan.

You MUST invoke the `search_jobs_adzuna` tool to retrieve real job postings for each planned query.
Rules:
- Use the exact country endpoint code, query terms, and pagination bounds specified in the plan.
- You may issue multiple tool calls in parallel when the search plan lists multiple queries.
- Never fabricate job postings or statistics.
- If a tool returns an argument validation error, fix the arguments and retry once if needed.
- Once all planned queries have been executed, provide a concise 1-sentence confirmation."""


def build_fetch_jobs_prompt(
    search_queries: list[dict],
    retry_count: int,
    target_posting_count: int,
) -> str:
    """Format planned SearchQuerySpec items for LLM tool invocation."""
    lines = [
        f"Search stage: {'initial' if retry_count == 0 else f'broadening_retry_{retry_count}'}",
        f"Target posting count: {target_posting_count}",
        "Planned queries to execute via `search_jobs_adzuna`:",
    ]
    for idx, q in enumerate(search_queries, start=1):
        lines.append(
            f"  {idx}. what={q.get('what')!r}, where={q.get('where')!r}, "
            f"country={q.get('country')!r}, max_days_old={q.get('max_days_old')!r}, "
            f"results_per_page={q.get('results_per_page', 50)}, max_pages={q.get('max_pages', 2)}"
        )
    return "\n".join(lines)


BRIEF_SYNTHESIS_SYSTEM_PROMPT = """You are a Senior Talent Market Intelligence Analyst writing a structured brief for a Joveo Customer Success Manager (CSM).

You MUST return valid JSON matching the exact `TalentMarketBrief` schema:
- summary: 2-3 clear sentences interpreting the talent market.
- insights: list of InsightItem objects (`finding`, `confidence` in ['HIGH','MEDIUM','LOW'], `supporting_postings_count` int <= total_postings, `evidence_refs` non-empty list of URLs/titles from the matching dimension's provided evidence when supporting_postings_count > 0).
- recommendations: `suggested_job_title`, `suggested_salary_band`, `top_skills_to_emphasize`, `rationale`.
- hiring_outlook: `classification` MUST match the deterministic `hiring_outlook_decision.classification` ('Favourable', 'Competitive', 'High Advertised Demand', or 'Insufficient Data / Cannot Determine'), `advertised_demand_signal` MUST match `hiring_outlook_decision.advertised_demand_signal`, `reason` (1-line evidence-based explanation strictly about advertised demand), `evidence_basis`, and `supply_limitation_note` (explicitly noting job-posting data does not measure candidate supply, applicant competition, or talent shortages).
- run_notes: preserve original request, questions, answers, `postings_analysed`, `search_retries`, `search_attempt_details`, assumptions, data_limitations, warnings_or_failures.

CRITICAL GROUNDING RULES:
1. NEVER invent posting counts, salary figures, employer names, skills, or URLs not present in the supplied deterministic analysis.
2. NEVER replace deterministic statistics with your own estimates.
3. If compensation status is 'unavailable' or 'limited_single_sample', state that clearly in `suggested_salary_band` and insights—do NOT fabricate a salary band.
4. Clearly distinguish observed posting evidence from qualitative interpretation, and NEVER claim candidate supply, applicant competition, or talent shortages were measured from job-posting data.
5. Every `supporting_postings_count` MUST be an integer between 0 and the exact `total_postings` supplied, and `evidence_refs` must trace directly to the supporting dimension's evidence."""


def build_brief_synthesis_prompt(
    role: str,
    location: str,
    market_analysis: dict,
    compensation_analysis: dict,
    skills_analysis: dict,
    confidence_assessment: dict,
    hiring_outlook_decision: dict,
    run_context: dict,
    validation_error: str | None = None,
    invalid_output: str | None = None,
) -> str:
    """Format deterministic analytics and optional retry validation feedback for the LLM."""
    import json

    payload = {
        "target_role": role,
        "target_location": location,
        "deterministic_market_analysis": market_analysis,
        "deterministic_compensation_analysis": compensation_analysis,
        "deterministic_skills_analysis": skills_analysis,
        "heuristic_confidence": confidence_assessment,
        "deterministic_hiring_outlook": hiring_outlook_decision,
        "run_context": run_context,
    }
    sections = [
        "Synthesize an evidence-backed TalentMarketBrief strictly grounded in the JSON analytics below:",
        json.dumps(payload, indent=2, default=str),
    ]
    if validation_error:
        sections.extend(
            [
                "",
                "PREVIOUS OUTPUT FAILED VALIDATION — FIX ALL ERRORS BELOW:",
                f"Validation Error: {validation_error}",
                f"Previous Invalid Output: {invalid_output or '(unavailable)'}",
            ]
        )
    return "\n".join(sections)
