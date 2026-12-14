"""LangGraph node implementations for intake, HITL validation/clarification, and downstream steps."""

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from app.config.settings import Settings, get_settings
from app.graph.prompts import (
    BRIEF_SYNTHESIS_SYSTEM_PROMPT,
    FETCH_JOBS_SYSTEM_PROMPT,
    REQUEST_VALIDATION_SYSTEM_PROMPT,
    build_brief_synthesis_prompt,
    build_fetch_jobs_prompt,
    build_request_validation_prompt,
)
from app.graph.state import BatchWorkerState, ScoutState
from app.schemas.job import JobSearchResult
from app.schemas.report import TalentMarketBrief
from app.schemas.request import ClarificationDecision, HiringRequest, SearchPlan, SearchQuerySpec
from app.services.deduplication import deduplicate_postings
from app.services.jobs_service import AdzunaJobsProvider, JobsProvider
from app.services.llm_factory import LLMConfigurationError, create_chat_model
from app.services.market_analysis import (
    analyse_posting_batch,
    merge_batch_results,
    run_single_pass_analysis,
)
from app.services.report_service import (
    build_deterministic_brief,
    render_brief_markdown,
    validate_and_ground_brief,
)
from app.tools.adzuna_tool import AdzunaSearchInput, create_adzuna_search_tool

_GENERIC_ROLES = {
    "engineer",
    "developer",
    "manager",
    "analyst",
    "consultant",
    "designer",
    "specialist",
    "associate",
    "lead",
    "architect",
}

_BROAD_LOCATIONS = {
    "texas",
    "california",
    "new york",
    "florida",
    "india",
    "usa",
    "us",
    "united states",
    "uk",
    "united kingdom",
    "canada",
    "europe",
    "asia",
    "australia",
    "remote",
}

_VAGUE_TOKENS = {
    "",
    "idk",
    "i don't know",
    "i dont know",
    "not sure",
    "unsure",
    "n/a",
    "na",
    "none",
    "?",
    "??",
    "???",
    "skip",
    "whatever",
    "dunno",
}

_BROAD_CHOICE_TOKENS = {
    "entire state",
    "statewide",
    "all of texas",
    "anywhere",
    "all cities",
    "any city",
    "all levels",
    "any level",
    "any seniority",
    "no preference",
    "any",
}

_GEO_HINTS: list[tuple[tuple[str, ...], str, str]] = [
    (("bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "chennai", "india"), "in", "INR"),
    (("london", "manchester", "birmingham", "edinburgh", "uk", "united kingdom"), "gb", "GBP"),
    (("toronto", "vancouver", "montreal", "ottawa", "canada"), "ca", "CAD"),
    (("sydney", "melbourne", "brisbane", "perth", "australia"), "au", "AUD"),
    (("berlin", "munich", "frankfurt", "hamburg", "germany"), "de", "EUR"),
    (("paris", "lyon", "france"), "fr", "EUR"),
    (("singapore",), "sg", "SGD"),
    (("texas", "austin", "dallas", "houston", "california", "new york", "seattle", "chicago", "boston", "usa", "us", "united states"), "us", "USD"),
]

_COUNTRY_CURRENCY_BY_CODE: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
    "ch": "CHF",
    "ie": "EUR",
    "es": "EUR",
    "it": "EUR",
    "at": "EUR",
    "be": "EUR",
    "br": "BRL",
    "mx": "MXN",
    "pl": "PLN",
}

_COUNTRY_NAME_TO_CODE: dict[str, str] = {
    "us": "us",
    "usa": "us",
    "united states": "us",
    "united states of america": "us",
    "in": "in",
    "india": "in",
    "gb": "gb",
    "uk": "gb",
    "united kingdom": "gb",
    "britain": "gb",
    "great britain": "gb",
    "england": "gb",
    "scotland": "gb",
    "ca": "ca",
    "canada": "ca",
    "au": "au",
    "australia": "au",
    "de": "de",
    "germany": "de",
    "fr": "fr",
    "france": "fr",
    "nl": "nl",
    "netherlands": "nl",
    "sg": "sg",
    "singapore": "sg",
    "nz": "nz",
    "new zealand": "nz",
    "za": "za",
    "south africa": "za",
    "ch": "ch",
    "switzerland": "ch",
    "ie": "ie",
    "ireland": "ie",
    "es": "es",
    "spain": "es",
    "it": "it",
    "italy": "it",
    "at": "at",
    "austria": "at",
    "be": "be",
    "belgium": "be",
    "br": "br",
    "brazil": "br",
    "mx": "mx",
    "mexico": "mx",
    "pl": "pl",
    "poland": "pl",
}


def _infer_geo_defaults(
    location: str,
    cfg: Settings | None = None,
) -> tuple[str | None, str | None]:
    """Infer Adzuna country_code and currency ONLY for recognized locations.

    Returns (None, None) for unrecognized locations rather than silently assuming US/USD.
    """
    loc_lower = (location or "").strip().lower()
    if not loc_lower:
        return None, None
    for keywords, country_code, currency in _GEO_HINTS:
        if any(re.search(rf"\b{re.escape(kw)}\b", loc_lower) for kw in keywords):
            return country_code, currency
    return None, None


def _parse_country_answer(answer: str) -> tuple[str | None, str | None]:
    """Resolve an explicit country name or ISO code to (country_code, default_currency)."""
    cleaned = (answer or "").strip().lower().rstrip(".")
    if not cleaned:
        return None, None
    if cleaned in _COUNTRY_NAME_TO_CODE:
        code = _COUNTRY_NAME_TO_CODE[cleaned]
        return code, _COUNTRY_CURRENCY_BY_CODE.get(code)
    for name, code in sorted(_COUNTRY_NAME_TO_CODE.items(), key=lambda kv: len(kv[0]), reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", cleaned):
            return code, _COUNTRY_CURRENCY_BY_CODE.get(code)
    return None, None


def _is_vague_answer(answer: str) -> bool:
    cleaned = answer.strip().lower().rstrip(".")
    return cleaned in _VAGUE_TOKENS


def _is_broad_choice(answer: str) -> bool:
    cleaned = answer.strip().lower()
    return any(tok in cleaned for tok in _BROAD_CHOICE_TOKENS)


def _normalize_resume_answers(raw_answer: Any) -> list[str]:
    """Normalize arbitrary Command(resume=...) payloads into a list of answer strings."""
    if raw_answer is None:
        return []
    if isinstance(raw_answer, dict):
        if "answers" in raw_answer:
            return _normalize_resume_answers(raw_answer["answers"])
        return [f"{k}: {v}".strip() for k, v in raw_answer.items() if str(v).strip()]
    if isinstance(raw_answer, (list, tuple)):
        return [str(item).strip() for item in raw_answer]
    text = str(raw_answer).strip()
    if not text:
        return []
    if "\n" in text:
        return [line.strip() for line in text.splitlines() if line.strip()]
    return [text]


def _build_targeted_questions(
    role: str,
    location: str,
    seniority: str | None,
    *,
    country_code: str = "",
    country_explicit: bool = False,
) -> tuple[list[str], list[str]]:
    reasons: list[str] = []
    questions: list[str] = []
    role_lower = role.strip().lower()
    loc_lower = location.strip().lower()

    if role_lower in _GENERIC_ROLES:
        reasons.append(f"Role '{role}' lacks a functional specialization.")
        questions.append(
            f"What type of {role} are you hiring for (e.g., software, mechanical, civil, data, or another specialization)?"
        )

    if loc_lower in _BROAD_LOCATIONS:
        reasons.append(f"Location '{location}' is a broad region rather than a specific metro area.")
        questions.append(
            f"Do you mean the entire region of {location} or a specific city?"
        )
    elif not country_explicit and not country_code:
        reasons.append(f"Could not reliably identify the target country for location '{location}'.")
        questions.append(
            f"Which country is '{location}' located in (e.g., United States / us, United Kingdom / gb, India / in, Canada / ca, Australia / au, Germany / de)?"
        )

    if not seniority and reasons and len(questions) < 3:
        questions.append("What seniority level are you targeting (e.g., junior, mid-level, senior)?")

    return reasons, questions[:3]


def _apply_deterministic_answers(
    role: str,
    location: str,
    seniority: str | None,
    questions: list[str],
    latest_answers: list[str],
    *,
    country_code: str = "",
    country_explicit: bool = False,
) -> tuple[str, str, str | None, str, bool, list[str], list[str]]:
    """Incorporate user clarification answers into role/location/seniority/country deterministically."""
    updated_role = role
    updated_location = location
    updated_seniority = seniority
    updated_country = country_code
    updated_country_explicit = country_explicit
    assumptions: list[str] = []
    usable_answers: list[str] = []

    # Handle single combined comma-separated answer like "Software Engineer, Austin, Senior"
    expanded_answers = list(latest_answers)
    if len(expanded_answers) == 1 and len(questions) > 1 and "," in expanded_answers[0]:
        parts = [p.strip() for p in expanded_answers[0].split(",") if p.strip()]
        if len(parts) > 1:
            expanded_answers = parts

    for idx, answer in enumerate(expanded_answers):
        cleaned = answer.strip()
        if _is_vague_answer(cleaned):
            continue

        question_ctx = questions[idx].lower() if idx < len(questions) else ""

        if "which country" in question_ctx or "country" in question_ctx:
            parsed_code, _ = _parse_country_answer(cleaned)
            if parsed_code:
                updated_country = parsed_code
                updated_country_explicit = True
                usable_answers.append(cleaned)
            continue

        usable_answers.append(cleaned)

        if any(k in question_ctx for k in ("specialization", "type of", "role")):
            if _is_broad_choice(cleaned):
                assumptions.append(f"Kept broad role '{updated_role}' per user preference.")
            elif updated_role.lower() in _GENERIC_ROLES and updated_role.lower() not in cleaned.lower():
                updated_role = f"{cleaned} {updated_role}".strip()
            else:
                updated_role = cleaned
        elif any(k in question_ctx for k in ("city", "location", "region", "state")):
            if _is_broad_choice(cleaned) or "entire" in cleaned.lower() or "all of" in cleaned.lower():
                assumptions.append(f"Broad regional search across '{updated_location}' confirmed by user.")
            else:
                updated_location = cleaned
        elif any(k in question_ctx for k in ("seniority", "level")):
            if _is_broad_choice(cleaned):
                updated_seniority = None
                assumptions.append("All seniority levels included per user preference.")
            else:
                updated_seniority = cleaned
        else:
            # Unaligned single answer fallback: check country first if unresolved, then role/location
            if not updated_country_explicit and not updated_country:
                parsed_code, _ = _parse_country_answer(cleaned)
                if parsed_code:
                    updated_country = parsed_code
                    updated_country_explicit = True
                    continue
            if updated_role.lower() in _GENERIC_ROLES:
                updated_role = f"{cleaned} {updated_role}".strip() if updated_role.lower() not in cleaned.lower() else cleaned
            elif updated_location.lower() in _BROAD_LOCATIONS:
                updated_location = cleaned

    return (
        updated_role,
        updated_location,
        updated_seniority,
        updated_country,
        updated_country_explicit,
        assumptions,
        usable_answers,
    )


def _try_llm_validation(
    state: ScoutState,
    cfg: Settings,
    llm: BaseChatModel | None,
) -> tuple[ClarificationDecision | None, str | None]:
    """Invoke structured LLM validation when available; return (decision, warning)."""
    model = llm
    if model is None:
        if not cfg.has_gemini_credentials():
            return None, None
        try:
            model = create_chat_model(cfg)
        except LLMConfigurationError as exc:
            return None, str(exc)

    try:
        structured_llm = model.with_structured_output(ClarificationDecision)
        prompt = build_request_validation_prompt(
            role=state.get("role", ""),
            location=state.get("location", ""),
            seniority=state.get("seniority"),
            work_mode=state.get("work_mode"),
            currency=state.get("currency"),
            questions_asked=state.get("clarification_questions", []),
            answers_received=state.get("latest_clarification_answers", []),
        )
        decision = structured_llm.invoke(
            [
                SystemMessage(content=REQUEST_VALIDATION_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        )
        if isinstance(decision, dict):
            decision = ClarificationDecision.model_validate(decision)
        return decision, None
    except Exception as exc:  # pragma: no cover - guarded fallback for network/malformed LLM responses
        return None, f"LLM request validation fallback triggered: {type(exc).__name__}: {exc}"


def intake_request(state: ScoutState, settings: Settings | None = None) -> dict[str, Any]:
    """Normalize raw hiring request into typed ScoutState defaults."""
    cfg = settings or get_settings()
    raw = state.get("raw_request") or {
        "role": state.get("role", ""),
        "location": state.get("location", ""),
        "country_code": state.get("country_code"),
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "employment_type": state.get("employment_type"),
        "currency": state.get("currency"),
        "date_range_days": state.get("date_range", 30),
        "target_posting_count": state.get("target_posting_count", cfg.default_target_postings),
    }
    validated = HiringRequest.model_validate(raw)
    inferred_country, inferred_currency = _infer_geo_defaults(validated.location, cfg)
    currency_explicit = bool(validated.currency)
    explicit_cc = (validated.country_code or state.get("country_code") or "").strip().lower()
    country_explicit = bool(validated.country_code or state.get("country_explicit"))

    resolved_country = explicit_cc or (inferred_country or "")
    explicit_cc_currency = _COUNTRY_CURRENCY_BY_CODE.get(resolved_country) if resolved_country else None
    resolved_currency = validated.currency or explicit_cc_currency or inferred_currency

    notes = [f"Intake validated hiring request for role='{validated.role}', location='{validated.location}'."]
    if country_explicit:
        notes.append(f"Explicit country='{resolved_country}' selected by user.")
    elif inferred_country:
        notes.append(
            f"Inferred country='{inferred_country}' and currency='{resolved_currency}' from recognized location '{validated.location}'."
        )
    else:
        notes.append(
            f"Location '{validated.location}' did not match a recognized country; country clarification required."
        )

    return {
        "raw_request": validated.model_dump(),
        "role": validated.role,
        "location": validated.location,
        "country_code": resolved_country,
        "country_explicit": country_explicit,
        "seniority": validated.seniority,
        "work_mode": validated.work_mode,
        "employment_type": validated.employment_type,
        "currency": resolved_currency,
        "currency_explicit": currency_explicit,
        "date_range": validated.date_range_days,
        "target_posting_count": validated.target_posting_count,
        "clarification_questions": state.get("clarification_questions", []),
        "clarification_answers": state.get("clarification_answers", []),
        "latest_clarification_answers": state.get("latest_clarification_answers", []),
        "clarification_rounds": state.get("clarification_rounds", 0),
        "request_is_clear": state.get("request_is_clear", False),
        "ambiguity_reasons": state.get("ambiguity_reasons", []),
        "search_retry_count": state.get("search_retry_count", 0),
        "min_posting_threshold": state.get("min_posting_threshold", cfg.min_postings_threshold),
        "search_fatal_error": False,
        "brief_validation_attempts": 0,
        "brief_validation_error": None,
        "run_notes": notes,
    }


def validate_request(
    state: ScoutState,
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Evaluate request clarity via LLM + deterministic safeguards and incorporate answers."""
    cfg = settings or get_settings()
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    seniority = state.get("seniority")
    questions_asked = state.get("clarification_questions") or []
    latest_answers = state.get("latest_clarification_answers") or []
    rounds = state.get("clarification_rounds", 0)
    current_country = (state.get("country_code") or "").strip().lower()
    country_explicit = bool(state.get("country_explicit", False))

    warnings: list[str] = []
    assumptions: list[str] = []
    notes: list[str] = []

    llm_decision, llm_warning = _try_llm_validation(state, cfg, llm)
    if llm_warning:
        warnings.append(llm_warning)

    # Path A: Resumed with clarification answers from the user
    if rounds > 0:
        (
            updated_role,
            updated_location,
            updated_seniority,
            updated_country,
            updated_country_explicit,
            det_assumptions,
            usable_answers,
        ) = _apply_deterministic_answers(
            role,
            location,
            seniority,
            questions_asked,
            latest_answers,
            country_code=current_country,
            country_explicit=country_explicit,
        )
        assumptions.extend(det_assumptions)

        # Prefer LLM resolved values when valid and non-generic
        if llm_decision is not None:
            if llm_decision.resolved_role and llm_decision.resolved_role.strip():
                updated_role = llm_decision.resolved_role.strip()
            if llm_decision.resolved_location and llm_decision.resolved_location.strip():
                updated_location = llm_decision.resolved_location.strip()
            if llm_decision.resolved_seniority and llm_decision.resolved_seniority.strip():
                updated_seniority = llm_decision.resolved_seniority.strip()

        inferred_country, inferred_currency = _infer_geo_defaults(updated_location, cfg)
        if updated_country_explicit:
            country_code = updated_country
        elif inferred_country:
            country_code = inferred_country
        else:
            country_code = ""

        if state.get("currency_explicit"):
            currency = state.get("currency")
        elif country_code:
            currency = _COUNTRY_CURRENCY_BY_CODE.get(country_code) or inferred_currency
        else:
            currency = state.get("currency")

        country_missing = not updated_country_explicit and not country_code
        if not usable_answers or country_missing:
            warnings.append(
                f"Clarification round {rounds} received vague or incomplete answers; follow-up needed or defaults will apply."
            )
            follow_up_reasons, follow_up_questions = _build_targeted_questions(
                updated_role,
                updated_location,
                updated_seniority,
                country_code=country_code,
                country_explicit=updated_country_explicit,
            )
            if not follow_up_questions:
                follow_up_questions = [
                    "Please provide a more specific job title, city, or country (or type 'broad' to proceed as-is)."
                ]
            return {
                "role": updated_role,
                "location": updated_location,
                "seniority": updated_seniority,
                "country_code": country_code,
                "country_explicit": updated_country_explicit,
                "currency": currency,
                "request_is_clear": False,
                "ambiguity_reasons": follow_up_reasons or ["Clarification response was vague or incomplete."],
                "clarification_questions": follow_up_questions[:3],
                "latest_clarification_answers": [],
                "warnings": warnings,
                "assumptions": assumptions,
                "run_notes": [
                    f"Clarification round {rounds} answers were vague/incomplete ({latest_answers})."
                ],
            }

        notes.append(
            f"Incorporated clarification answers -> role='{updated_role}', "
            f"location='{updated_location}', country='{country_code}', seniority='{updated_seniority or 'Any'}'."
        )
        return {
            "role": updated_role,
            "location": updated_location,
            "seniority": updated_seniority,
            "country_code": country_code,
            "country_explicit": updated_country_explicit,
            "currency": currency,
            "request_is_clear": True,
            "ambiguity_reasons": [],
            "latest_clarification_answers": [],
            "warnings": warnings,
            "assumptions": assumptions,
            "run_notes": notes,
        }

    # Path B: Initial clarity check before any clarification pause
    inferred_country, inferred_currency = _infer_geo_defaults(location, cfg)
    resolved_country = current_country if country_explicit else (inferred_country or "")

    det_reasons, det_questions = _build_targeted_questions(
        role,
        location,
        seniority,
        country_code=resolved_country,
        country_explicit=country_explicit,
    )

    is_clear = len(det_reasons) == 0
    reasons = list(det_reasons)
    questions = list(det_questions)

    if llm_decision is not None:
        if not llm_decision.is_clear and llm_decision.questions:
            is_clear = False
            reasons = llm_decision.ambiguity_reasons or reasons or ["LLM flagged request ambiguity."]
            questions = llm_decision.questions[:3]
        elif llm_decision.is_clear and det_reasons:
            # Deterministic safeguard overrides permissive LLM verdict for broad role/location/unknown country
            is_clear = False
            warnings.append("Deterministic safeguard enforced clarification for broad role/location or unrecognized country.")

    if not is_clear and not questions:
        questions = [
            f"Could you clarify the specific specialization, city, and country for '{role}' in '{location}'?"
        ]

    if state.get("currency_explicit"):
        currency = state.get("currency")
    elif resolved_country:
        currency = _COUNTRY_CURRENCY_BY_CODE.get(resolved_country) or inferred_currency
    else:
        currency = state.get("currency")

    return {
        "country_code": resolved_country,
        "currency": currency,
        "request_is_clear": is_clear,
        "ambiguity_reasons": reasons,
        "clarification_questions": questions[:3] if not is_clear else [],
        "warnings": warnings,
        "run_notes": [
            "Request validated as clear; skipping clarification."
            if is_clear
            else f"Request flagged as ambiguous ({len(questions[:3])} question(s) prepared)."
        ],
    }


def clarify_request(state: ScoutState) -> dict[str, Any]:
    """Pause graph execution using LangGraph interrupt() and resume with user answers.

    Side-effect free before interrupt() so Command(resume=...) replays cleanly.
    """
    questions = state.get("clarification_questions") or [
        "Please clarify the target role specialization and city."
    ]
    next_round = state.get("clarification_rounds", 0) + 1
    payload = {
        "questions": questions[:3],
        "ambiguity_reasons": state.get("ambiguity_reasons", []),
        "round": next_round,
    }

    raw_answer = interrupt(payload)
    new_answers = _normalize_resume_answers(raw_answer)
    cumulative_answers = list(state.get("clarification_answers") or []) + new_answers

    return {
        "clarification_rounds": next_round,
        "clarification_answers": cumulative_answers,
        "latest_clarification_answers": new_answers,
        "clarification_questions_history": questions[:3],
        "run_notes": [
            f"Clarification round {next_round} resumed with {len(new_answers)} answer(s): {new_answers}"
        ],
    }


_ROLE_VARIANTS: dict[str, str] = {
    "data analyst": "Business Data Analyst",
    "software engineer": "Software Developer",
    "backend engineer": "Backend Developer",
    "frontend engineer": "Frontend Developer",
    "data engineer": "Analytics Engineer",
    "product manager": "Associate Product Manager",
}

_BROADER_CITY_REGION: dict[str, str] = {
    "bangalore": "Karnataka",
    "bengaluru": "Karnataka",
    "austin": "Texas",
    "dallas": "Texas",
    "houston": "Texas",
    "san francisco": "California",
    "los angeles": "California",
}


def _build_broadened_queries(
    role: str,
    location: str,
    country_code: str,
    seniority: str | None,
    date_range: int | None,
    target_count: int,
    employment_type: str | None = None,
) -> SearchPlan:
    """Build primary, retry_1 (faithful role/filter relaxation), and retry_2 (broader region/window)."""
    pages_needed = max(1, min(6, (target_count + 49) // 50))
    primary_what = f"{seniority} {role}".strip() if seniority else role
    primary = SearchQuerySpec(
        what=primary_what,
        where=location,
        country=country_code,
        max_days_old=date_range,
        employment_type=employment_type,
        results_per_page=min(50, max(10, target_count)),
        max_pages=pages_needed,
        strategy_label="primary",
        filter_changes=["Initial search filters (no broadening applied)"],
    )

    # Retry 1: relax seniority filter or use a faithful role variant without drifting
    retry_1_queries: list[SearchQuerySpec] = []
    r1_days = max(date_range or 30, 60)
    if seniority:
        r1_changes = [f"what: '{primary_what}' -> '{role}' (removed seniority constraint)"]
        if r1_days != date_range:
            r1_changes.append(f"max_days_old: {date_range} -> {r1_days}")
        retry_1_queries.append(
            SearchQuerySpec(
                what=role,
                where=location,
                country=country_code,
                max_days_old=r1_days,
                employment_type=employment_type,
                results_per_page=50,
                max_pages=pages_needed,
                strategy_label="retry_1_relaxed_seniority",
                filter_changes=r1_changes,
            )
        )
        r1_what = role
    else:
        variant = _ROLE_VARIANTS.get(role.strip().lower())
        r1_what = variant or role
        r1_changes: list[str] = []
        if variant and variant != role:
            r1_changes.append(f"what: '{role}' -> '{variant}' (faithful role variant)")
        if r1_days != date_range:
            r1_changes.append(f"max_days_old: {date_range} -> {r1_days}")
        if not r1_changes:
            r1_changes.append("results_per_page widened to 50 (kept role/location)")
        retry_1_queries.append(
            SearchQuerySpec(
                what=r1_what,
                where=location,
                country=country_code,
                max_days_old=r1_days,
                employment_type=employment_type,
                results_per_page=50,
                max_pages=pages_needed,
                strategy_label="retry_1_role_variant_and_window",
                filter_changes=r1_changes,
            )
        )

    # Retry 2: conservatively broaden location to state/region while preserving the requested role
    loc_clean = location.strip()
    if "," in loc_clean:
        broader_location = loc_clean.split(",")[-1].strip()
    else:
        broader_location = _BROADER_CITY_REGION.get(loc_clean.lower(), country_code.upper())
    if broader_location.lower() == loc_clean.lower():
        broader_location = country_code.upper()

    r2_changes: list[str] = []
    if r1_what != role:
        r2_changes.append(f"what: '{r1_what}' -> '{role}' (restored core role)")
    if broader_location.lower() != loc_clean.lower():
        r2_changes.append(f"where: '{location}' -> '{broader_location}' (broadened geography)")
    if r1_days != 90:
        r2_changes.append(f"max_days_old: {r1_days} -> 90")
    if employment_type is not None:
        r2_changes.append(f"employment_type: '{employment_type}' -> None (relaxed employment filter)")
    if not r2_changes:
        r2_changes.append("max_days_old: widened to 90 days")

    retry_2_queries = [
        SearchQuerySpec(
            what=role,
            where=broader_location,
            country=country_code,
            max_days_old=90,
            employment_type=None,  # Relax employment type on second broadening retry
            results_per_page=50,
            max_pages=pages_needed,
            strategy_label="retry_2_broadened_location",
            filter_changes=r2_changes,
        )
    ]

    return SearchPlan(
        primary_queries=[primary],
        retry_1_queries=retry_1_queries,
        retry_2_queries=retry_2_queries,
    )


def plan_search(state: ScoutState, settings: Settings | None = None) -> dict[str, Any]:
    """Create initial search plan, recording bounded-clarification and fallback assumptions."""
    cfg = settings or get_settings()
    role = state.get("role", "")
    location = state.get("location", "")
    country_code = (state.get("country_code") or "").strip().lower()
    currency = state.get("currency")
    seniority = state.get("seniority")
    date_range = state.get("date_range", 30)
    target_count = state.get("target_posting_count", cfg.default_target_postings)
    employment_type = state.get("employment_type")

    warnings: list[str] = []
    assumptions: list[str] = []
    notes: list[str] = []

    if not country_code:
        country_code = cfg.default_country_code
        if not state.get("currency_explicit"):
            currency = cfg.default_currency
        warnings.append(
            f"Country could not be resolved for '{location}'; explicitly falling back to default "
            f"country='{country_code}' and currency='{currency or cfg.default_currency}'."
        )
        assumptions.append(
            f"Applied configured fallback country='{country_code}' and "
            f"currency='{currency or cfg.default_currency}' after bounded clarification."
        )

    if not state.get("request_is_clear", True):
        warnings.append(
            "Proceeding with search after reaching maximum clarification rounds with incomplete answers."
        )
        assumptions.append(
            f"Used broad request defaults (role='{role}', location='{location}')."
        )
        notes.append("Proceeded to search planning at clarification round limit.")

    plan = _build_broadened_queries(
        role=role,
        location=location,
        country_code=country_code,
        seniority=seniority,
        date_range=date_range,
        target_count=target_count,
        employment_type=employment_type,
    )
    plan.min_posting_threshold = state.get("min_posting_threshold", cfg.min_postings_threshold)
    primary_dicts = [q.model_dump() for q in plan.primary_queries]
    notes.append(
        f"Search plan initialized (country='{country_code}', "
        f"min_posting_threshold={plan.min_posting_threshold}, max_retries={cfg.max_search_retries})."
    )

    return {
        "country_code": country_code,
        "currency": currency,
        "search_plan": plan.model_dump(),
        "search_queries": primary_dicts,
        "warnings": warnings,
        "assumptions": assumptions,
        "run_notes": notes,
    }


def _execute_tool_call_directly(
    search_tool: Any,
    args: dict[str, Any],
    strategy_label: str = "fallback",
) -> tuple[list[dict[str, Any]], dict[str, Any], str | None, bool, str]:
    """Run the search tool with validated arguments and unpack normalized outcomes."""
    raw_output = search_tool.invoke(args)
    parsed = JobSearchResult.model_validate_json(raw_output)
    postings = [p.model_dump() for p in parsed.postings]
    executed_entry = {
        "what": parsed.query_what,
        "where": parsed.query_where,
        "country": parsed.country_code,
        "strategy_label": strategy_label,
        "fetched_count": parsed.fetched_count,
        "total_available_count": parsed.total_available_count,
        "error": parsed.error,
    }
    fatal = bool(parsed.error and parsed.error.startswith("AUTH_ERROR:"))
    return postings, executed_entry, parsed.error, fatal, raw_output


def fetch_jobs(
    state: ScoutState,
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    jobs_provider: JobsProvider | None = None,
) -> dict[str, Any]:
    """Execute job search via genuine LLM tool calling (bind_tools + @tool loop)."""
    cfg = settings or get_settings()
    queries = state.get("search_queries", [])
    retry_count = state.get("search_retry_count", 0)
    target_count = state.get("target_posting_count", cfg.default_target_postings)

    provider = jobs_provider or AdzunaJobsProvider(settings=cfg)
    search_tool = create_adzuna_search_tool(provider)

    collected_postings: list[dict[str, Any]] = []
    executed_queries: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []
    fatal_error = False

    model = llm
    if model is None and cfg.has_gemini_credentials():
        try:
            model = create_chat_model(cfg)
        except LLMConfigurationError as exc:
            warnings.append(str(exc))

    tool_calling_succeeded = False
    if model is not None:
        max_tool_iterations = 4
        try:
            model_with_tools = model.bind_tools([search_tool])
            messages: list[Any] = [
                SystemMessage(content=FETCH_JOBS_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_fetch_jobs_prompt(
                        search_queries=queries,
                        retry_count=retry_count,
                        target_posting_count=target_count,
                    )
                ),
            ]
            for iteration in range(1, max_tool_iterations + 1):
                ai_msg = model_with_tools.invoke(messages)
                messages.append(ai_msg)
                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    break

                tool_calling_succeeded = True
                for call_idx, tc in enumerate(tool_calls, start=1):
                    tc_name = tc.get("name", "")
                    tc_args = tc.get("args") or {}
                    tc_id = tc.get("id") or f"call-{iteration}-{call_idx}"

                    if tc_name != search_tool.name:
                        err_msg = f"Unknown tool requested by model: '{tc_name}'."
                        warnings.append(err_msg)
                        notes.append(f"LLM tool error (iter {iteration}): {err_msg}")
                        messages.append(ToolMessage(content=err_msg, tool_call_id=tc_id))
                        continue

                    try:
                        validated_args = AdzunaSearchInput.model_validate(tc_args)
                    except ValidationError as exc:
                        err_msg = f"Malformed tool arguments for '{tc_name}': {exc}"
                        warnings.append(err_msg)
                        notes.append(f"LLM tool argument validation failed (iter {iteration}): {err_msg}")
                        messages.append(ToolMessage(content=err_msg, tool_call_id=tc_id))
                        continue

                    postings, exec_entry, tool_err, is_fatal, raw_output = _execute_tool_call_directly(
                        search_tool,
                        validated_args.model_dump(),
                        strategy_label=f"llm_tool_call_iter_{iteration}",
                    )
                    collected_postings.extend(postings)
                    executed_queries.append(exec_entry)
                    notes.append(
                        f"LLM invoked tool '{tc_name}' (iter {iteration}, id={tc_id}): "
                        f"what='{validated_args.what}', where='{validated_args.where}', "
                        f"country='{validated_args.country}' -> {len(postings)} posting(s)."
                    )
                    if tool_err:
                        errors.append(tool_err)
                        notes.append(f"Tool '{tc_name}' returned error: {tool_err}")
                    if is_fatal:
                        fatal_error = True

                    messages.append(ToolMessage(content=raw_output, tool_call_id=tc_id))

                if fatal_error:
                    break
            else:
                notes.append(
                    f"Tool-calling loop reached maximum iteration limit ({max_tool_iterations})."
                )
        except Exception as exc:
            warnings.append(
                f"LLM tool-calling failed ({type(exc).__name__}: {exc}); activating documented deterministic fallback."
            )
            notes.append(f"LLM tool-calling exception triggered deterministic fallback: {exc}")

    if not tool_calling_succeeded and not fatal_error:
        if model is not None:
            warnings.append(
                "LLM produced no tool calls for search plan; executing documented deterministic fallback."
            )
        else:
            warnings.append(
                "LLM credentials unavailable for tool calling; executing documented deterministic fallback."
            )
        for q in queries:
            try:
                validated_q = AdzunaSearchInput.model_validate(
                    {
                        "what": q.get("what", state.get("role", "")),
                        "where": q.get("where", state.get("location", "")),
                        "country": q.get("country", state.get("country_code", cfg.default_country_code)),
                        "max_days_old": q.get("max_days_old", 30),
                        "results_per_page": q.get("results_per_page", 50),
                        "max_pages": q.get("max_pages", 2),
                    }
                )
                postings, exec_entry, tool_err, is_fatal, _ = _execute_tool_call_directly(
                    search_tool,
                    validated_q.model_dump(),
                    strategy_label=f"deterministic_fallback_{q.get('strategy_label', 'primary')}",
                )
                collected_postings.extend(postings)
                executed_queries.append(exec_entry)
                notes.append(
                    f"Deterministic fallback invoked tool '{search_tool.name}': "
                    f"what='{validated_q.what}', where='{validated_q.where}', "
                    f"country='{validated_q.country}' -> {len(postings)} posting(s)."
                )
                if tool_err:
                    errors.append(tool_err)
                if is_fatal:
                    fatal_error = True
                    break
            except Exception as exc:
                errors.append(f"Fallback tool execution failed: {exc}")

    return {
        "executed_queries": executed_queries,
        "last_fetch_raw_count": len(collected_postings),
        "last_fetch_queries": executed_queries,
        "raw_job_postings": collected_postings,
        "search_fatal_error": fatal_error,
        "errors": errors,
        "warnings": warnings,
        "run_notes": notes,
    }


def deduplicate_jobs(state: ScoutState) -> dict[str, Any]:
    """Deduplicate raw postings across retries while preserving distinct vacancies."""
    raw = state.get("raw_job_postings", [])
    report = deduplicate_postings(raw)
    serialized = [p.model_dump() for p in report.unique_postings]

    retry_count = state.get("search_retry_count", 0)
    prev_unique = state.get("posting_count", 0) if retry_count > 0 else 0
    attempt_queries = state.get("search_queries") or []
    executed_this_attempt = state.get("last_fetch_queries") or []
    raw_in_attempt = state.get("last_fetch_raw_count")
    if raw_in_attempt is None:
        raw_in_attempt = len(serialized) - prev_unique if retry_count > 0 else len(raw)

    filter_changes: list[str] = []
    for q in attempt_queries:
        for ch in q.get("filter_changes") or []:
            if ch not in filter_changes:
                filter_changes.append(ch)
    if not filter_changes:
        filter_changes = (
            ["Initial search parameters"]
            if retry_count == 0
            else [f"Retry {retry_count} broadened search query"]
        )

    attempt_entry = {
        "attempt": retry_count,
        "phase": "initial" if retry_count == 0 else f"retry_{retry_count}",
        "filter_changes": filter_changes,
        "queries": [
            {
                "what": q.get("what"),
                "where": q.get("where"),
                "country": q.get("country"),
                "max_days_old": q.get("max_days_old"),
                "employment_type": q.get("employment_type"),
                "strategy_label": q.get("strategy_label"),
            }
            for q in attempt_queries
        ],
        "executed_query_counts": [
            {
                "what": eq.get("what"),
                "where": eq.get("where"),
                "fetched_count": eq.get("fetched_count", 0),
                "strategy_label": eq.get("strategy_label"),
                "error": eq.get("error"),
            }
            for eq in executed_this_attempt
        ],
        "raw_fetched_in_attempt": raw_in_attempt,
        "new_unique_in_attempt": max(0, len(serialized) - prev_unique),
        "cumulative_unique_postings": len(serialized),
    }

    return {
        "deduplicated_postings": serialized,
        "posting_count": len(serialized),
        "search_attempts": [attempt_entry],
        "run_notes": [
            f"Attempt {retry_count} ({attempt_entry['phase']}): fetched {raw_in_attempt} raw -> "
            f"{len(serialized)} cumulative unique (+{attempt_entry['new_unique_in_attempt']} new); "
            f"filters={'; '.join(filter_changes)}; dedup removed {report.duplicates_removed} "
            f"(id={report.removed_by_source_id}, url={report.removed_by_url}, "
            f"fingerprint={report.removed_by_fingerprint})."
        ],
    }


def broaden_search(state: ScoutState, settings: Settings | None = None) -> dict[str, Any]:
    """Advance retry counter, select next broadening tier, and document reason & assumptions."""
    cfg = settings or get_settings()
    retry = state.get("search_retry_count", 0) + 1
    posting_count = state.get("posting_count", 0)
    min_threshold = state.get("min_posting_threshold", cfg.min_postings_threshold)
    plan = state.get("search_plan") or {}

    if retry == 1:
        next_queries = plan.get("retry_1_queries") or state.get("search_queries", [])
        default_assumption = "Retry 1 relaxed seniority/recency filters or used a closely related role title variant."
    else:
        next_queries = plan.get("retry_2_queries") or state.get("search_queries", [])
        default_assumption = "Retry 2 broadened the geographic search area and expanded date window to 90 days while keeping the requested role."

    filter_changes: list[str] = []
    for q in next_queries:
        for ch in q.get("filter_changes") or []:
            if ch not in filter_changes:
                filter_changes.append(ch)
    assumption = (
        f"{default_assumption} Exact changes: {'; '.join(filter_changes)}."
        if filter_changes
        else default_assumption
    )

    query_summary = [(q.get("what"), q.get("where"), q.get("country")) for q in next_queries]
    return {
        "search_retry_count": retry,
        "search_queries": next_queries,
        "assumptions": [assumption],
        "run_notes": [
            f"Broadening search (retry {retry}/{cfg.max_search_retries}): "
            f"only {posting_count} unique posting(s) found (< threshold {min_threshold}). "
            f"Filter changes: {filter_changes or ['default broadening']}. "
            f"Next queries: {query_summary}."
        ],
    }


def _check_insufficiency_note(state: ScoutState, cfg: Settings) -> tuple[str | None, list[str]]:
    posting_count = state.get("posting_count", 0)
    min_threshold = state.get("min_posting_threshold", cfg.min_postings_threshold)
    retry_count = state.get("search_retry_count", 0)
    if posting_count < min_threshold:
        reason = (
            f"Insufficient posting volume: {posting_count} unique posting(s) found "
            f"after {retry_count} retry(ies) (threshold={min_threshold}). "
            "Findings are directional only; no missing postings were fabricated."
        )
        return reason, [reason]
    return None, []


def analyse_market(state: ScoutState, settings: Settings | None = None) -> dict[str, Any]:
    """Run deterministic demand, compensation, and skills analysis for <=200 postings."""
    cfg = settings or get_settings()
    postings = state.get("deduplicated_postings", [])
    target_currency = state.get("currency")
    analysis = run_single_pass_analysis(
        postings=postings,
        target_currency=target_currency,
        settings=cfg,
    )
    insuff_reason, extra_warnings = _check_insufficiency_note(state, cfg)

    return {
        "market_analysis": analysis["market_analysis"],
        "compensation_analysis": analysis["compensation_analysis"],
        "skills_analysis": analysis["skills_analysis"],
        "confidence_assessment": analysis["confidence_assessment"],
        "hiring_outlook_decision": analysis["hiring_outlook_decision"],
        "insufficient_data_reason": insuff_reason,
        "warnings": extra_warnings,
        "run_notes": [
            f"Single-pass deterministic analysis completed on {analysis['market_analysis']['total_postings']} posting(s)."
        ],
    }


def analyse_batch_worker(state: BatchWorkerState) -> dict[str, Any]:
    """Process one disjoint posting chunk dispatched via LangGraph Send()."""
    batch_summary = analyse_posting_batch(
        postings=state.get("postings", []),
        target_currency=state.get("target_currency"),
        batch_index=state["batch_index"],
    )
    return {"batch_results": [batch_summary]}


def merge_batch_analyses(state: ScoutState, settings: Settings | None = None) -> dict[str, Any]:
    """Merge parallel batch worker outputs without double counting."""
    cfg = settings or get_settings()
    batches = state.get("batch_results", [])
    merged = merge_batch_results(
        batch_results=batches,
        target_currency=state.get("currency"),
        settings=cfg,
    )
    insuff_reason, extra_warnings = _check_insufficiency_note(state, cfg)
    total = merged["market_analysis"]["total_postings"]

    return {
        "market_analysis": merged["market_analysis"],
        "compensation_analysis": merged["compensation_analysis"],
        "skills_analysis": merged["skills_analysis"],
        "confidence_assessment": merged["confidence_assessment"],
        "hiring_outlook_decision": merged["hiring_outlook_decision"],
        "insufficient_data_reason": insuff_reason,
        "warnings": extra_warnings,
        "run_notes": [
            f"Merged {len(batches)} Send() batch(es) totaling {total} unique posting(s) "
            f"(overlap_detected={merged['market_analysis']['overlap_detected']})."
        ],
    }


def _invoke_brief_llm(model: BaseChatModel, messages: list[Any]) -> tuple[Any, str | None, str | None]:
    """Invoke LLM for structured TalentMarketBrief output.

    Returns:
        (candidate_payload, raw_text_representation, validation_or_parse_error)
    Raises:
        Provider/network exceptions when the LLM call itself fails (timeout, auth, outage).
    """
    # Prefer include_raw=True when supported so raw invalid output is captured for retry feedback
    if hasattr(model, "with_structured_output"):
        try:
            structured = model.with_structured_output(TalentMarketBrief, include_raw=True)
            response = structured.invoke(messages)
            if isinstance(response, dict) and ("parsed" in response or "parsing_error" in response):
                raw_msg = response.get("raw")
                raw_text = str(getattr(raw_msg, "content", raw_msg)) if raw_msg is not None else None
                parsing_error = response.get("parsing_error")
                if parsing_error is not None:
                    return None, raw_text, str(parsing_error)
                return response.get("parsed"), raw_text, None
            return response, str(response), None
        except TypeError:
            # Fake or older model doesn't accept include_raw=True
            try:
                structured = model.with_structured_output(TalentMarketBrief)
                response = structured.invoke(messages)
                return response, str(response), None
            except (ValidationError, ValueError) as exc:
                return None, None, str(exc)
        except (ValidationError, ValueError) as exc:
            return None, None, str(exc)

    raw_msg = model.invoke(messages)
    content = getattr(raw_msg, "content", raw_msg)
    return content, str(content), None


def _activate_fallback_brief(
    state: ScoutState,
    reason: str,
    note_prefix: str,
) -> dict[str, Any]:
    brief = build_deterministic_brief(state, fallback_reason=reason)
    markdown = render_brief_markdown(brief, generation_mode="deterministic_fallback")
    return {
        "structured_brief": brief.model_dump(),
        "markdown_brief": markdown,
        "brief_generation_mode": "deterministic_fallback",
        "brief_candidate_raw": None,
        "brief_candidate_error": None,
        "brief_validation_error": None,
        "warnings": [f"Brief deterministic fallback activated: {reason}"],
        "run_notes": [f"{note_prefix}: {reason}"],
    }


def generate_brief(
    state: ScoutState,
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Synthesize qualitative TalentMarketBrief via LLM with safe deterministic fallback."""
    cfg = settings or get_settings()
    attempts = state.get("brief_validation_attempts", 0) + 1

    model = llm
    if model is None and cfg.has_gemini_credentials():
        try:
            model = create_chat_model(cfg)
        except LLMConfigurationError as exc:
            out = _activate_fallback_brief(
                state,
                reason=str(exc),
                note_prefix=f"Brief generation attempt {attempts} fallback",
            )
            out["brief_validation_attempts"] = attempts
            return out

    if model is None:
        out = _activate_fallback_brief(
            state,
            reason="LLM credentials unavailable.",
            note_prefix=f"Brief generation attempt {attempts} deterministic fallback",
        )
        out["brief_validation_attempts"] = attempts
        return out

    run_context = {
        "original_request": state.get("raw_request") or {},
        "questions_asked": state.get("clarification_questions_history") or state.get("clarification_questions") or [],
        "answers_received": state.get("clarification_answers") or [],
        "search_retries": state.get("search_retry_count", 0),
        "search_attempt_details": state.get("search_attempts") or [],
        "assumptions": state.get("assumptions") or [],
        "warnings": state.get("warnings") or [],
        "errors": state.get("errors") or [],
    }
    prompt = build_brief_synthesis_prompt(
        role=state.get("role", ""),
        location=state.get("location", ""),
        market_analysis=state.get("market_analysis") or {},
        compensation_analysis=state.get("compensation_analysis") or {},
        skills_analysis=state.get("skills_analysis") or {},
        confidence_assessment=state.get("confidence_assessment") or {},
        hiring_outlook_decision=state.get("hiring_outlook_decision") or {},
        run_context=run_context,
        validation_error=state.get("brief_validation_error"),
        invalid_output=state.get("brief_last_invalid_output"),
    )

    try:
        candidate, raw_text, parse_err = _invoke_brief_llm(
            model,
            [
                SystemMessage(content=BRIEF_SYNTHESIS_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
        )
    except Exception as exc:
        out = _activate_fallback_brief(
            state,
            reason=f"LLM provider error ({type(exc).__name__}: {exc})",
            note_prefix=f"Brief generation attempt {attempts} provider failure fallback",
        )
        out["brief_validation_attempts"] = attempts
        return out

    candidate_dict_or_str = (
        candidate.model_dump() if isinstance(candidate, TalentMarketBrief) else candidate
    )
    return {
        "brief_validation_attempts": attempts,
        "brief_candidate_raw": candidate_dict_or_str,
        "brief_candidate_error": parse_err,
        "brief_last_invalid_output": raw_text,
        "run_notes": [
            f"Brief LLM synthesis attempt {attempts} completed"
            + (f" with parse error: {parse_err}" if parse_err else ".")
        ],
    }


def validate_brief(state: ScoutState, settings: Settings | None = None) -> dict[str, Any]:
    """Validate LLM brief against TalentMarketBrief & grounding rules; fall back safely on exhaustion."""
    cfg = settings or get_settings()
    attempts = state.get("brief_validation_attempts", 0)

    # Already fell back inside generate_brief (e.g., no LLM key or LLM timeout/outage)
    if state.get("brief_generation_mode") == "deterministic_fallback" and state.get("structured_brief"):
        validated = TalentMarketBrief.model_validate(state["structured_brief"])
        return {
            "structured_brief": validated.model_dump(),
            "markdown_brief": state.get("markdown_brief")
            or render_brief_markdown(validated, generation_mode="deterministic_fallback"),
            "brief_validation_error": None,
            "run_notes": ["Brief validation confirmed deterministic fallback output."],
        }

    parse_err = state.get("brief_candidate_error")
    candidate = state.get("brief_candidate_raw")
    validation_failure: str | None = parse_err

    if validation_failure is None:
        if candidate is None:
            validation_failure = "LLM returned empty structured brief output."
        else:
            try:
                validated = validate_and_ground_brief(candidate, state)
                markdown = render_brief_markdown(validated, generation_mode="llm_synthesized")
                return {
                    "structured_brief": validated.model_dump(),
                    "markdown_brief": markdown,
                    "brief_generation_mode": "llm_synthesized",
                    "brief_validation_error": None,
                    "run_notes": [
                        f"Brief Pydantic & grounding validation passed on attempt {attempts}."
                    ],
                }
            except (ValidationError, ValueError) as exc:
                validation_failure = str(exc)

    # Validation failed — retry if below limit, otherwise activate deterministic fallback
    if attempts < cfg.max_brief_validation_retries:
        return {
            "brief_validation_error": validation_failure,
            "warnings": [
                f"Brief validation failed on attempt {attempts}/{cfg.max_brief_validation_retries}; retrying with feedback."
            ],
            "run_notes": [
                f"Brief validation attempt {attempts} failed: {validation_failure}"
            ],
        }

    fallback = _activate_fallback_brief(
        state,
        reason=f"Validation failed after {attempts} attempt(s): {validation_failure}",
        note_prefix=f"Brief validation retries exhausted (attempt {attempts}); deterministic fallback activated",
    )
    fallback["errors"] = [f"LLM brief validation exhausted ({attempts} attempt(s)): {validation_failure}"]
    return fallback
