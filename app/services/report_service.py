"""Report formatting, grounding validation, and deterministic fallback brief builder."""

import re
from typing import Any

from pydantic import ValidationError

from app.schemas.report import (
    HiringOutlook,
    InsightItem,
    Recommendations,
    RunNotes,
    TalentMarketBrief,
)

_CURRENCY_NUMBER_RE = re.compile(
    r"(?:[\$\u20ac\u00a3\u20b9]|USD|INR|GBP|EUR|CAD|AUD|SGD|CHF|NZD|ZAR)\s*\d",
    re.IGNORECASE,
)
_PERCENTILE_TOKEN_RE = re.compile(r"\bP(?:25|50|75)\b", re.IGNORECASE)
_NUMERIC_SALARY_PATTERNS = (
    _CURRENCY_NUMBER_RE,
    re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*(?:-|–|—|to)\s*\d[\d,]*(?:\.\d+)?\b", re.I),
    re.compile(r"\b\d{1,3}(?:,\d{3})+\b"),
    re.compile(r"\b\d{4,}\b"),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:k|m|lpa|lakhs?|crores?)\b", re.I),
    re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:/\s*(?:hr|hour|mo|month|yr|year|annum)|per\s+(?:hour|month|year|annum))\b",
        re.I,
    ),
)


def _contains_unsupported_salary_band(text: str) -> bool:
    """Detect currency-prefixed or bare numeric salary figures/ranges."""
    cleaned = _PERCENTILE_TOKEN_RE.sub("", text or "")
    return any(pattern.search(cleaned) for pattern in _NUMERIC_SALARY_PATTERNS)


def _format_money(value: float | None, currency: str) -> str:
    if value is None:
        return "N/A"
    return f"{currency} {value:,.0f}"


_OUTLOOK_TO_DEMAND_SIGNAL = {
    "High Advertised Demand": "High Advertised Demand",
    "Competitive": "Moderate Advertised Demand",
    "Favourable": "Low Advertised Demand",
    "Insufficient Data / Cannot Determine": "Insufficient Data / Cannot Determine",
}


def _format_ref_list(refs: list[dict[str, Any]] | None, limit: int = 3) -> list[str]:
    out: list[str] = []
    for ref in (refs or []):
        val = ref.get("ref") or ref.get("url") or (
            f"{ref.get('title')} @ {ref.get('company')} (id:{ref.get('source_id', 'n/a')})"
        )
        if val and str(val) not in out:
            out.append(str(val))
        if len(out) >= limit:
            break
    return out


def build_deterministic_brief(
    state: dict[str, Any],
    fallback_reason: str | None = None,
) -> TalentMarketBrief:
    """Build a strictly grounded Pydantic TalentMarketBrief from computed ScoutState analytics."""
    role = state.get("role") or "Target Role"
    location = state.get("location") or "Target Location"
    market = state.get("market_analysis") or {}
    comp = state.get("compensation_analysis") or {}
    skills = state.get("skills_analysis") or {}
    conf = state.get("confidence_assessment") or {}
    outlook_data = state.get("hiring_outlook_decision") or {}

    total_postings = market.get("total_postings", state.get("posting_count", 0))
    unique_employers = market.get("unique_employers", 0)
    demand_refs = _format_ref_list(market.get("evidence_refs"), limit=3)
    comp_refs = _format_ref_list(comp.get("evidence_refs"), limit=3)
    skills_refs = _format_ref_list(skills.get("evidence_refs"), limit=3)

    fallback_prefix = "[Deterministic Fallback Brief] " if fallback_reason else ""

    classification = outlook_data.get("classification", "Insufficient Data / Cannot Determine")
    demand_signal = outlook_data.get("advertised_demand_signal") or _OUTLOOK_TO_DEMAND_SIGNAL.get(
        classification, "Insufficient Data / Cannot Determine"
    )

    # 1. Summary
    if total_postings == 0:
        summary = (
            f"{fallback_prefix}Search attempts for {role} in {location} yielded 0 unique job postings after "
            f"{state.get('search_retry_count', 0)} broadening retry(ies). "
            "Advertised demand signal cannot be determined without usable posting data, and no postings or metrics were fabricated."
        )
    else:
        top_emps = ", ".join(e["name"] for e in (market.get("top_employers") or [])[:3]) or "multiple employers"
        summary = (
            f"{fallback_prefix}Analysis of {total_postings} deduplicated job posting(s) for {role} in {location} "
            f"shows active hiring across {unique_employers} identified employer(s), led by {top_emps}. "
            f"Advertised demand signal is {demand_signal} (classification: {classification}) "
            "based on observable posting volume, employer spread, and compensation coverage; candidate supply is not measured."
        )

    # 2. Insights across all 3 mandatory dimensions
    insights: list[InsightItem] = []

    demand_conf = conf.get("demand", "LOW")
    top_loc = (market.get("location_distribution") or [{}])[0]
    loc_text = (
        f"Top location concentration is {top_loc.get('location')} ({top_loc.get('count')} posting(s))."
        if top_loc.get("location")
        else ""
    )
    insights.append(
        InsightItem(
            finding=(
                f"Observed {total_postings} unique posting(s) across {unique_employers} employer(s). {loc_text}".strip()
            ),
            confidence=demand_conf,
            supporting_postings_count=total_postings,
            evidence_refs=demand_refs,
        )
    )

    comp_conf = conf.get("compensation", "LOW")
    currency = comp.get("currency", state.get("currency") or "USD")
    valid_comp_n = comp.get("normalized_salary_count", comp.get("valid_sample_count", 0))
    disclosed_comp_n = comp.get("disclosed_salary_count", 0)
    parsed_comp_n = comp.get("parsed_salary_count", disclosed_comp_n)
    disclosed_pct = comp.get("disclosed_percentage", 0.0)
    excl_invalid = comp.get("excluded_invalid_amount_count", 0)
    excl_unknown = comp.get("excluded_unknown_period_count", 0)
    excl_currency = comp.get("excluded_currency_mismatch_count", 0)
    if (disclosed_comp_n > 0 or valid_comp_n > 0) and not comp_refs:
        comp_refs = demand_refs

    excl_parts: list[str] = []
    if excl_invalid > 0:
        excl_parts.append(f"{excl_invalid} invalid amount(s)")
    if excl_unknown > 0:
        excl_parts.append(f"{excl_unknown} unknown pay period")
    if excl_currency > 0:
        excl_parts.append(f"{excl_currency} currency mismatch")
    excl_detail = "; ".join(excl_parts) if excl_parts else "none excluded"

    if comp.get("status") == "available":
        comp_finding = (
            f"Compensation funnel ({total_postings} postings): {disclosed_comp_n} disclosed ({disclosed_pct}%), "
            f"{parsed_comp_n} parsed, {valid_comp_n} valid normalized annual sample(s) "
            f"(exclusions: {excl_detail}): "
            f"median {_format_money(comp.get('median_salary'), currency)}, "
            f"middle 50% (P25–P75) {_format_money(comp.get('p25_salary'), currency)} to "
            f"{_format_money(comp.get('p75_salary'), currency)} "
            f"(range {_format_money(comp.get('min_salary'), currency)}–{_format_money(comp.get('max_salary'), currency)})."
        )
    elif comp.get("status") == "limited_single_sample":
        comp_finding = (
            f"Insufficient for a reliable market benchmark ({total_postings} postings): {disclosed_comp_n} disclosed "
            f"({disclosed_pct}%), {parsed_comp_n} parsed, yielding only 1 valid annual-normalized sample "
            f"({_format_money(comp.get('median_salary'), currency)}; exclusions: {excl_detail}). "
            "P25–P75 interquartile range is unavailable."
        )
    else:
        unavailable_reason = excl_detail if excl_parts else "no postings disclosed salary"
        comp_finding = (
            f"Compensation benchmarks are unavailable: {disclosed_comp_n} of {total_postings} posting(s) "
            f"({disclosed_pct}%) disclosed salary ({parsed_comp_n} parsed), yielding 0 valid normalized salary sample(s) "
            f"({unavailable_reason}). Median and P25–P75 cannot be calculated."
        )
    insights.append(
        InsightItem(
            finding=comp_finding,
            confidence=comp_conf,
            supporting_postings_count=valid_comp_n,
            evidence_refs=comp_refs,
        )
    )

    skills_conf = conf.get("skills", "LOW")
    observed_skills = skills.get("observed_skills") or []
    if observed_skills:
        top_3 = ", ".join(
            f"{s['skill']} ({s['posting_count']}/{total_postings}, {s['percentage']}%)"
            for s in observed_skills[:5]
        )
        skills_finding = f"Most frequently requested skills (counted at most once per posting): {top_3}."
        skills_support = observed_skills[0]["posting_count"]
        if not skills_refs:
            skills_refs = demand_refs
    else:
        skills_finding = "No recurring canonical skills could be extracted from the available posting descriptions."
        skills_support = 0
        skills_refs = []
    insights.append(
        InsightItem(
            finding=skills_finding,
            confidence=skills_conf,
            supporting_postings_count=skills_support,
            evidence_refs=skills_refs,
        )
    )

    # 3. Recommendations
    top_title = (market.get("top_titles") or [{}])[0].get("title") or role
    if comp.get("status") == "available":
        salary_band = (
            f"{_format_money(comp.get('p25_salary'), currency)} – "
            f"{_format_money(comp.get('p75_salary'), currency)} per year "
            f"(based on P25–P75 across n={valid_comp_n} postings)"
        )
    elif comp.get("status") == "limited_single_sample":
        salary_band = (
            "Unavailable — only 1 valid normalized salary sample; insufficient for a reliable market benchmark."
        )
    else:
        salary_band = (
            "Unavailable — 0 valid normalized salary samples; cannot recommend a salary band without fabricating estimates."
        )

    top_skill_names = [s["skill"] for s in observed_skills[:6]]
    recommendations = Recommendations(
        suggested_job_title=top_title,
        suggested_salary_band=salary_band,
        top_skills_to_emphasize=top_skill_names,
        rationale=(
            "Title aligns with highest-frequency observed postings; skills reflect distinct posting prevalence."
        ),
    )

    # 4. Hiring Outlook / Advertised Demand Signal
    hiring_outlook = HiringOutlook(
        classification=classification,
        advertised_demand_signal=demand_signal,
        reason=outlook_data.get(
            "reason",
            "Advertised demand signal cannot be determined due to insufficient verified demand evidence.",
        ),
        evidence_basis=outlook_data.get("evidence_basis", []),
        supply_limitation_note=outlook_data.get(
            "supply_limitation_note",
            (
                "Job-posting data reflects advertised employer demand only; "
                "it does not directly measure candidate supply, applicant competition, or talent shortages."
            ),
        ),
    )

    # 5. Run Notes
    limitations = list(comp.get("limitations") or [])
    if conf.get("heuristic_note"):
        limitations.append(conf["heuristic_note"])
    if state.get("insufficient_data_reason"):
        limitations.append(str(state["insufficient_data_reason"]))
    if skills.get("empty_description_count", 0) > 0:
        limitations.append(
            f"{skills['empty_description_count']} posting(s) had empty descriptions, reducing skill coverage."
        )

    assumptions = list(dict.fromkeys(state.get("assumptions") or []))
    warnings_list = list(dict.fromkeys((state.get("warnings") or []) + (state.get("errors") or [])))
    if fallback_reason:
        warnings_list.append(f"Deterministic brief fallback used: {fallback_reason}")

    run_notes = RunNotes(
        original_request=state.get("raw_request") or {},
        questions_asked=state.get("clarification_questions_history") or state.get("clarification_questions") or [],
        answers_received=state.get("clarification_answers") or [],
        postings_analysed=total_postings,
        search_retries=state.get("search_retry_count", 0),
        search_attempt_details=list(state.get("search_attempts") or []),
        assumptions=assumptions,
        data_limitations=list(dict.fromkeys(limitations)),
        warnings_or_failures=list(dict.fromkeys(warnings_list)),
    )

    return TalentMarketBrief(
        summary=summary,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=hiring_outlook,
        run_notes=run_notes,
    )


def validate_and_ground_brief(raw_candidate: Any, state: dict[str, Any]) -> TalentMarketBrief:
    """Validate candidate brief via Pydantic and enforce deterministic grounding guardrails.

    Raises:
        ValueError | ValidationError: If schema validation fails or the LLM invented
        impossible counts, unauthorized outlook classifications, or unbacked salaries.
    """
    if isinstance(raw_candidate, str):
        brief = TalentMarketBrief.model_validate_json(raw_candidate)
    elif isinstance(raw_candidate, TalentMarketBrief):
        brief = raw_candidate
    elif isinstance(raw_candidate, dict):
        brief = TalentMarketBrief.model_validate(raw_candidate)
    else:
        raise ValueError(f"Unsupported brief candidate type: {type(raw_candidate).__name__}")

    market = state.get("market_analysis") or {}
    comp = state.get("compensation_analysis") or {}
    skills = state.get("skills_analysis") or {}
    outlook_data = state.get("hiring_outlook_decision") or {}
    total_postings = int(market.get("total_postings", state.get("posting_count", 0)))

    # Guardrail 1: No hallucinated supporting posting counts above analysed volume,
    # and every positive-count insight must carry traceable evidence_refs when evidence exists.
    has_any_evidence = bool(
        market.get("evidence_refs") or comp.get("evidence_refs") or skills.get("evidence_refs")
    )
    for idx, item in enumerate(brief.insights):
        if item.supporting_postings_count > total_postings:
            raise ValueError(
                f"Insight #{idx + 1} claims supporting_postings_count={item.supporting_postings_count}, "
                f"which exceeds total analysed postings ({total_postings})."
            )
        if item.supporting_postings_count > 0 and has_any_evidence and not item.evidence_refs:
            raise ValueError(
                f"Insight #{idx + 1} reports supporting_postings_count={item.supporting_postings_count} "
                "without traceable evidence_refs."
            )

    # Guardrail 2: No fabricated numeric salary band (currency-prefixed or bare numbers) without reliable evidence
    has_reliable_comp = (
        comp.get("status") == "available"
        and int(comp.get("valid_sample_count", 0)) >= 2
        and comp.get("p25_salary") is not None
        and comp.get("p75_salary") is not None
    )
    if not has_reliable_comp and _contains_unsupported_salary_band(
        brief.recommendations.suggested_salary_band
    ):
        raise ValueError(
            "Recommendations proposed a numeric salary band despite insufficient or unavailable normalized salary evidence."
        )

    # Guardrail 3: Anchor deterministic run_notes & hiring_outlook classification / advertised_demand_signal / supply note
    if total_postings == 0 and brief.hiring_outlook.classification != "Insufficient Data / Cannot Determine":
        raise ValueError(
            "Cannot classify hiring outlook as Favourable, Competitive, or High Advertised Demand when 0 postings were analysed."
        )
    expected_outlook = outlook_data.get("classification")
    if expected_outlook and brief.hiring_outlook.classification != expected_outlook:
        raise ValueError(
            f"Hiring outlook '{brief.hiring_outlook.classification}' diverges from deterministic classification '{expected_outlook}'."
        )

    expected_signal = outlook_data.get("advertised_demand_signal") or _OUTLOOK_TO_DEMAND_SIGNAL.get(
        brief.hiring_outlook.classification
    )
    supply_note = outlook_data.get(
        "supply_limitation_note",
        "Job-posting data reflects advertised employer demand only; "
        "it does not directly measure candidate supply, applicant competition, or talent shortages.",
    )
    outlook_updates: dict[str, Any] = {}
    if expected_signal and brief.hiring_outlook.advertised_demand_signal != expected_signal:
        outlook_updates["advertised_demand_signal"] = expected_signal
    if "candidate supply" not in brief.hiring_outlook.supply_limitation_note.lower():
        outlook_updates["supply_limitation_note"] = supply_note
    if outlook_updates:
        brief = brief.model_copy(
            update={
                "hiring_outlook": brief.hiring_outlook.model_copy(update=outlook_updates)
            }
        )

    # Reconcile RunNotes deterministically so audit fields are never dropped or altered
    det_brief = build_deterministic_brief(state)
    merged_assumptions = list(dict.fromkeys(det_brief.run_notes.assumptions + brief.run_notes.assumptions))
    merged_limitations = list(dict.fromkeys(det_brief.run_notes.data_limitations + brief.run_notes.data_limitations))
    merged_warnings = list(dict.fromkeys(det_brief.run_notes.warnings_or_failures + brief.run_notes.warnings_or_failures))

    reconciled_notes = det_brief.run_notes.model_copy(
        update={
            "assumptions": merged_assumptions,
            "data_limitations": merged_limitations,
            "warnings_or_failures": merged_warnings,
        }
    )
    return brief.model_copy(update={"run_notes": reconciled_notes})


def render_brief_json(brief: TalentMarketBrief) -> str:
    """Serialize validated TalentMarketBrief to formatted JSON."""
    return brief.model_dump_json(indent=2)


def render_brief_markdown(
    brief: TalentMarketBrief,
    generation_mode: str | None = None,
) -> str:
    """Render a readable Markdown market brief from a validated TalentMarketBrief."""
    lines: list[str] = [
        "# Talent Market Intelligence Brief",
        "",
    ]
    if generation_mode == "deterministic_fallback":
        lines.extend(
            [
                "> **Mode:** Deterministic Fallback (generated directly from verified market statistics without LLM synthesis)",
                "",
            ]
        )
    elif generation_mode == "llm_synthesized":
        lines.extend(
            [
                "> **Mode:** LLM-Synthesized Qualitative Narrative (grounded in deterministic analytics)",
                "",
            ]
        )

    lines.extend(
        [
            "## Executive Summary",
            brief.summary,
            "",
            "## Hiring Outlook & Advertised Demand Signal",
            f"- **Advertised Demand Signal:** `{brief.hiring_outlook.advertised_demand_signal or brief.hiring_outlook.classification}`",
            f"- **Classification:** `{brief.hiring_outlook.classification}`",
            f"- **Reason:** {brief.hiring_outlook.reason}",
            f"- **Evidence Scope Limitation:** {brief.hiring_outlook.supply_limitation_note}",
        ]
    )
    if brief.hiring_outlook.evidence_basis:
        lines.append("- **Evidence Basis:** " + "; ".join(brief.hiring_outlook.evidence_basis))

    lines.extend(["", "## Key Market Insights"])
    for idx, item in enumerate(brief.insights, start=1):
        lines.append(
            f"{idx}. **[{item.confidence}]** {item.finding} "
            f"*(Supporting postings: {item.supporting_postings_count})*"
        )
        if item.evidence_refs:
            lines.append("   - Evidence: " + ", ".join(item.evidence_refs))

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Suggested Salary Band:** {brief.recommendations.suggested_salary_band}",
            "- **Top Skills to Emphasize:** "
            + (", ".join(brief.recommendations.top_skills_to_emphasize) or "Unavailable"),
        ]
    )
    if brief.recommendations.rationale:
        lines.append(f"- **Rationale:** {brief.recommendations.rationale}")

    lines.extend(
        [
            "",
            "## Run Notes & Data Limitations",
            f"- **Postings Analysed:** {brief.run_notes.postings_analysed}",
            f"- **Search Retries:** {brief.run_notes.search_retries}",
        ]
    )
    if brief.run_notes.search_attempt_details:
        lines.append("- **Search Attempts & Filter Changes:**")
        for att in brief.run_notes.search_attempt_details:
            changes = "; ".join(att.get("filter_changes") or []) or "none"
            lines.append(
                f"  - Attempt {att.get('attempt', 0)} ({att.get('phase', 'initial')}): "
                f"fetched {att.get('raw_fetched_in_attempt', 0)} raw, "
                f"cumulative unique {att.get('cumulative_unique_postings', 0)} "
                f"(filters: {changes})"
            )
    if brief.run_notes.questions_asked:
        lines.append("- **Clarification Questions:** " + " | ".join(brief.run_notes.questions_asked))
    if brief.run_notes.answers_received:
        lines.append("- **Clarification Answers:** " + " | ".join(brief.run_notes.answers_received))
    if brief.run_notes.assumptions:
        lines.append("- **Assumptions:**")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")
    if brief.run_notes.data_limitations:
        lines.append("- **Data Limitations:**")
        for lim in brief.run_notes.data_limitations:
            lines.append(f"  - {lim}")
    if brief.run_notes.warnings_or_failures:
        lines.append("- **Warnings / Failures:**")
        for w in brief.run_notes.warnings_or_failures:
            lines.append(f"  - {w}")

    return "\n".join(lines)
