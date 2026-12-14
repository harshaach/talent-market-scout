"""Tests for Phase 5 deterministic market analysis, search broadening, >200 Send batching, and briefs."""

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.config.settings import Settings
from app.graph.builder import build_scout_graph
from app.schemas.job import JobPosting
from app.schemas.report import TalentMarketBrief
from app.services.jobs_service import AdzunaJobsProvider
from app.services.market_analysis import (
    analyse_posting_batch,
    determine_hiring_outlook,
    evaluate_confidence,
    extract_skills_once_per_posting,
    merge_batch_results,
    run_single_pass_analysis,
)
from app.services.report_service import render_brief_json, render_brief_markdown


def _make_postings(
    count: int,
    *,
    now: datetime | None = None,
    with_salary_every: int = 2,
    include_unknown_period: bool = False,
    currency: str = "USD",
) -> list[JobPosting]:
    ref_now = now or datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    postings: list[JobPosting] = []
    for i in range(count):
        created = (ref_now - timedelta(days=i % 25)).isoformat()
        has_sal = with_salary_every > 0 and (i % with_salary_every == 0)
        if has_sal:
            if include_unknown_period and i % 4 == 0:
                s_min, s_max, period, p_src = 110000.0, 140000.0, "unknown", "unavailable"
            elif i % 6 == 0:
                s_min, s_max, period, p_src = 50.0, 60.0, "hourly", "explicit_text"
            else:
                base = 90000.0 + (i % 10) * 5000.0
                s_min, s_max, period, p_src = base, base + 20000.0, "annual", "explicit_text"
        else:
            s_min, s_max, period, p_src = None, None, "unknown", "unavailable"

        postings.append(
            JobPosting(
                source_id=f"post-{i}",
                title="Senior Data Analyst" if i % 3 == 0 else "Data Analyst",
                company=f"Employer {i % 12}",
                location="Austin, TX" if i % 2 == 0 else "Dallas, TX",
                country_code="us",
                description=(
                    "SQL SQL SQL, Postgres, JS, PyTorch, Tableau, and Python required."
                    if i % 5 != 0
                    else ""
                ),
                created_at=created,
                url=f"https://example.com/jobs/{i}",
                salary_min=s_min,
                salary_max=s_max,
                salary_currency=currency if has_sal else None,
                salary_period=period,
                salary_period_source=p_src,
            )
        )
    return postings


def test_all_three_analysis_dimensions_and_skill_once_per_posting() -> None:
    # Verify Postgres -> PostgreSQL, JS -> JavaScript, PyTorch -> PyTorch, and counted at most once
    skills = extract_skills_once_per_posting(
        "Data Analyst (JS / Postgres)",
        "SQL SQL SQL! Use PostgreSQL, JavaScript, and pytorch daily. SQL again.",
    )
    assert skills == {"SQL", "PostgreSQL", "JavaScript", "PyTorch"}

    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    postings = _make_postings(30, now=now, with_salary_every=2, include_unknown_period=False)
    analysis = run_single_pass_analysis(postings, target_currency="USD", reference_now=now)

    market = analysis["market_analysis"]
    comp = analysis["compensation_analysis"]
    skills_out = analysis["skills_analysis"]

    assert market["total_postings"] == 30
    assert market["unique_employers"] == 12
    assert len(market["top_employers"]) > 0
    assert len(market["location_distribution"]) == 2
    assert market["empty_description_count"] == 6

    assert comp["status"] == "available"
    assert comp["valid_sample_count"] == 15
    assert comp["missing_salary_count"] == 15
    assert comp["disclosed_percentage"] == 50.0
    assert comp["min_salary"] <= comp["p25_salary"] <= comp["median_salary"] <= comp["p75_salary"] <= comp["max_salary"]

    # Skills counted at most once per posting (24 postings have non-empty descriptions)
    sql_entry = next(s for s in skills_out["observed_skills"] if s["skill"] == "SQL")
    assert sql_entry["posting_count"] == 24
    assert len(skills_out["inferred_categories"]) >= 3


def test_missing_salaries_mixed_periods_and_currency_exclusion() -> None:
    postings = [
        # Valid annual
        JobPosting(
            source_id="s1",
            title="Analyst",
            company="Co A",
            location="Austin",
            salary_min=100000,
            salary_max=120000,
            salary_currency="USD",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        # Valid hourly ($50/hr -> $104,000/yr)
        JobPosting(
            source_id="s2",
            title="Analyst",
            company="Co B",
            location="Austin",
            salary_min=50,
            salary_max=50,
            salary_currency="USD",
            salary_period="hourly",
            salary_period_source="explicit_text",
        ),
        # Valid monthly ($10,000/mo -> $120,000/yr)
        JobPosting(
            source_id="s3",
            title="Analyst",
            company="Co C",
            location="Austin",
            salary_min=10000,
            salary_max=10000,
            salary_currency="USD",
            salary_period="monthly",
            salary_period_source="api_metadata",
        ),
        # Unknown period -> MUST be excluded
        JobPosting(
            source_id="s4",
            title="Analyst",
            company="Co D",
            location="Austin",
            salary_min=95000,
            salary_max=115000,
            salary_currency="USD",
            salary_period="unknown",
            salary_period_source="unavailable",
        ),
        # Currency mismatch (EUR vs USD) -> MUST be excluded
        JobPosting(
            source_id="s5",
            title="Analyst",
            company="Co E",
            location="Austin",
            salary_min=80000,
            salary_max=90000,
            salary_currency="EUR",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        # Missing salary -> never 0
        JobPosting(
            source_id="s6",
            title="Analyst",
            company="Co F",
            location="Austin",
        ),
    ]

    result = run_single_pass_analysis(postings, target_currency="USD")
    comp = result["compensation_analysis"]

    assert comp["status"] == "available"
    assert comp["disclosed_salary_count"] == 5
    assert comp["missing_salary_count"] == 1
    assert comp["excluded_unknown_period_count"] == 1
    assert comp["excluded_currency_mismatch_count"] == 1
    assert comp["valid_sample_count"] == 3
    # Sorted midpoints: 104000 (hourly), 110000 (annual), 120000 (monthly) -> median = 110000
    assert comp["median_salary"] == 110000.0
    assert comp["min_salary"] == 100000.0
    assert comp["max_salary"] == 120000.0

    # All missing salaries -> status unavailable
    no_sal = run_single_pass_analysis([postings[5]], target_currency="USD")
    assert no_sal["compensation_analysis"]["status"] == "unavailable"
    assert no_sal["compensation_analysis"]["median_salary"] is None


def test_inconsistent_job_data_handled_safely() -> None:
    postings = [
        JobPosting(
            source_id="bad-1",
            title="Niche Specialist",
            company="Unknown Employer",
            location="Unknown Location",
            description="",
            created_at="not-a-valid-date",
            salary_min=80000,
            salary_max=None,
            salary_currency="USD",
            salary_period="annual",
            salary_period_source="explicit_text",
        )
    ]
    res = run_single_pass_analysis(postings, target_currency="USD")
    assert res["market_analysis"]["total_postings"] == 1
    assert res["market_analysis"]["recency_distribution"]["unknown_date"] == 1
    assert res["market_analysis"]["empty_description_count"] == 1
    assert res["compensation_analysis"]["status"] == "limited_single_sample"
    assert res["compensation_analysis"]["median_salary"] == 80000.0


def test_search_broadening_niche_and_zero_results_after_two_retries() -> None:
    seen_queries: list[tuple[str, str]] = []

    def niche_handler(request: httpx.Request) -> httpx.Response:
        what = request.url.params.get("what", "")
        where = request.url.params.get("where", "")
        seen_queries.append((what, where))
        # Return 1 posting on retry 2 only (still below threshold 10)
        if where == "Texas":
            return httpx.Response(
                200,
                json={
                    "count": 1,
                    "results": [
                        {
                            "id": "niche-1",
                            "title": "Quantum Cryo Engineer",
                            "company": {"display_name": "CryoLab"},
                            "location": {"display_name": "Austin, Texas"},
                            "description": "Python and Git.",
                            "redirect_url": "https://example.com/niche-1",
                        }
                    ],
                },
            )
        return httpx.Response(200, json={"count": 0, "results": []})

    cfg = Settings(
        ADZUNA_APP_ID="id",
        ADZUNA_APP_KEY="key",
        MIN_POSTINGS_THRESHOLD=10,
        MAX_SEARCH_RETRIES=2,
    )
    provider = AdzunaJobsProvider(
        settings=cfg,
        transport=httpx.MockTransport(niche_handler),
        backoff_base_seconds=0.0,
    )
    graph = build_scout_graph(checkpointer=MemorySaver(), settings=cfg, jobs_provider=provider)
    res = graph.invoke(
        {"raw_request": {"role": "Quantum Cryo Engineer", "location": "Austin, Texas", "seniority": "Senior"}},
        config={"configurable": {"thread_id": "niche-retry-1"}},
    )

    assert res["search_retry_count"] == 2
    assert res["posting_count"] == 1
    assert "Insufficient posting volume" in (res.get("insufficient_data_reason") or "")
    # Verify broadening stayed faithful to role & location
    assert ("Senior Quantum Cryo Engineer", "Austin, Texas") in seen_queries
    assert ("Quantum Cryo Engineer", "Austin, Texas") in seen_queries
    assert ("Quantum Cryo Engineer", "Texas") in seen_queries
    assert any("Broadening search (retry 1/2)" in n for n in res["run_notes"])
    assert any("Broadening search (retry 2/2)" in n for n in res["run_notes"])

    # Zero results after both retries -> safe low-evidence brief
    zero_provider = AdzunaJobsProvider(
        settings=cfg,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"count": 0, "results": []})),
        backoff_base_seconds=0.0,
    )
    zero_graph = build_scout_graph(checkpointer=MemorySaver(), settings=cfg, jobs_provider=zero_provider)
    zero_res = zero_graph.invoke(
        {"raw_request": {"role": "Unicorn Role", "location": "Austin, Texas"}},
        config={"configurable": {"thread_id": "zero-retry-1"}},
    )
    assert zero_res["search_retry_count"] == 2
    assert zero_res["posting_count"] == 0
    brief = TalentMarketBrief.model_validate(zero_res["structured_brief"])
    assert brief.run_notes.postings_analysed == 0
    assert brief.insights[0].confidence == "LOW"
    assert "0 unique job postings" in brief.summary
    assert brief.hiring_outlook.classification == "Insufficient Data / Cannot Determine"
    assert "0 usable job postings" in brief.hiring_outlook.reason


def test_zero_and_insufficient_postings_outlook_regression() -> None:
    cfg = Settings(min_postings_threshold=15)
    # 1. Zero postings
    zero_out = determine_hiring_outlook(
        {"total_postings": 0, "unique_employers": 0, "recency_distribution": {}},
        {},
        {"observed_skills": []},
        cfg,
    )
    assert zero_out["classification"] == "Insufficient Data / Cannot Determine"
    assert "0 usable job postings" in zero_out["reason"]

    # 2. Insufficient postings (1 or 2 postings)
    for count in (1, 2):
        small_out = determine_hiring_outlook(
            {"total_postings": count, "unique_employers": count, "recency_distribution": {}},
            {},
            {"observed_skills": []},
            cfg,
        )
        assert small_out["classification"] == "Insufficient Data / Cannot Determine"
        assert f"only {count} usable posting(s)" in small_out["reason"].lower()

    # 3. Unidentified employers (<5 postings with 0 identified employers)
    anon_out = determine_hiring_outlook(
        {"total_postings": 4, "unique_employers": 0, "recency_distribution": {}},
        {},
        {"observed_skills": []},
        cfg,
    )
    assert anon_out["classification"] == "Insufficient Data / Cannot Determine"


def test_default_min_postings_threshold_15_triggers_broaden_on_10_postings() -> None:
    cfg = Settings(ADZUNA_APP_ID="id", ADZUNA_APP_KEY="key", GEMINI_API_KEY="")
    assert cfg.min_postings_threshold == 15

    def handler(req: httpx.Request) -> httpx.Response:
        what = req.url.params.get("what", "")
        where = req.url.params.get("where", "")
        if "Senior" in what:
            items = _make_postings(10)
        elif where == "Texas":
            items = _make_postings(17)[12:]
        else:
            items = _make_postings(12)[10:]
        payload = {
            "count": len(items),
            "results": [
                {
                    "id": p.source_id,
                    "title": p.title,
                    "company": {"display_name": p.company},
                    "location": {"display_name": p.location},
                    "description": p.description,
                    "redirect_url": p.url,
                }
                for p in items
            ],
        }
        return httpx.Response(200, json=payload)

    provider = AdzunaJobsProvider(
        settings=cfg,
        transport=httpx.MockTransport(handler),
        backoff_base_seconds=0.0,
    )
    graph = build_scout_graph(checkpointer=MemorySaver(), settings=cfg, jobs_provider=provider)
    res = graph.invoke(
        {"raw_request": {"role": "Software Engineer", "location": "Austin, Texas", "seniority": "Senior"}},
        config={"configurable": {"thread_id": "threshold-15-retry-regression"}},
    )
    assert res["search_retry_count"] == 2
    assert res["posting_count"] == 17


def _run_graph_with_n_postings(n: int) -> dict[str, Any]:
    postings = [p.model_dump() for p in _make_postings(n, with_salary_every=2)]
    cfg = Settings(
        min_postings_threshold=15,
        batch_size_threshold=200,
        batch_chunk_size=50,
    )

    def fake_fetch(state):
        return {
            "executed_queries": state.get("search_queries", []),
            "raw_job_postings": postings,
        }

    graph = build_scout_graph(
        checkpointer=MemorySaver(),
        settings=cfg,
        node_overrides={"fetch_jobs": fake_fetch},
    )
    return graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Austin, Texas"}},
        config={"configurable": {"thread_id": f"batch-boundary-{n}"}},
    )


def test_boundary_200_201_250_and_325_postings_send_batching() -> None:
    # 200 -> single-pass analyse_market (not Send)
    res_200 = _run_graph_with_n_postings(200)
    assert res_200["posting_count"] == 200
    assert res_200["market_analysis"]["total_postings"] == 200
    assert res_200["market_analysis"]["batches_merged"] == 1
    assert any("Single-pass deterministic analysis" in n for n in res_200["run_notes"])

    # 201 -> Send fan-out into 5 batches (50, 50, 50, 50, 1)
    res_201 = _run_graph_with_n_postings(201)
    assert res_201["posting_count"] == 201
    assert res_201["market_analysis"]["total_postings"] == 201
    assert res_201["market_analysis"]["batches_merged"] == 5
    assert res_201["market_analysis"]["overlap_detected"] is False
    assert any("Send() batch(es)" in n for n in res_201["run_notes"])

    # 250 -> Send fan-out into 5 batches of 50; compare exact parity vs single-pass
    res_250 = _run_graph_with_n_postings(250)
    assert res_250["market_analysis"]["total_postings"] == 250
    assert res_250["market_analysis"]["batches_merged"] == 5
    direct_250 = run_single_pass_analysis(_make_postings(250, with_salary_every=2), target_currency="USD")
    assert res_250["compensation_analysis"]["median_salary"] == direct_250["compensation_analysis"]["median_salary"]
    assert res_250["compensation_analysis"]["p25_salary"] == direct_250["compensation_analysis"]["p25_salary"]
    assert res_250["skills_analysis"]["observed_skills"] == direct_250["skills_analysis"]["observed_skills"]

    # 325 -> larger dataset (7 batches) with zero double counting
    res_325 = _run_graph_with_n_postings(325)
    assert res_325["market_analysis"]["total_postings"] == 325
    assert res_325["market_analysis"]["batches_merged"] == 7
    brief_325 = TalentMarketBrief.model_validate(res_325["structured_brief"])
    assert brief_325.run_notes.postings_analysed == 325


def test_merge_batch_results_prevents_double_counting_on_overlap() -> None:
    p_slice = _make_postings(10)
    b1 = analyse_posting_batch(p_slice[:6], target_currency="USD", batch_index=0)
    b2 = analyse_posting_batch(p_slice[4:], target_currency="USD", batch_index=1)  # 2 overlapping IDs
    merged = merge_batch_results([b1, b2], target_currency="USD")
    single = run_single_pass_analysis(p_slice, target_currency="USD")
    assert merged["market_analysis"]["overlap_detected"] is True
    assert merged["market_analysis"]["total_postings"] == 10
    assert merged["skills_analysis"]["observed_skills"] == single["skills_analysis"]["observed_skills"]
    assert merged["compensation_analysis"]["median_salary"] == single["compensation_analysis"]["median_salary"]


def test_phase5_single_pass_vs_uneven_batches_equivalence() -> None:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    postings = _make_postings(237, now=now, with_salary_every=2, include_unknown_period=True)

    single = run_single_pass_analysis(postings, target_currency="USD", reference_now=now)

    # Uneven slices: 37 + 63 + 19 + 81 + 37 = 237
    slices = [
        postings[0:37],
        postings[37:100],
        postings[100:119],
        postings[119:200],
        postings[200:237],
    ]
    batches = [
        analyse_posting_batch(chunk, target_currency="USD", batch_index=idx, reference_now=now)
        for idx, chunk in enumerate(slices)
    ]
    merged = merge_batch_results(batches, target_currency="USD")

    assert merged["market_analysis"]["total_postings"] == single["market_analysis"]["total_postings"] == 237
    assert merged["market_analysis"]["unique_employers"] == single["market_analysis"]["unique_employers"]
    assert merged["market_analysis"]["top_employers"] == single["market_analysis"]["top_employers"]
    assert merged["market_analysis"]["location_distribution"] == single["market_analysis"]["location_distribution"]
    assert merged["market_analysis"]["recency_distribution"] == single["market_analysis"]["recency_distribution"]
    assert merged["market_analysis"]["median_age_days"] == single["market_analysis"]["median_age_days"]
    assert merged["compensation_analysis"] == single["compensation_analysis"]
    assert merged["skills_analysis"] == single["skills_analysis"]
    assert merged["hiring_outlook_decision"] == single["hiring_outlook_decision"]
    assert merged["confidence_assessment"] == single["confidence_assessment"]


def test_confidence_heuristics_and_hiring_outlook_classifications() -> None:
    cfg = Settings(
        min_postings_threshold=15,
        confidence_high_min_postings=25,
        confidence_medium_min_postings=10,
        confidence_high_min_salary_samples=10,
        confidence_high_min_salary_coverage=0.35,
    )

    # Favourable: small volume & few employers
    low_market = {"total_postings": 5, "unique_employers": 3, "median_age_days": 4.0, "recency_distribution": {}}
    low_comp = {"valid_sample_count": 1, "disclosed_percentage": 20.0}
    low_skills = {"postings_with_descriptions": 4, "observed_skills": []}
    conf_low = evaluate_confidence(low_market, low_comp, low_skills, cfg)
    assert conf_low["demand"] == "LOW"
    assert "heuristic thresholds" in conf_low["heuristic_note"]
    out_fav = determine_hiring_outlook(low_market, low_comp, low_skills, cfg)
    assert out_fav["classification"] == "Favourable"
    assert out_fav["advertised_demand_signal"] == "Low Advertised Demand"
    assert "does not directly measure candidate supply" in out_fav["supply_limitation_note"]

    # Competitive / Moderate Advertised Demand: moderate-high volume across multiple employers
    mid_market = {"total_postings": 20, "unique_employers": 9, "median_age_days": 8.0, "recency_distribution": {}}
    mid_comp = {"valid_sample_count": 6, "disclosed_percentage": 30.0, "p25_salary": 90000, "p75_salary": 110000}
    mid_skills = {"postings_with_descriptions": 18, "observed_skills": [{"skill": "SQL", "percentage": 75.0}]}
    out_comp = determine_hiring_outlook(mid_market, mid_comp, mid_skills, cfg)
    assert out_comp["classification"] == "Competitive"
    assert out_comp["advertised_demand_signal"] == "Moderate Advertised Demand"

    # High Advertised Demand: high volume + many employers + aged openings (aged median downgrades demand confidence to MEDIUM)
    high_market = {
        "total_postings": 50,
        "unique_employers": 18,
        "median_age_days": 26.0,
        "recency_distribution": {"older_than_30d": 15},
    }
    high_comp = {"valid_sample_count": 20, "disclosed_percentage": 40.0, "p25_salary": 90000, "p75_salary": 140000}
    high_skills = {"postings_with_descriptions": 48, "observed_skills": [{"skill": "SQL", "percentage": 80.0}]}
    conf_aged = evaluate_confidence(high_market, high_comp, high_skills, cfg)
    assert conf_aged["demand"] == "MEDIUM"  # Recency check downgraded stale postings
    assert conf_aged["compensation"] == "HIGH"
    out_high = determine_hiring_outlook(high_market, high_comp, high_skills, cfg)
    assert out_high["classification"] == "High Advertised Demand"
    assert out_high["advertised_demand_signal"] == "High Advertised Demand"
    assert "does not measure candidate scarcity" in out_high["reason"].lower()

    # Fresh high volume -> HIGH demand confidence
    fresh_high_market = {**high_market, "median_age_days": 10.0}
    conf_high = evaluate_confidence(fresh_high_market, high_comp, high_skills, cfg)
    assert conf_high["demand"] == "HIGH"


def test_pydantic_json_and_markdown_brief_output() -> None:
    res = _run_graph_with_n_postings(30)
    brief = TalentMarketBrief.model_validate_json(
        render_brief_json(TalentMarketBrief.model_validate(res["structured_brief"]))
    )
    md = render_brief_markdown(brief)
    assert brief.run_notes.postings_analysed == 30
    assert len(brief.insights) == 3
    assert all(i.confidence in {"HIGH", "MEDIUM", "LOW"} for i in brief.insights)
    assert brief.hiring_outlook.classification in {"Favourable", "Competitive", "High Advertised Demand"}
    assert brief.hiring_outlook.advertised_demand_signal in {
        "Low Advertised Demand",
        "Moderate Advertised Demand",
        "High Advertised Demand",
    }
    assert "# Talent Market Intelligence Brief" in md
    assert "## Hiring Outlook & Advertised Demand Signal" in md
    assert "## Recommendations" in md
    assert "## Run Notes & Data Limitations" in md


def test_compensation_zero_valid_samples_with_unknown_period_disclosure() -> None:
    from app.services.report_service import build_deterministic_brief

    # Simulate exact observed case: 47 postings, 1 disclosed salary (2.1%) with unknown period -> 0 valid samples
    postings = [
        JobPosting(
            source_id="u-0",
            title="Data Analyst",
            company="Acme Corp",
            location="Bangalore",
            salary_min=1200000.0,
            salary_max=1500000.0,
            salary_currency="INR",
            salary_period="unknown",
            salary_period_source="unavailable",
        )
    ] + [
        JobPosting(
            source_id=f"m-{i}",
            title="Data Analyst",
            company=f"Employer {i % 10}",
            location="Bangalore",
        )
        for i in range(1, 47)
    ]

    analysis = run_single_pass_analysis(postings, target_currency="INR")
    comp = analysis["compensation_analysis"]

    assert comp["total_postings"] == 47
    assert comp["disclosed_salary_count"] == 1
    assert comp["disclosed_percentage"] == 2.1
    assert comp["valid_sample_count"] == 0
    assert comp["excluded_unknown_period_count"] == 1
    assert comp["status"] == "unavailable"
    assert comp["benchmark_reliable"] is False
    assert comp["median_salary"] is None
    assert comp["p25_salary"] is None
    assert comp["p75_salary"] is None
    assert any("unknown" in r.lower() for r in comp["exclusion_reasons"])

    brief = build_deterministic_brief(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "currency": "INR",
            "posting_count": 47,
            **analysis,
        }
    )
    comp_insight = brief.insights[1]
    assert "1 of 47 posting(s) (2.1%) disclosed salary" in comp_insight.finding
    assert "0 valid normalized salary sample(s)" in comp_insight.finding
    assert "unknown pay period" in comp_insight.finding
    assert comp_insight.supporting_postings_count == 0
    assert "Unavailable" in brief.recommendations.suggested_salary_band
    assert "0 valid normalized" in brief.recommendations.suggested_salary_band


def test_compensation_single_valid_sample_labeled_insufficient() -> None:
    from app.services.report_service import build_deterministic_brief

    postings = [
        JobPosting(
            source_id="v-1",
            title="Data Analyst",
            company="FinScale",
            location="Bangalore",
            salary_min=1200000.0,
            salary_max=1400000.0,
            salary_currency="INR",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        JobPosting(
            source_id="u-2",
            title="Data Analyst",
            company="BetaTech",
            location="Bangalore",
            salary_min=900000.0,
            salary_max=1100000.0,
            salary_currency="INR",
            salary_period="unknown",
            salary_period_source="unavailable",
        ),
    ]

    analysis = run_single_pass_analysis(postings, target_currency="INR")
    comp = analysis["compensation_analysis"]

    assert comp["status"] == "limited_single_sample"
    assert comp["valid_sample_count"] == 1
    assert comp["disclosed_salary_count"] == 2
    assert comp["excluded_unknown_period_count"] == 1
    assert comp["benchmark_reliable"] is False
    assert "insufficient for a reliable market benchmark" in comp["benchmark_label"].lower()
    assert comp["p25_salary"] is None
    assert comp["p75_salary"] is None

    brief = build_deterministic_brief(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "currency": "INR",
            "posting_count": 2,
            **analysis,
        }
    )
    assert "Insufficient for a reliable market benchmark" in brief.insights[1].finding
    assert "insufficient for a reliable market benchmark" in brief.recommendations.suggested_salary_band.lower()


def test_mixed_currencies_with_target_currency_none_never_combined() -> None:
    postings = [
        JobPosting(
            source_id="c-in-1",
            title="Data Analyst",
            company="Co A",
            location="Bangalore",
            salary_min=1200000.0,
            salary_max=1200000.0,
            salary_currency="INR",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        JobPosting(
            source_id="c-in-2",
            title="Data Analyst",
            company="Co B",
            location="Bangalore",
            salary_min=1600000.0,
            salary_max=1600000.0,
            salary_currency="INR",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        JobPosting(
            source_id="c-us-1",
            title="Data Analyst",
            company="Co C",
            location="Remote",
            salary_min=150000.0,
            salary_max=150000.0,
            salary_currency="USD",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        JobPosting(
            source_id="c-gb-1",
            title="Data Analyst",
            company="Co D",
            location="Remote",
            salary_min=95000.0,
            salary_max=95000.0,
            salary_currency="GBP",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        JobPosting(
            source_id="c-eu-1",
            title="Data Analyst",
            company="Co E",
            location="Remote",
            salary_min=110000.0,
            salary_max=110000.0,
            salary_currency="EUR",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
    ]

    analysis = run_single_pass_analysis(postings, target_currency=None)
    comp = analysis["compensation_analysis"]

    assert comp["status"] == "available"
    assert comp["currency"] == "INR"
    assert comp["valid_sample_count"] == 2
    assert comp["excluded_currency_mismatch_count"] == 3
    assert comp["median_salary"] == 1400000.0
    assert any("dominant currency INR" in r and "EUR, GBP, USD" in r for r in comp["exclusion_reasons"])

    # Tie (1 USD + 1 EUR) with target_currency=None must NOT average them
    tie_analysis = run_single_pass_analysis(postings[2:4], target_currency=None)
    tie_comp = tie_analysis["compensation_analysis"]
    assert tie_comp["status"] == "limited_single_sample"
    assert tie_comp["valid_sample_count"] == 1
    assert tie_comp["excluded_currency_mismatch_count"] == 1

    # Unspecified currency metadata with target_currency=None must be excluded rather than assumed USD
    unknown_cur_posting = JobPosting(
        source_id="c-unk",
        title="Data Analyst",
        company="Co F",
        location="Remote",
        salary_min=100000.0,
        salary_max=120000.0,
        salary_currency=None,
        salary_period="annual",
        salary_period_source="explicit_text",
    )
    unk_analysis = run_single_pass_analysis([unknown_cur_posting], target_currency=None)
    assert unk_analysis["compensation_analysis"]["status"] == "unavailable"
    assert unk_analysis["compensation_analysis"]["valid_sample_count"] == 0
    assert unk_analysis["compensation_analysis"]["excluded_currency_mismatch_count"] == 1


def test_expanded_skill_normalization_and_single_count_per_posting() -> None:
    p1 = JobPosting(
        source_id="sk-1",
        title="GenAI & Analytics Engineer (psql / Postgres)",
        company="DataCo",
        location="Bangalore",
        description=(
            "Build LLM and LangChain workflows on PostgreSQL, Postgres, Google Analytics (GA4), "
            "TypeScript, TS, and NodeJS. JavaScript is required."
        ),
    )
    p2 = JobPosting(
        source_id="sk-2",
        title="Backend Java & SQL Server Developer",
        company="FinCo",
        location="Bangalore",
        description="Java 17, T-SQL / Microsoft SQL Server, Redis, Kafka, Linux, and C#.",
    )
    extracted_1 = extract_skills_once_per_posting(p1.title, p1.description)
    assert {"PostgreSQL", "LLMs / GenAI", "LangChain", "Google Analytics", "TypeScript", "Node.js", "JavaScript"} <= extracted_1
    assert "Java" not in extracted_1  # Must not falsely match JavaScript

    extracted_2 = extract_skills_once_per_posting(p2.title, p2.description)
    assert {"Java", "SQL Server", "Redis", "Kafka", "Linux", "C#"} <= extracted_2

    analysis = run_single_pass_analysis([p1, p2], target_currency="INR")
    counts = {s["skill"]: s["posting_count"] for s in analysis["skills_analysis"]["observed_skills"]}
    assert counts["PostgreSQL"] == 1  # Not 2 or 3 even though PostgreSQL + Postgres + psql appear
    assert counts["TypeScript"] == 1  # Not 2 for TypeScript + TS
    assert counts["Java"] == 1


def test_compensation_four_stage_funnel_disclosed_parsed_normalized_excluded() -> None:
    postings = [
        JobPosting(
            source_id="fn-valid-1",
            title="Data Analyst",
            company="Co1",
            location="Bangalore",
            salary_min=1000000.0,
            salary_max=1200000.0,
            salary_currency="INR",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        JobPosting(
            source_id="fn-valid-2",
            title="Data Analyst",
            company="Co2",
            location="Bangalore",
            salary_min=100000.0,
            salary_max=100000.0,
            salary_currency="INR",
            salary_period="monthly",
            salary_period_source="explicit_text",
        ),
        JobPosting(
            source_id="fn-inv",
            title="Data Analyst",
            company="Co3",
            location="Bangalore",
            salary_min=0.0,
            salary_max=0.0,
            salary_currency="INR",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        JobPosting(
            source_id="fn-unk",
            title="Data Analyst",
            company="Co4",
            location="Bangalore",
            salary_min=900000.0,
            salary_max=1100000.0,
            salary_currency="INR",
            salary_period="unknown",
            salary_period_source="unavailable",
        ),
        JobPosting(
            source_id="fn-cur",
            title="Data Analyst",
            company="Co5",
            location="Bangalore",
            salary_min=90000.0,
            salary_max=110000.0,
            salary_currency="USD",
            salary_period="annual",
            salary_period_source="explicit_text",
        ),
        JobPosting(
            source_id="fn-none",
            title="Data Analyst",
            company="Co6",
            location="Bangalore",
        ),
    ]
    analysis = run_single_pass_analysis(postings, target_currency="INR")
    comp = analysis["compensation_analysis"]

    assert comp["total_postings"] == 6
    assert comp["disclosed_salary_count"] == 5
    assert comp["parsed_salary_count"] == 4  # fn-inv rejected as invalid bound
    assert comp["normalized_salary_count"] == 2
    assert comp["valid_sample_count"] == 2
    assert comp["excluded_invalid_amount_count"] == 1
    assert comp["excluded_unknown_period_count"] == 1
    assert comp["excluded_currency_mismatch_count"] == 1
    assert comp["total_excluded_count"] == 3
    assert comp["exclusions_breakdown"] == {
        "invalid_amount": 1,
        "unknown_period": 1,
        "currency_mismatch": 1,
    }
    assert any("non-positive salary bounds" in r for r in comp["exclusion_reasons"])


def test_search_broadening_records_exact_filter_changes_and_attempt_counts() -> None:
    cfg = Settings(
        ADZUNA_APP_ID="t_id",
        ADZUNA_APP_KEY="t_key",
        GEMINI_API_KEY="",
        MIN_POSTINGS_THRESHOLD=5,
        MAX_SEARCH_RETRIES=2,
    )
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        # Initial attempt returns 1 posting, retry 1 returns 2 cumulative, retry 2 returns 3 cumulative
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": f"broad-{call_idx}",
                        "title": "Software Engineer",
                        "company": {"display_name": f"Co {call_idx}"},
                        "location": {"display_name": "Austin, TX"},
                        "description": "Python and SQL",
                        "redirect_url": f"https://example.com/jobs/broad-{call_idx}",
                    }
                ],
            },
        )

    provider = AdzunaJobsProvider(
        settings=cfg,
        transport=httpx.MockTransport(handler),
        max_http_retries=0,
        backoff_base_seconds=0.0,
    )
    graph = build_scout_graph(checkpointer=MemorySaver(), settings=cfg, jobs_provider=provider)
    res = graph.invoke(
        {
            "raw_request": {
                "role": "Data Analyst",
                "location": "Austin, TX",
                "country": "us",
                "seniority": "Senior",
                "date_range": 14,
            }
        },
        config={"configurable": {"thread_id": "broaden-audit-1"}},
    )

    attempts = res["search_attempts"]
    assert len(attempts) == 3
    assert attempts[0]["phase"] == "initial"
    assert attempts[0]["raw_fetched_in_attempt"] == 1
    assert attempts[0]["cumulative_unique_postings"] == 1
    assert attempts[1]["phase"] == "retry_1"
    assert any("removed seniority" in ch for ch in attempts[1]["filter_changes"])
    assert attempts[1]["cumulative_unique_postings"] == 2
    assert attempts[2]["phase"] == "retry_2"
    assert any("broadened geography" in ch for ch in attempts[2]["filter_changes"])
    assert attempts[2]["cumulative_unique_postings"] == 3

    brief = TalentMarketBrief.model_validate(res["structured_brief"])
    assert len(brief.run_notes.search_attempt_details) == 3
    md = render_brief_markdown(brief)
    assert "Search Attempts & Filter Changes" in md


def test_per_insight_evidence_traceability() -> None:
    from app.services.report_service import build_deterministic_brief

    # First posting intentionally has NO salary and NO skills so blind slicing [:3] would mis-cite!
    postings = [
        JobPosting(
            source_id="trace-plain-1",
            title="Analyst I",
            company="PlainCo",
            location="Bangalore",
            description="General business duties.",
            url="https://example.com/plain-1",
        ),
        JobPosting(
            source_id="trace-comp-2",
            title="Data Analyst",
            company="PayCo",
            location="Bangalore",
            description="Business reporting duties.",
            salary_min=1200000.0,
            salary_max=1500000.0,
            salary_currency="INR",
            salary_period="annual",
            salary_period_source="explicit_text",
            url="https://example.com/comp-2",
        ),
        JobPosting(
            source_id="trace-comp-skill-3",
            title="Senior Data Analyst",
            company="SkillCo",
            location="Bangalore",
            description="Requires Python, SQL, and Tableau.",
            salary_min=1400000.0,
            salary_max=1700000.0,
            salary_currency="INR",
            salary_period="annual",
            salary_period_source="explicit_text",
            url="https://example.com/skill-3",
        ),
    ]
    analysis = run_single_pass_analysis(postings, target_currency="INR")
    brief = build_deterministic_brief(
        {"role": "Data Analyst", "location": "Bangalore", "currency": "INR", "posting_count": 3, **analysis}
    )

    comp_insight = brief.insights[1]
    skills_insight = brief.insights[2]
    assert "https://example.com/plain-1" not in comp_insight.evidence_refs
    assert "https://example.com/comp-2" in comp_insight.evidence_refs
    assert skills_insight.evidence_refs == ["https://example.com/skill-3"]
