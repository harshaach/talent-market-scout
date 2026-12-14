"""Deterministic market analysis, compensation normalization, skill extraction, and batch merging."""

from collections import Counter
from datetime import datetime, timezone
import math
import re
from statistics import median
from typing import Any

from app.config.settings import Settings, get_settings
from app.schemas.job import JobPosting
from app.schemas.report import AdvertisedDemandSignalLabel, ConfidenceTag, HiringOutlookLabel

# Conversion multipliers ONLY applied when salary period is explicitly established.
_PERIOD_TO_ANNUAL_FACTOR: dict[str, float] = {
    "annual": 1.0,
    "monthly": 12.0,
    "hourly": 2080.0,
}

# Canonical skill matching rules: (canonical_name, category, compiled_patterns)
_SKILL_DEFINITIONS: list[tuple[str, str, tuple[re.Pattern[str], ...]]] = [
    ("SQL", "Databases & Data Platforms", (re.compile(r"\bsql\b", re.I),)),
    ("SQL Server", "Databases & Data Platforms", (re.compile(r"\b(?:ms\s+)?sql\s*server\b", re.I), re.compile(r"\bt-sql\b", re.I))),
    ("PostgreSQL", "Databases & Data Platforms", (re.compile(r"\bpostgres(?:ql)?\b", re.I), re.compile(r"\bpsql\b", re.I))),
    ("MySQL", "Databases & Data Platforms", (re.compile(r"\bmysql\b", re.I),)),
    ("MongoDB", "Databases & Data Platforms", (re.compile(r"\bmongo(?:db)?\b", re.I),)),
    ("Redis", "Databases & Data Platforms", (re.compile(r"\bredis\b", re.I),)),
    ("NoSQL", "Databases & Data Platforms", (re.compile(r"\bnosql\b", re.I),)),
    ("Snowflake", "Databases & Data Platforms", (re.compile(r"\bsnowflake\b", re.I),)),
    ("BigQuery", "Databases & Data Platforms", (re.compile(r"\b(?:google\s+)?bigquery\b", re.I),)),
    ("Redshift", "Databases & Data Platforms", (re.compile(r"\b(?:amazon\s+)?redshift\b", re.I),)),
    ("Databricks", "Databases & Data Platforms", (re.compile(r"\bdatabricks\b", re.I),)),
    ("Python", "Programming & Scripting", (re.compile(r"\bpython(?:\s*3)?\b", re.I),)),
    ("R", "Programming & Scripting", (re.compile(r"(?<![A-Za-z0-9_])R(?![A-Za-z0-9_])"), re.compile(r"\br\s+programming\b", re.I), re.compile(r"\brstudio\b", re.I))),
    ("JavaScript", "Programming & Scripting", (re.compile(r"\bjavascript\b", re.I), re.compile(r"\bjs\b", re.I), re.compile(r"\bes6\b", re.I))),
    ("TypeScript", "Programming & Scripting", (re.compile(r"\btypescript\b", re.I), re.compile(r"\bts\b", re.I))),
    ("Java", "Programming & Scripting", (re.compile(r"\bjava\b(?!\s*script)", re.I),)),
    ("Go", "Programming & Scripting", (re.compile(r"\bgolang\b", re.I),)),
    ("C++", "Programming & Scripting", (re.compile(r"(?<![A-Za-z0-9_])C\+\+(?![A-Za-z0-9_])"), re.compile(r"\bcpp\b", re.I))),
    ("C#", "Programming & Scripting", (re.compile(r"(?<![A-Za-z0-9_])C#(?![A-Za-z0-9_])"), re.compile(r"\bcsharp\b", re.I))),
    ("Excel", "BI & Visualization", (re.compile(r"\b(?:ms\s+|microsoft\s+)?excel\b", re.I),)),
    ("Tableau", "BI & Visualization", (re.compile(r"\btableau\b", re.I),)),
    ("Power BI", "BI & Visualization", (re.compile(r"\bpower\s*bi\b", re.I),)),
    ("Looker", "BI & Visualization", (re.compile(r"\blooker\b", re.I),)),
    ("Google Analytics", "BI & Visualization", (re.compile(r"\bgoogle\s+analytics\b", re.I), re.compile(r"\bga4\b", re.I))),
    ("AWS", "Cloud & DevOps", (re.compile(r"\baws\b", re.I), re.compile(r"\bamazon\s+web\s+services\b", re.I))),
    ("Azure", "Cloud & DevOps", (re.compile(r"\b(?:microsoft\s+)?azure\b", re.I),)),
    ("GCP", "Cloud & DevOps", (re.compile(r"\bgcp\b", re.I), re.compile(r"\bgoogle\s+cloud(?:\s+platform)?\b", re.I))),
    ("Docker", "Cloud & DevOps", (re.compile(r"\bdocker\b", re.I),)),
    ("Kubernetes", "Cloud & DevOps", (re.compile(r"\bkubernetes\b", re.I), re.compile(r"\bk8s\b", re.I))),
    ("Terraform", "Cloud & DevOps", (re.compile(r"\bterraform\b", re.I),)),
    ("Linux", "Cloud & DevOps", (re.compile(r"\blinux\b", re.I), re.compile(r"\bubuntu\b", re.I))),
    ("Spark", "Data Engineering & ETL", (re.compile(r"\b(?:apache\s+)?spark\b", re.I), re.compile(r"\bpyspark\b", re.I))),
    ("Kafka", "Data Engineering & ETL", (re.compile(r"\b(?:apache\s+)?kafka\b", re.I),)),
    ("dbt", "Data Engineering & ETL", (re.compile(r"\bdbt\b", re.I),)),
    ("Airflow", "Data Engineering & ETL", (re.compile(r"\b(?:apache\s+)?airflow\b", re.I),)),
    ("ETL", "Data Engineering & ETL", (re.compile(r"\betl\b", re.I), re.compile(r"\belt\b", re.I))),
    ("Pandas", "Data Engineering & ETL", (re.compile(r"\bpandas\b", re.I),)),
    ("NumPy", "Data Engineering & ETL", (re.compile(r"\bnumpy\b", re.I),)),
    ("FastAPI", "Frameworks & APIs", (re.compile(r"\bfastapi\b", re.I),)),
    ("Django", "Frameworks & APIs", (re.compile(r"\bdjango\b", re.I),)),
    ("Flask", "Frameworks & APIs", (re.compile(r"\bflask\b", re.I),)),
    ("Node.js", "Frameworks & APIs", (re.compile(r"\bnode\.?js\b", re.I),)),
    ("React", "Frameworks & APIs", (re.compile(r"\breact(?:\.?js)?\b", re.I),)),
    ("Angular", "Frameworks & APIs", (re.compile(r"\bangular(?:\.?js)?\b", re.I),)),
    ("Next.js", "Frameworks & APIs", (re.compile(r"\bnext\.?js\b", re.I),)),
    ("REST APIs", "Frameworks & APIs", (re.compile(r"\brest(?:ful)?\s+apis?\b", re.I),)),
    ("GraphQL", "Frameworks & APIs", (re.compile(r"\bgraphql\b", re.I),)),
    ("PyTorch", "ML & AI", (re.compile(r"\bpytorch\b", re.I),)),
    ("TensorFlow", "ML & AI", (re.compile(r"\btensorflow\b", re.I),)),
    ("Scikit-learn", "ML & AI", (re.compile(r"\bscikit[\s-]?learn\b", re.I), re.compile(r"\bsklearn\b", re.I))),
    ("Machine Learning", "ML & AI", (re.compile(r"\bmachine\s+learning\b", re.I),)),
    ("NLP", "ML & AI", (re.compile(r"\bnlp\b", re.I), re.compile(r"\bnatural\s+language\s+processing\b", re.I))),
    ("LLMs / GenAI", "ML & AI", (re.compile(r"\bllms?\b", re.I), re.compile(r"\blarge\s+language\s+models?\b", re.I), re.compile(r"\bgenerative\s+ai\b", re.I), re.compile(r"\bgenai\b", re.I))),
    ("LangChain", "ML & AI", (re.compile(r"\blangchain\b", re.I),)),
    ("Statistics / A/B Testing", "Analytics & Experimentation", (re.compile(r"\ba\s*/\s*b\s+testing\b", re.I), re.compile(r"\bhypothesis\s+testing\b", re.I), re.compile(r"\bstatistical\s+(?:analysis|modeling)\b", re.I))),
    ("Git", "Engineering Practices", (re.compile(r"\bgit\b", re.I),)),
    ("CI/CD", "Engineering Practices", (re.compile(r"\bci\s*/\s*cd\b", re.I),)),
    ("Agile / Scrum", "Engineering Practices", (re.compile(r"\bagile\b", re.I), re.compile(r"\bscrum\b", re.I))),
]

_SKILL_TO_CATEGORY: dict[str, str] = {name: cat for name, cat, _ in _SKILL_DEFINITIONS}


def _parse_created_age_days(created_at: str | None, reference_now: datetime) -> float | None:
    if not created_at:
        return None
    try:
        iso_str = created_at.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = (reference_now - dt.astimezone(timezone.utc)).total_seconds() / 86400.0
        return max(0.0, age)
    except ValueError:
        return None


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on an already-sorted non-empty list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = (len(sorted_values) - 1) * pct
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return sorted_values[low]
    weight = idx - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def extract_skills_once_per_posting(title: str, description: str) -> set[str]:
    """Extract canonical skills from a single posting, counting each skill at most once."""
    text = f"{title or ''} {description or ''}"
    found: set[str] = set()
    for canonical, _, patterns in _SKILL_DEFINITIONS:
        if any(p.search(text) for p in patterns):
            found.add(canonical)
    return found


def _coerce_posting(item: JobPosting | dict[str, Any]) -> JobPosting:
    return item if isinstance(item, JobPosting) else JobPosting.model_validate(item)


def _make_evidence_ref(posting: JobPosting) -> dict[str, str]:
    """Create a traceable evidence reference with URL or deterministic fallback label."""
    fallback = f"{posting.title} @ {posting.company} (id:{posting.source_id})"
    return {
        "source_id": posting.source_id,
        "title": posting.title,
        "company": posting.company,
        "location": posting.location,
        "url": posting.url,
        "ref": posting.url or fallback,
    }


def analyse_posting_batch(
    postings: list[JobPosting | dict[str, Any]],
    target_currency: str | None = None,
    batch_index: int = 0,
    reference_now: datetime | None = None,
) -> dict[str, Any]:
    """Analyse a chunk of postings deterministically (used both standalone and via Send workers)."""
    now = reference_now or datetime.now(timezone.utc)
    expected_currency = target_currency.upper() if target_currency else None

    seen_ids: list[str] = []
    seen_set: set[str] = set()
    employer_counts: Counter[str] = Counter()
    location_counts: Counter[str] = Counter()
    title_counts: Counter[str] = Counter()
    work_mode_counts: Counter[str] = Counter()
    recency_buckets: Counter[str] = Counter()
    ages_days: list[float] = []
    skill_doc_counts: Counter[str] = Counter()
    empty_description_count = 0

    # Compensation funnel accumulators
    disclosed_salary_count = 0
    parsed_salary_count = 0
    missing_salary_count = 0
    excluded_invalid_amount_count = 0
    excluded_unknown_period_count = 0
    excluded_currency_mismatch_count = 0
    period_counts: Counter[str] = Counter()
    annual_salary_samples: list[dict[str, Any]] = []
    evidence_refs: list[dict[str, str]] = []
    comp_norm_refs: list[dict[str, Any]] = []
    comp_fallback_refs: list[dict[str, Any]] = []
    skills_evidence_refs: list[dict[str, str]] = []
    posting_digests: list[dict[str, Any]] = []

    for raw_item in postings:
        p = _coerce_posting(raw_item)
        if p.source_id in seen_set:
            continue
        seen_set.add(p.source_id)
        seen_ids.append(p.source_id)

        employer_counts[p.company] += 1
        location_counts[p.location] += 1
        title_counts[p.title] += 1
        work_mode = p.work_mode_detected or "unspecified"
        work_mode_counts[work_mode] += 1

        age = _parse_created_age_days(p.created_at, now)
        if age is None:
            age_bucket = "unknown_date"
        else:
            ages_days.append(age)
            if age <= 1.0:
                age_bucket = "last_24h"
            elif age <= 7.0:
                age_bucket = "last_7d"
            elif age <= 30.0:
                age_bucket = "last_30d"
            else:
                age_bucket = "older_than_30d"
        recency_buckets[age_bucket] += 1

        is_empty_desc = not (p.description or "").strip()
        if is_empty_desc:
            empty_description_count += 1

        posting_skills = sorted(extract_skills_once_per_posting(p.title, p.description))
        for skill in posting_skills:
            skill_doc_counts[skill] += 1

        has_salary = p.salary_min is not None or p.salary_max is not None
        valid_amounts = (
            has_salary
            and (p.salary_min is None or p.salary_min > 0)
            and (p.salary_max is None or p.salary_max > 0)
            and (p.salary_min is None or p.salary_max is None or p.salary_max >= p.salary_min)
        )

        posting_digests.append(
            {
                "source_id": p.source_id,
                "company": p.company,
                "location": p.location,
                "title": p.title,
                "work_mode": work_mode,
                "age_bucket": age_bucket,
                "age_days": age,
                "empty_desc": is_empty_desc,
                "skills": posting_skills,
                "has_salary": has_salary,
                "valid_salary_amounts": valid_amounts,
                "salary_period": p.salary_period,
                "salary_currency": (p.salary_currency or "").upper(),
            }
        )

        ref_entry = _make_evidence_ref(p)
        if len(evidence_refs) < 15:
            evidence_refs.append(ref_entry)
        if posting_skills and len(skills_evidence_refs) < 15:
            skills_evidence_refs.append(ref_entry)

        # Compensation extraction with strict funnel, period, & currency validation
        if not has_salary:
            missing_salary_count += 1
            continue

        disclosed_salary_count += 1
        period_counts[p.salary_period] += 1

        if not valid_amounts:
            excluded_invalid_amount_count += 1
            if len(comp_fallback_refs) < 15:
                comp_fallback_refs.append({**ref_entry, "normalized": False})
            continue

        parsed_salary_count += 1

        if p.salary_period == "unknown" or p.salary_period not in _PERIOD_TO_ANNUAL_FACTOR:
            excluded_unknown_period_count += 1
            if len(comp_fallback_refs) < 15:
                comp_fallback_refs.append({**ref_entry, "normalized": False})
            continue

        posting_currency = (p.salary_currency or "").upper()
        if expected_currency and posting_currency and posting_currency != expected_currency:
            excluded_currency_mismatch_count += 1
            if len(comp_fallback_refs) < 15:
                comp_fallback_refs.append({**ref_entry, "normalized": False})
            continue

        factor = _PERIOD_TO_ANNUAL_FACTOR[p.salary_period]
        s_min = p.salary_min * factor if p.salary_min is not None else None
        s_max = p.salary_max * factor if p.salary_max is not None else None
        if s_min is not None and s_max is not None:
            midpoint = (s_min + s_max) / 2.0
        else:
            midpoint = s_min if s_min is not None else float(s_max)

        if len(comp_norm_refs) < 15:
            comp_norm_refs.append({**ref_entry, "normalized": True})

        annual_salary_samples.append(
            {
                "source_id": p.source_id,
                "midpoint": round(midpoint, 2),
                "min": round(s_min if s_min is not None else midpoint, 2),
                "max": round(s_max if s_max is not None else midpoint, 2),
                "currency": posting_currency or expected_currency or "UNKNOWN",
                "original_period": p.salary_period,
            }
        )

    return {
        "batch_index": batch_index,
        "posting_ids": seen_ids,
        "posting_count": len(seen_ids),
        "employer_counts": dict(employer_counts),
        "location_counts": dict(location_counts),
        "title_counts": dict(title_counts),
        "work_mode_counts": dict(work_mode_counts),
        "recency_buckets": dict(recency_buckets),
        "ages_days": ages_days,
        "skill_doc_counts": dict(skill_doc_counts),
        "empty_description_count": empty_description_count,
        "disclosed_salary_count": disclosed_salary_count,
        "parsed_salary_count": parsed_salary_count,
        "missing_salary_count": missing_salary_count,
        "excluded_invalid_amount_count": excluded_invalid_amount_count,
        "excluded_unknown_period_count": excluded_unknown_period_count,
        "excluded_currency_mismatch_count": excluded_currency_mismatch_count,
        "period_counts": dict(period_counts),
        "annual_salary_samples": annual_salary_samples,
        "evidence_refs": evidence_refs,
        "compensation_evidence_refs": comp_norm_refs + comp_fallback_refs,
        "skills_evidence_refs": skills_evidence_refs,
        "posting_digests": posting_digests,
    }


def merge_batch_results(
    batch_results: list[dict[str, Any]],
    target_currency: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Merge batch outputs safely without double counting across batches."""
    cfg = settings or get_settings()
    expected_currency = target_currency.upper() if target_currency else None

    # Deduplicate across batches using posting_ids / posting_digests so overlap never double-counts
    global_seen_ids: set[str] = set()
    overlap_detected = False
    for b in batch_results:
        for pid in b.get("posting_ids", []):
            if pid in global_seen_ids:
                overlap_detected = True
                continue
            global_seen_ids.add(pid)

    total_postings = len(global_seen_ids) if global_seen_ids else sum(
        b.get("posting_count", 0) for b in batch_results
    )

    employer_counts: Counter[str] = Counter()
    location_counts: Counter[str] = Counter()
    title_counts: Counter[str] = Counter()
    work_mode_counts: Counter[str] = Counter()
    recency_buckets: Counter[str] = Counter()
    ages_days: list[float] = []
    skill_doc_counts: Counter[str] = Counter()
    period_counts: Counter[str] = Counter()

    empty_description_count = 0
    disclosed_salary_count = 0
    parsed_salary_count = 0
    missing_salary_count = 0
    excluded_invalid_amount_count = 0
    excluded_unknown_period_count = 0
    excluded_currency_mismatch_count = 0

    seen_salary_ids: set[str] = set()
    annual_salary_samples: list[dict[str, Any]] = []
    evidence_refs: list[dict[str, str]] = []
    seen_ref_ids: set[str] = set()
    comp_refs_raw: list[dict[str, Any]] = []
    seen_comp_ref_ids: set[str] = set()
    skills_evidence_refs: list[dict[str, str]] = []
    seen_skill_ref_ids: set[str] = set()

    has_digests = bool(batch_results) and all("posting_digests" in b for b in batch_results)
    if overlap_detected and has_digests:
        dedup_digest_ids: set[str] = set()
        for b in batch_results:
            for d in b.get("posting_digests", []):
                pid = d["source_id"]
                if pid in dedup_digest_ids:
                    continue
                dedup_digest_ids.add(pid)
                employer_counts[d["company"]] += 1
                location_counts[d["location"]] += 1
                title_counts[d["title"]] += 1
                work_mode_counts[d["work_mode"]] += 1
                recency_buckets[d["age_bucket"]] += 1
                if d["age_days"] is not None:
                    ages_days.append(d["age_days"])
                if d["empty_desc"]:
                    empty_description_count += 1
                for skill in d["skills"]:
                    skill_doc_counts[skill] += 1
                if not d["has_salary"]:
                    missing_salary_count += 1
                else:
                    disclosed_salary_count += 1
                    period = d["salary_period"]
                    period_counts[period] += 1
                    if not d.get("valid_salary_amounts", True):
                        excluded_invalid_amount_count += 1
                    else:
                        parsed_salary_count += 1
                        if period == "unknown" or period not in _PERIOD_TO_ANNUAL_FACTOR:
                            excluded_unknown_period_count += 1
                        elif expected_currency and d["salary_currency"] and d["salary_currency"] != expected_currency:
                            excluded_currency_mismatch_count += 1
    else:
        for b in batch_results:
            employer_counts.update(b.get("employer_counts", {}))
            location_counts.update(b.get("location_counts", {}))
            title_counts.update(b.get("title_counts", {}))
            work_mode_counts.update(b.get("work_mode_counts", {}))
            recency_buckets.update(b.get("recency_buckets", {}))
            ages_days.extend(b.get("ages_days", []))
            skill_doc_counts.update(b.get("skill_doc_counts", {}))
            period_counts.update(b.get("period_counts", {}))

            empty_description_count += b.get("empty_description_count", 0)
            disclosed_salary_count += b.get("disclosed_salary_count", 0)
            parsed_salary_count += b.get("parsed_salary_count", 0)
            missing_salary_count += b.get("missing_salary_count", 0)
            excluded_invalid_amount_count += b.get("excluded_invalid_amount_count", 0)
            excluded_unknown_period_count += b.get("excluded_unknown_period_count", 0)
            excluded_currency_mismatch_count += b.get("excluded_currency_mismatch_count", 0)

    for b in batch_results:
        for sample in b.get("annual_salary_samples", []):
            sid = sample.get("source_id")
            if sid and sid in seen_salary_ids:
                continue
            if sid:
                seen_salary_ids.add(sid)
            annual_salary_samples.append(sample)

        for ref in b.get("evidence_refs", []):
            rid = ref.get("source_id")
            if rid and rid in seen_ref_ids:
                continue
            if rid:
                seen_ref_ids.add(rid)
            if len(evidence_refs) < 15:
                evidence_refs.append(ref)

        for ref in b.get("compensation_evidence_refs", []):
            rid = ref.get("source_id")
            if rid and rid in seen_comp_ref_ids:
                continue
            if rid:
                seen_comp_ref_ids.add(rid)
            comp_refs_raw.append(ref)

        for ref in b.get("skills_evidence_refs", []):
            rid = ref.get("source_id")
            if rid and rid in seen_skill_ref_ids:
                continue
            if rid:
                seen_skill_ref_ids.add(rid)
            if len(skills_evidence_refs) < 15:
                skills_evidence_refs.append(ref)

    # Enforce single-currency consistency even when target_currency=None
    expected_currency = target_currency.upper() if target_currency else None
    excluded_currencies_auto: list[str] = []
    auto_selected_currency: str | None = None
    if not expected_currency and annual_salary_samples:
        known_counts = Counter(
            s["currency"] for s in annual_salary_samples if s.get("currency") and s["currency"] != "UNKNOWN"
        )
        all_currencies = sorted({s.get("currency", "UNKNOWN") for s in annual_salary_samples})
        if known_counts:
            dominant_currency = known_counts.most_common(1)[0][0]
            filtered_samples = [s for s in annual_salary_samples if s.get("currency") == dominant_currency]
            extra_excluded = len(annual_salary_samples) - len(filtered_samples)
            if extra_excluded > 0:
                excluded_currency_mismatch_count += extra_excluded
                excluded_currencies_auto = [c for c in all_currencies if c != dominant_currency]
                auto_selected_currency = dominant_currency
                annual_salary_samples = filtered_samples
        else:
            # All samples lacked currency metadata -> cannot combine reliably
            excluded_currency_mismatch_count += len(annual_salary_samples)
            excluded_currencies_auto = ["UNKNOWN"]
            annual_salary_samples = []

    final_valid_ids = {s.get("source_id") for s in annual_salary_samples if s.get("source_id")}
    normalized_comp_refs = [
        {k: v for k, v in ref.items() if k != "normalized"}
        for ref in comp_refs_raw
        if ref.get("source_id") in final_valid_ids
    ]
    fallback_comp_refs = [
        {k: v for k, v in ref.items() if k != "normalized"}
        for ref in comp_refs_raw
        if ref.get("source_id") not in final_valid_ids
    ]
    compensation_evidence_refs = (normalized_comp_refs + fallback_comp_refs)[:15]

    median_age_days = round(median(ages_days), 1) if ages_days else None

    market_analysis = {
        "total_postings": total_postings,
        "batches_merged": len(batch_results),
        "overlap_detected": overlap_detected,
        "unique_employers": len([k for k in employer_counts if k != "Unknown Employer"]),
        "top_employers": [
            {"name": name, "count": count} for name, count in employer_counts.most_common(10)
        ],
        "location_distribution": [
            {"location": loc, "count": count} for loc, count in location_counts.most_common(10)
        ],
        "top_titles": [
            {"title": title, "count": count} for title, count in title_counts.most_common(10)
        ],
        "work_mode_distribution": dict(work_mode_counts),
        "recency_distribution": dict(recency_buckets),
        "median_age_days": median_age_days,
        "empty_description_count": empty_description_count,
        "evidence_refs": evidence_refs,
    }

    # Compensation statistics
    compensation_analysis = _build_compensation_summary(
        total_postings=total_postings,
        disclosed_salary_count=disclosed_salary_count,
        parsed_salary_count=parsed_salary_count,
        missing_salary_count=missing_salary_count,
        excluded_invalid_amount_count=excluded_invalid_amount_count,
        excluded_unknown_period_count=excluded_unknown_period_count,
        excluded_currency_mismatch_count=excluded_currency_mismatch_count,
        period_counts=dict(period_counts),
        annual_salary_samples=annual_salary_samples,
        target_currency=auto_selected_currency or target_currency,
        excluded_currencies=excluded_currencies_auto,
        currency_auto_selected=bool(auto_selected_currency),
        evidence_refs=compensation_evidence_refs,
    )

    # Skills analysis (observed skills vs inferred categories)
    skills_analysis = _build_skills_summary(
        total_postings=total_postings,
        empty_description_count=empty_description_count,
        skill_doc_counts=skill_doc_counts,
        evidence_refs=skills_evidence_refs,
    )

    confidence = evaluate_confidence(
        market_analysis=market_analysis,
        compensation_analysis=compensation_analysis,
        skills_analysis=skills_analysis,
        settings=cfg,
    )
    hiring_outlook = determine_hiring_outlook(
        market_analysis=market_analysis,
        compensation_analysis=compensation_analysis,
        skills_analysis=skills_analysis,
        settings=cfg,
    )

    return {
        "market_analysis": market_analysis,
        "compensation_analysis": compensation_analysis,
        "skills_analysis": skills_analysis,
        "confidence_assessment": confidence,
        "hiring_outlook_decision": hiring_outlook,
    }


def _build_compensation_summary(
    total_postings: int,
    disclosed_salary_count: int,
    parsed_salary_count: int,
    missing_salary_count: int,
    excluded_invalid_amount_count: int,
    excluded_unknown_period_count: int,
    excluded_currency_mismatch_count: int,
    period_counts: dict[str, int],
    annual_salary_samples: list[dict[str, Any]],
    target_currency: str | None,
    excluded_currencies: list[str] | None = None,
    currency_auto_selected: bool = False,
    evidence_refs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    disclosed_pct = (
        round((disclosed_salary_count / total_postings) * 100.0, 1) if total_postings > 0 else 0.0
    )
    valid_count = len(annual_salary_samples)
    inferred_currency = (
        annual_salary_samples[0]["currency"]
        if annual_salary_samples
        else (target_currency.upper() if target_currency else "USD")
    )

    limitations: list[str] = []
    exclusion_reasons: list[str] = []
    if total_postings == 0:
        msg = "No job postings were available for compensation analysis."
        limitations.append(msg)
        exclusion_reasons.append(msg)
    elif disclosed_salary_count == 0:
        msg = "None of the retrieved postings disclosed salary information."
        limitations.append(msg)
        exclusion_reasons.append(msg)
    if excluded_invalid_amount_count > 0:
        msg = (
            f"Excluded {excluded_invalid_amount_count} disclosed salary posting(s) due to invalid or "
            "non-positive salary bounds."
        )
        limitations.append(msg)
        exclusion_reasons.append(msg)
    if excluded_unknown_period_count > 0:
        msg = (
            f"Excluded {excluded_unknown_period_count} disclosed salary posting(s) because the pay period "
            "(hourly/monthly/annual) was unknown and cannot be safely converted."
        )
        limitations.append(msg)
        exclusion_reasons.append(msg)
    if excluded_currency_mismatch_count > 0:
        excl_cur_label = (
            f" ({', '.join(excluded_currencies)})" if excluded_currencies else ""
        )
        if currency_auto_selected:
            msg = (
                f"No target currency specified across mixed currencies; benchmarked in dominant currency "
                f"{inferred_currency} and excluded {excluded_currency_mismatch_count} incompatible-currency posting(s)"
                f"{excl_cur_label} rather than merging different currencies."
            )
        else:
            msg = (
                f"Excluded {excluded_currency_mismatch_count} disclosed salary posting(s) in non-{inferred_currency} "
                f"currencies{excl_cur_label} rather than merging incompatible currencies."
            )
        limitations.append(msg)
        exclusion_reasons.append(msg)
    if any(s["original_period"] != "annual" for s in annual_salary_samples):
        limitations.append(
            "Explicit hourly/monthly salaries were normalized to annual equivalents (2080 hrs/yr, 12 mos/yr)."
        )

    total_excluded = (
        excluded_invalid_amount_count
        + excluded_unknown_period_count
        + excluded_currency_mismatch_count
    )
    exclusions_breakdown = {
        "invalid_amount": excluded_invalid_amount_count,
        "unknown_period": excluded_unknown_period_count,
        "currency_mismatch": excluded_currency_mismatch_count,
    }
    comp_refs = list(evidence_refs or [])

    if valid_count == 0:
        return {
            "status": "unavailable",
            "benchmark_reliable": False,
            "benchmark_label": "Unavailable (0 valid normalized salary samples)",
            "currency": inferred_currency,
            "period": "annual_equivalent",
            "total_postings": total_postings,
            "valid_sample_count": 0,
            "normalized_salary_count": 0,
            "disclosed_salary_count": disclosed_salary_count,
            "parsed_salary_count": parsed_salary_count,
            "missing_salary_count": missing_salary_count,
            "disclosed_percentage": disclosed_pct,
            "excluded_invalid_amount_count": excluded_invalid_amount_count,
            "excluded_unknown_period_count": excluded_unknown_period_count,
            "excluded_currency_mismatch_count": excluded_currency_mismatch_count,
            "total_excluded_count": total_excluded,
            "exclusions_breakdown": exclusions_breakdown,
            "exclusion_reasons": exclusion_reasons,
            "period_breakdown": period_counts,
            "min_salary": None,
            "p25_salary": None,
            "median_salary": None,
            "p75_salary": None,
            "max_salary": None,
            "limitations": limitations,
            "evidence_refs": comp_refs,
        }

    midpoints = sorted(s["midpoint"] for s in annual_salary_samples)
    mins = [s["min"] for s in annual_salary_samples]
    maxs = [s["max"] for s in annual_salary_samples]

    if valid_count == 1:
        limitations.append(
            "Only 1 valid annual-normalized salary sample; insufficient for a reliable market benchmark (P25–P75 unavailable)."
        )
        return {
            "status": "limited_single_sample",
            "benchmark_reliable": False,
            "benchmark_label": "Insufficient for a reliable market benchmark (1 valid sample)",
            "currency": inferred_currency,
            "period": "annual_equivalent",
            "total_postings": total_postings,
            "valid_sample_count": 1,
            "normalized_salary_count": 1,
            "disclosed_salary_count": disclosed_salary_count,
            "parsed_salary_count": parsed_salary_count,
            "missing_salary_count": missing_salary_count,
            "disclosed_percentage": disclosed_pct,
            "excluded_invalid_amount_count": excluded_invalid_amount_count,
            "excluded_unknown_period_count": excluded_unknown_period_count,
            "excluded_currency_mismatch_count": excluded_currency_mismatch_count,
            "total_excluded_count": total_excluded,
            "exclusions_breakdown": exclusions_breakdown,
            "exclusion_reasons": exclusion_reasons,
            "period_breakdown": period_counts,
            "min_salary": round(min(mins), 2),
            "p25_salary": None,
            "median_salary": round(midpoints[0], 2),
            "p75_salary": None,
            "max_salary": round(max(maxs), 2),
            "limitations": limitations,
            "evidence_refs": comp_refs,
        }

    return {
        "status": "available",
        "benchmark_reliable": True,
        "benchmark_label": f"Available ({valid_count} valid normalized salary samples)",
        "currency": inferred_currency,
        "period": "annual_equivalent",
        "total_postings": total_postings,
        "valid_sample_count": valid_count,
        "normalized_salary_count": valid_count,
        "disclosed_salary_count": disclosed_salary_count,
        "parsed_salary_count": parsed_salary_count,
        "missing_salary_count": missing_salary_count,
        "disclosed_percentage": disclosed_pct,
        "excluded_invalid_amount_count": excluded_invalid_amount_count,
        "excluded_unknown_period_count": excluded_unknown_period_count,
        "excluded_currency_mismatch_count": excluded_currency_mismatch_count,
        "total_excluded_count": total_excluded,
        "exclusions_breakdown": exclusions_breakdown,
        "exclusion_reasons": exclusion_reasons,
        "period_breakdown": period_counts,
        "min_salary": round(min(mins), 2),
        "p25_salary": round(_percentile(midpoints, 0.25), 2),
        "median_salary": round(median(midpoints), 2),
        "p75_salary": round(_percentile(midpoints, 0.75), 2),
        "max_salary": round(max(maxs), 2),
        "limitations": limitations,
        "evidence_refs": comp_refs,
    }


def _build_skills_summary(
    total_postings: int,
    empty_description_count: int,
    skill_doc_counts: Counter[str],
    evidence_refs: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    postings_with_text = max(0, total_postings - empty_description_count)
    observed_skills: list[dict[str, Any]] = []
    category_rollups: dict[str, list[str]] = {}

    for skill_name, count in skill_doc_counts.most_common():
        pct = round((count / total_postings) * 100.0, 1) if total_postings > 0 else 0.0
        category = _SKILL_TO_CATEGORY.get(skill_name, "Other")
        observed_skills.append(
            {
                "skill": skill_name,
                "category": category,
                "posting_count": count,
                "percentage": pct,
            }
        )
        category_rollups.setdefault(category, []).append(skill_name)

    return {
        "total_postings_evaluated": total_postings,
        "postings_with_descriptions": postings_with_text,
        "empty_description_count": empty_description_count,
        "observed_skills": observed_skills,
        "inferred_categories": [
            {"category": cat, "skills": skills}
            for cat, skills in category_rollups.items()
        ],
        "evidence_refs": list(evidence_refs or []),
    }


def evaluate_confidence(
    market_analysis: dict[str, Any],
    compensation_analysis: dict[str, Any],
    skills_analysis: dict[str, Any],
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compute heuristic confidence tags (NOT statistical guarantees) per dimension."""
    cfg = settings or get_settings()
    total = market_analysis.get("total_postings", 0)
    median_age = market_analysis.get("median_age_days")
    fresh_enough = median_age is None or median_age <= cfg.confidence_high_max_median_age_days

    if total >= cfg.confidence_high_min_postings and fresh_enough:
        demand_conf: ConfidenceTag = "HIGH"
    elif total >= cfg.confidence_medium_min_postings:
        demand_conf = "MEDIUM"
    else:
        demand_conf = "LOW"

    comp_n = compensation_analysis.get("valid_sample_count", 0)
    comp_cov = (compensation_analysis.get("disclosed_percentage", 0.0) / 100.0) if total > 0 else 0.0
    if (
        comp_n >= cfg.confidence_high_min_salary_samples
        and comp_cov >= cfg.confidence_high_min_salary_coverage
        and total >= cfg.confidence_medium_min_postings
    ):
        comp_conf: ConfidenceTag = "HIGH"
    elif comp_n >= cfg.confidence_medium_min_salary_samples:
        comp_conf = "MEDIUM"
    else:
        comp_conf = "LOW"

    with_desc = skills_analysis.get("postings_with_descriptions", 0)
    desc_cov = (with_desc / total) if total > 0 else 0.0
    if total >= cfg.confidence_high_min_postings and desc_cov >= 0.7:
        skills_conf: ConfidenceTag = "HIGH"
    elif total >= cfg.confidence_medium_min_postings and with_desc >= 5:
        skills_conf = "MEDIUM"
    else:
        skills_conf = "LOW"

    rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    overall: ConfidenceTag = demand_conf
    if rank[skills_conf] < rank[overall]:
        overall = skills_conf

    return {
        "overall": overall,
        "demand": demand_conf,
        "compensation": comp_conf,
        "skills": skills_conf,
        "heuristic_note": (
            f"Confidence levels use configurable heuristic thresholds "
            f"(HIGH >= {cfg.confidence_high_min_postings} postings / "
            f">= {cfg.confidence_high_min_salary_samples} salary samples; "
            f"MEDIUM >= {cfg.confidence_medium_min_postings} postings / "
            f">= {cfg.confidence_medium_min_salary_samples} salary samples), "
            "not statistically validated confidence intervals."
        ),
    }


def determine_hiring_outlook(
    market_analysis: dict[str, Any],
    compensation_analysis: dict[str, Any],
    skills_analysis: dict[str, Any],
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Determine an explainable, evidence-based HiringOutlook without LLM invention."""
    cfg = settings or get_settings()
    total = market_analysis.get("total_postings", 0)
    unique_employers = market_analysis.get("unique_employers", 0)
    median_age = market_analysis.get("median_age_days")
    recency = market_analysis.get("recency_distribution", {})
    older_share = (recency.get("older_than_30d", 0) / total) if total > 0 else 0.0
    p25 = compensation_analysis.get("p25_salary")
    p75 = compensation_analysis.get("p75_salary")
    spread_ratio = (p75 / p25) if (p25 and p75 and p25 > 0) else None
    top_skills = skills_analysis.get("observed_skills", [])
    high_freq_skills = [s for s in top_skills if s.get("percentage", 0) >= 40.0]

    supply_note = (
        "Job-posting data reflects advertised employer demand only; it does not directly "
        "measure candidate supply, applicant competition, or talent shortages."
    )

    if total == 0:
        return {
            "classification": "Insufficient Data / Cannot Determine",
            "advertised_demand_signal": "Insufficient Data / Cannot Determine",
            "reason": (
                "Advertised demand signal cannot be determined because 0 usable job postings were retrieved "
                "(e.g., due to missing/failed API retrieval or zero matching openings)."
            ),
            "evidence_basis": ["0 unique postings retrieved."],
            "supply_limitation_note": supply_note,
        }

    if total < 3 or (unique_employers == 0 and total < 5):
        return {
            "classification": "Insufficient Data / Cannot Determine",
            "advertised_demand_signal": "Insufficient Data / Cannot Determine",
            "reason": (
                f"Advertised demand signal cannot be determined reliably from only {total} usable posting(s) "
                f"across {unique_employers} identified employer(s)."
            ),
            "evidence_basis": [
                f"{total} unique posting(s) across {unique_employers} identified employer(s) (insufficient sample)."
            ],
            "supply_limitation_note": supply_note,
        }

    evidence: list[str] = [
        f"{total} unique posting(s) across {unique_employers} identified employer(s)"
    ]
    if median_age is not None:
        evidence.append(f"Median posting age is {median_age} day(s)")
    if spread_ratio is not None:
        evidence.append(f"Annual salary IQR spread ratio (P75/P25) is {spread_ratio:.2f}x")
    if high_freq_skills:
        evidence.append(
            f"{len(high_freq_skills)} core skill(s) appear in >=40% of postings"
        )

    high_demand = total >= max(30, cfg.min_postings_threshold * 2) and unique_employers >= 8
    aging_openings = (median_age is not None and median_age >= 21.0) or older_share >= 0.25
    wide_comp_spread = spread_ratio is not None and spread_ratio >= 1.45

    classification: HiringOutlookLabel
    demand_signal: AdvertisedDemandSignalLabel
    if high_demand and (aging_openings or wide_comp_spread or len(high_freq_skills) >= 4):
        classification = "High Advertised Demand"
        demand_signal = "High Advertised Demand"
        reason = (
            f"High advertised employer demand ({total} postings across {unique_employers} employers) "
            "alongside aged openings, wide compensation spread, or dense skill requirements indicates elevated "
            "employer advertising activity (job-posting data does not measure candidate scarcity)."
        )
    elif total >= cfg.min_postings_threshold or unique_employers >= 5:
        classification = "Competitive"
        demand_signal = "Moderate Advertised Demand"
        reason = (
            f"Multiple employers ({unique_employers}) are actively advertising {total} opening(s) "
            "with overlapping skill requirements; advertised demand is moderate across competing job ads, "
            "while candidate supply is not measured."
        )
    else:
        classification = "Favourable"
        demand_signal = "Low Advertised Demand"
        reason = (
            f"Advertised employer demand volume is modest ({total} posting(s) across {unique_employers} employer(s)), "
            "indicating lower concurrent advertised-posting density (posting data does not measure candidate supply)."
        )

    return {
        "classification": classification,
        "advertised_demand_signal": demand_signal,
        "reason": reason,
        "evidence_basis": evidence,
        "supply_limitation_note": supply_note,
    }


def run_single_pass_analysis(
    postings: list[JobPosting | dict[str, Any]],
    target_currency: str | None = None,
    settings: Settings | None = None,
    reference_now: datetime | None = None,
) -> dict[str, Any]:
    """Run deterministic analysis directly for <=200 postings."""
    batch = analyse_posting_batch(
        postings=postings,
        target_currency=target_currency,
        batch_index=0,
        reference_now=reference_now,
    )
    return merge_batch_results(
        batch_results=[batch],
        target_currency=target_currency,
        settings=settings,
    )
