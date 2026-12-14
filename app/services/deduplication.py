"""Job posting deduplication preserving source metadata and distinct vacancies."""

import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from app.schemas.job import JobPosting

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")
_TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "adref",
    "v",
    "trk",
}


@dataclass
class DeduplicationReport:
    """Result of job deduplication with breakdown counters."""

    unique_postings: list[JobPosting] = field(default_factory=list)
    total_input: int = 0
    duplicates_removed: int = 0
    removed_by_source_id: int = 0
    removed_by_url: int = 0
    removed_by_fingerprint: int = 0


def _normalize_text(value: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", (value or "").lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_job_url(url: str) -> str:
    """Normalize a job URL by removing tracking params, fragment, and trailing slash."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if not parsed.scheme and not parsed.netloc:
        return raw.lower().rstrip("/")
    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_QUERY_PARAMS
    ]
    cleaned_path = parsed.path.rstrip("/")
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            cleaned_path,
            "",
            urlencode(sorted(filtered_params)),
            "",
        )
    )


def _is_synthetic_id(source_id: str) -> bool:
    return not source_id or source_id.startswith("anon-")


def deduplicate_postings(raw_postings: list[JobPosting | dict[str, Any]]) -> DeduplicationReport:
    """Deduplicate normalized postings while preserving distinct vacancies and source metadata.

    Key preference:
      1. Stable (source_provider, source_id)
      2. Normalized URL
      3. Fallback (title, company, location) fingerprint when URL or stable source_id is absent
    """
    report = DeduplicationReport(total_input=len(raw_postings))
    seen_source_ids: set[tuple[str, str]] = set()
    seen_urls: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()

    for item in raw_postings:
        posting = item if isinstance(item, JobPosting) else JobPosting.model_validate(item)

        source_key = (posting.source_provider.lower(), posting.source_id.strip())
        has_stable_id = not _is_synthetic_id(posting.source_id.strip())
        if has_stable_id and source_key in seen_source_ids:
            report.duplicates_removed += 1
            report.removed_by_source_id += 1
            continue

        norm_url = normalize_job_url(posting.url)
        if norm_url and norm_url in seen_urls:
            report.duplicates_removed += 1
            report.removed_by_url += 1
            continue

        norm_title = _normalize_text(posting.title)
        norm_company = _normalize_text(posting.company)
        norm_location = _normalize_text(posting.location)
        has_informative_fingerprint = (
            bool(norm_title)
            and norm_company not in {"", "unknown employer"}
            and norm_location not in {"", "unknown location"}
        )

        # Fallback fingerprint applies when either URL or stable ID is absent
        fingerprint = (norm_title, norm_company, norm_location)
        if (not has_stable_id or not norm_url) and has_informative_fingerprint:
            if fingerprint in seen_fingerprints:
                report.duplicates_removed += 1
                report.removed_by_fingerprint += 1
                continue

        if has_stable_id:
            seen_source_ids.add(source_key)
        if norm_url:
            seen_urls.add(norm_url)
        if has_informative_fingerprint:
            seen_fingerprints.add(fingerprint)

        report.unique_postings.append(posting)

    return report
