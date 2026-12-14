"""Replaceable JobsProvider abstraction and Adzuna Jobs API client."""

import hashlib
import html
import re
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from app.config.settings import Settings, get_settings
from app.schemas.job import JobPosting, JobSearchResult, SalaryPeriod
from app.schemas.request import SearchQuerySpec

_HTML_TAG_RE = re.compile(r"<[^>]+>")

_COUNTRY_CURRENCY_MAP: dict[str, str] = {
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
}

_HOURLY_PATTERNS = (
    re.compile(r"\bper\s+hour\b", re.IGNORECASE),
    re.compile(r"/\s*(?:hr|hour)\b", re.IGNORECASE),
    re.compile(r"\bhourly\b", re.IGNORECASE),
)
_MONTHLY_PATTERNS = (
    re.compile(r"\bper\s+month\b", re.IGNORECASE),
    re.compile(r"/\s*(?:mo|month)\b", re.IGNORECASE),
    re.compile(r"\bmonthly\b", re.IGNORECASE),
)
_ANNUAL_PATTERNS = (
    re.compile(r"\bper\s+(?:annum|year)\b", re.IGNORECASE),
    re.compile(r"/\s*(?:yr|year)\b", re.IGNORECASE),
    re.compile(r"\bp\.?\s*a\.?\b", re.IGNORECASE),
    re.compile(r"\bannual(?:ly)?\b", re.IGNORECASE),
)


class JobsProviderError(RuntimeError):
    """Base error for job search provider failures."""


class JobsAuthError(JobsProviderError):
    """Raised when API credentials are missing, placeholder, or rejected (401/403)."""


class JobsRateLimitError(JobsProviderError):
    """Raised when the API returns HTTP 429 after bounded retries."""


def _clean_text(value: Any) -> str:
    if not value:
        return ""
    unescaped = html.unescape(str(value))
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    return " ".join(stripped.split())


def detect_salary_period(
    raw_item: dict[str, Any],
    title: str,
    description: str,
    has_salary: bool,
) -> tuple[SalaryPeriod, str]:
    """Determine salary period strictly from explicit metadata or explicit unit text.

    Never relies on numeric magnitude heuristics. Returns ('unknown', 'unavailable')
    when the period cannot be established reliably.
    """
    if not has_salary:
        return "unknown", "unavailable"

    explicit_meta = str(raw_item.get("salary_period") or "").strip().lower()
    if explicit_meta in {"annual", "yearly", "year", "annum"}:
        return "annual", "api_metadata"
    if explicit_meta in {"monthly", "month"}:
        return "monthly", "api_metadata"
    if explicit_meta in {"hourly", "hour"}:
        return "hourly", "api_metadata"

    combined_text = f"{title} {description}"
    if any(p.search(combined_text) for p in _HOURLY_PATTERNS):
        return "hourly", "explicit_text"
    if any(p.search(combined_text) for p in _MONTHLY_PATTERNS):
        return "monthly", "explicit_text"
    if any(p.search(combined_text) for p in _ANNUAL_PATTERNS):
        return "annual", "explicit_text"

    return "unknown", "unavailable"


def normalize_adzuna_posting(raw_item: dict[str, Any], country_code: str) -> JobPosting:
    """Convert a single raw Adzuna API result dict into a normalized JobPosting."""
    title = _clean_text(raw_item.get("title")) or "Untitled Role"
    description = _clean_text(raw_item.get("description"))

    company_obj = raw_item.get("company")
    company = (
        _clean_text(company_obj.get("display_name"))
        if isinstance(company_obj, dict)
        else _clean_text(company_obj)
    ) or "Unknown Employer"

    loc_obj = raw_item.get("location")
    if isinstance(loc_obj, dict):
        location = _clean_text(loc_obj.get("display_name"))
        if not location and isinstance(loc_obj.get("area"), list):
            location = ", ".join(_clean_text(a) for a in loc_obj["area"] if _clean_text(a))
    else:
        location = _clean_text(loc_obj)
    location = location or "Unknown Location"

    url = str(raw_item.get("redirect_url") or raw_item.get("url") or "").strip()
    raw_id = str(raw_item.get("id") or "").strip()
    if not raw_id:
        digest = hashlib.sha256(f"{title}|{company}|{location}|{url}".encode("utf-8")).hexdigest()[:16]
        raw_id = f"anon-{digest}"

    salary_min = raw_item.get("salary_min")
    salary_max = raw_item.get("salary_max")
    s_min = float(salary_min) if salary_min is not None else None
    s_max = float(salary_max) if salary_max is not None else None
    has_salary = s_min is not None or s_max is not None

    salary_period, period_source = detect_salary_period(raw_item, title, description, has_salary)
    salary_currency = (
        str(raw_item.get("salary_currency") or "").strip().upper()
        or (_COUNTRY_CURRENCY_MAP.get(country_code.lower(), "USD") if has_salary else None)
    )

    predicted_raw = raw_item.get("salary_is_predicted")
    salary_is_predicted = (
        str(predicted_raw).strip() in {"1", "true", "True"}
        if predicted_raw is not None
        else None
    )

    work_mode_detected: str | None = None
    lower_blob = f"{title} {description} {location}".lower()
    if "remote" in lower_blob:
        work_mode_detected = "remote"
    elif "hybrid" in lower_blob:
        work_mode_detected = "hybrid"
    elif "on-site" in lower_blob or "onsite" in lower_blob:
        work_mode_detected = "onsite"

    category = raw_item.get("category")
    raw_metadata = {
        "adref": raw_item.get("adref"),
        "contract_time": raw_item.get("contract_time"),
        "contract_type": raw_item.get("contract_type"),
        "category_label": category.get("label") if isinstance(category, dict) else category,
        "latitude": raw_item.get("latitude"),
        "longitude": raw_item.get("longitude"),
        "salary_is_predicted": salary_is_predicted,
    }

    return JobPosting(
        source_id=raw_id,
        source_provider="adzuna",
        title=title,
        company=company,
        location=location,
        country_code=country_code.lower(),
        description=description,
        created_at=str(raw_item.get("created")) if raw_item.get("created") else None,
        url=url,
        salary_min=s_min,
        salary_max=s_max,
        salary_currency=salary_currency,
        salary_period=salary_period,
        salary_period_source=period_source,
        salary_is_predicted=salary_is_predicted,
        work_mode_detected=work_mode_detected,
        raw_metadata={k: v for k, v in raw_metadata.items() if v is not None},
    )


class JobsProvider(ABC):
    """Abstract interface allowing replaceable job board integrations."""

    @abstractmethod
    def search_jobs(self, query: SearchQuerySpec) -> JobSearchResult:
        """Execute a job search query and return normalized postings."""


class AdzunaJobsProvider(JobsProvider):
    """Official Adzuna API integration using httpx with timeouts and bounded retries."""

    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.BaseTransport | None = None,
        max_http_retries: int = 2,
        backoff_base_seconds: float = 0.5,
    ) -> None:
        self.settings = settings or get_settings()
        self.transport = transport
        self.max_http_retries = max(0, max_http_retries)
        self.backoff_base_seconds = max(0.0, backoff_base_seconds)

    def _build_client(self) -> httpx.Client:
        timeout = httpx.Timeout(
            connect=min(5.0, self.settings.request_timeout_seconds),
            read=self.settings.request_timeout_seconds,
            write=self.settings.request_timeout_seconds,
            pool=5.0,
        )
        return httpx.Client(timeout=timeout, transport=self.transport)

    def _fetch_page(self, client: httpx.Client, query: SearchQuerySpec, page: int) -> dict[str, Any]:
        country = query.country.lower().strip()
        url = f"{self.settings.adzuna_base_url.rstrip('/')}/{country}/search/{page}"
        params: dict[str, Any] = {
            "app_id": self.settings.adzuna_app_id,
            "app_key": self.settings.adzuna_app_key,
            "what": query.what,
            "where": query.where,
            "results_per_page": query.results_per_page,
            "content-type": "application/json",
        }
        if query.max_days_old is not None:
            params["max_days_old"] = query.max_days_old
        if query.employment_type in {"full_time", "part_time", "contract", "permanent"}:
            params[query.employment_type] = 1

        last_exc: Exception | None = None
        for attempt in range(self.max_http_retries + 1):
            try:
                response = client.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self.max_http_retries:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise JobsProviderError(
                    f"Adzuna API request timed out or failed after {attempt + 1} attempt(s): {exc}"
                ) from exc

            if response.status_code in {401, 403}:
                raise JobsAuthError(
                    f"Adzuna API authentication failed (HTTP {response.status_code}). "
                    "Verify ADZUNA_APP_ID and ADZUNA_APP_KEY."
                )

            if response.status_code == 429:
                if attempt < self.max_http_retries:
                    retry_after = response.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else self.backoff_base_seconds * (2**attempt)
                    )
                    time.sleep(min(delay, 5.0))
                    continue
                raise JobsRateLimitError(
                    "Adzuna API rate limit exceeded (HTTP 429) after bounded retries."
                )

            if response.status_code >= 500:
                if attempt < self.max_http_retries:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise JobsProviderError(
                    f"Adzuna API server error (HTTP {response.status_code}) after bounded retries."
                )

            if response.status_code >= 400:
                raise JobsProviderError(
                    f"Adzuna API returned client error HTTP {response.status_code}: {response.text[:200]}"
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise JobsProviderError("Adzuna API returned malformed JSON payload.") from exc

            if not isinstance(data, dict) or not isinstance(data.get("results", []), list):
                raise JobsProviderError("Adzuna API response missing expected 'results' list.")

            return data

        raise JobsProviderError(f"Adzuna request failed: {last_exc}")

    def search_jobs(self, query: SearchQuerySpec) -> JobSearchResult:
        """Query Adzuna across requested pages and normalize postings."""
        if not self.settings.has_adzuna_credentials():
            raise JobsAuthError(
                "Adzuna API credentials are not configured. Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
            )

        postings: list[JobPosting] = []
        warnings: list[str] = []
        total_available: int | None = None

        with self._build_client() as client:
            for page in range(1, query.max_pages + 1):
                data = self._fetch_page(client, query, page)
                if total_available is None and data.get("count") is not None:
                    total_available = int(data["count"])

                results = data.get("results") or []
                if not results:
                    break

                for item in results:
                    if isinstance(item, dict):
                        postings.append(normalize_adzuna_posting(item, query.country))

                if len(results) < query.results_per_page:
                    break

        return JobSearchResult(
            query_what=query.what,
            query_where=query.where,
            country_code=query.country.lower(),
            total_available_count=total_available,
            fetched_count=len(postings),
            postings=postings,
            warnings=warnings,
        )
