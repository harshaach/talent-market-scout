"""Tests for job deduplication (source ID, normalized URL, fallback fingerprint, distinct preservation)."""

from app.schemas.job import JobPosting
from app.services.deduplication import deduplicate_postings, normalize_job_url


def test_deduplicate_by_source_id_and_preserves_metadata() -> None:
    p1 = JobPosting(
        source_id="job-101",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        url="https://example.com/101",
        raw_metadata={"contract_time": "full_time", "category_label": "IT Jobs"},
    )
    p2 = JobPosting(
        source_id="job-101",
        title="Data Analyst (Repost)",
        company="Acme Corp",
        location="Bangalore",
        url="https://example.com/101-repost",
    )

    report = deduplicate_postings([p1, p2])
    assert report.total_input == 2
    assert len(report.unique_postings) == 1
    assert report.duplicates_removed == 1
    assert report.removed_by_source_id == 1
    assert report.unique_postings[0].raw_metadata["contract_time"] == "full_time"


def test_deduplicate_by_normalized_url() -> None:
    assert (
        normalize_job_url("HTTPS://Example.COM/jobs/123/?utm_source=adzuna&adref=xyz#top")
        == "https://example.com/jobs/123"
    )

    p1 = JobPosting(
        source_id="id-1",
        title="Data Analyst",
        company="Acme",
        location="Bangalore",
        url="https://jobs.example.com/view/99/?utm_source=feedA",
    )
    p2 = JobPosting(
        source_id="id-2",
        title="Data Analyst",
        company="Acme",
        location="Bangalore",
        url="https://jobs.example.com/view/99?utm_source=feedB&adref=123",
    )

    report = deduplicate_postings([p1, p2])
    assert len(report.unique_postings) == 1
    assert report.removed_by_url == 1


def test_fallback_deduplication_by_title_company_location() -> None:
    # Missing URLs and/or synthetic IDs trigger normalized (title, company, location) fallback
    p1 = JobPosting(
        source_id="anon-aaa",
        title="Senior Data Analyst!",
        company="FinScale Analytics",
        location="Bangalore, India",
        url="",
    )
    p2 = JobPosting(
        source_id="anon-bbb",
        title="senior data analyst",
        company="FinScale Analytics",
        location="bangalore india",
        url="",
    )

    report = deduplicate_postings([p1, p2])
    assert len(report.unique_postings) == 1
    assert report.removed_by_fingerprint == 1


def test_distinct_vacancies_are_preserved() -> None:
    postings = [
        JobPosting(
            source_id="id-1",
            title="Data Analyst",
            company="Acme Corp",
            location="Austin, TX",
            url="https://example.com/jobs/1",
        ),
        JobPosting(
            source_id="id-2",
            title="Data Analyst",
            company="Acme Corp",
            location="Dallas, TX",
            url="https://example.com/jobs/2",
        ),
        JobPosting(
            source_id="id-3",
            title="Senior Data Analyst",
            company="Acme Corp",
            location="Austin, TX",
            url="https://example.com/jobs/3",
        ),
        JobPosting(
            source_id="id-4",
            title="Data Analyst",
            company="Beta Inc",
            location="Austin, TX",
            url="https://example.com/jobs/4",
        ),
    ]

    report = deduplicate_postings(postings)
    assert len(report.unique_postings) == 4
    assert report.duplicates_removed == 0
