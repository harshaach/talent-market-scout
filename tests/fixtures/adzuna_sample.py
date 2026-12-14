"""Realistic Adzuna API response fixtures for deterministic offline tests."""

ADZUNA_BANGALORE_PAGE_1 = {
    "count": 3,
    "results": [
        {
            "id": "adz-in-1001",
            "title": "<strong>Data Analyst</strong>",
            "company": {"display_name": "FinScale Analytics"},
            "location": {"display_name": "Bangalore, Karnataka", "area": ["India", "Karnataka", "Bangalore"]},
            "description": "Looking for SQL, Python, and Tableau skills. Compensation 1400000 INR per annum.",
            "created": "2026-12-10T09:30:00Z",
            "redirect_url": "https://www.adzuna.in/jobs/details/1001?utm_source=api",
            "salary_min": 1200000,
            "salary_max": 1600000,
            "salary_is_predicted": "0",
            "contract_time": "full_time",
            "category": {"label": "IT Jobs"},
        },
        {
            "id": "adz-in-1002",
            "title": "Junior Business & Data Analyst",
            "company": {},
            "location": {},
            "description": "Hybrid role using Excel and Power BI.",
            "created": "2026-12-08T12:00:00Z",
            "redirect_url": "https://www.adzuna.in/jobs/details/1002",
            "salary_min": None,
            "salary_max": None,
        },
    ],
}

ADZUNA_US_HOURLY_AND_UNKNOWN = {
    "count": 2,
    "results": [
        {
            "id": "adz-us-2001",
            "title": "Contract Software Engineer",
            "company": {"display_name": "LoneStar Systems"},
            "location": {"display_name": "Austin, Texas"},
            "description": "6-month contract paying $75 per hour for Python and FastAPI.",
            "created": "2026-12-11T14:00:00Z",
            "redirect_url": "https://www.adzuna.com/land/ad/2001",
            "salary_min": 70,
            "salary_max": 80,
        },
        {
            "id": "adz-us-2002",
            "title": "Backend Engineer",
            "company": {"display_name": "CloudForge"},
            "location": {"display_name": "Dallas, Texas"},
            "description": "Build distributed Python microservices. Competitive pay.",
            "created": "2026-12-09T10:00:00Z",
            "redirect_url": "https://www.adzuna.com/land/ad/2002",
            "salary_min": 130000,
            "salary_max": 160000,
        },
    ],
}
