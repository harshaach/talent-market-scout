"""LangChain @tool exposing the JobsProvider for genuine LLM tool calling."""

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.schemas.job import JobSearchResult
from app.schemas.request import SearchQuerySpec
from app.services.jobs_service import AdzunaJobsProvider, JobsAuthError, JobsProvider, JobsProviderError


class AdzunaSearchInput(BaseModel):
    """Validated arguments schema for the Adzuna job search tool."""

    what: str = Field(..., min_length=1, description="Role or job title keywords to search.")
    where: str = Field(..., min_length=1, description="City, state, or region to search.")
    country: str = Field(
        default="us",
        min_length=2,
        max_length=5,
        description="2-letter Adzuna country endpoint code (e.g., 'in' for India, 'us' for United States, 'gb' for UK).",
    )
    max_days_old: int | None = Field(
        default=30,
        ge=1,
        le=365,
        description="Optional filter for maximum posting age in days.",
    )
    employment_type: str | None = Field(
        default=None,
        description="Optional employment type filter ('full_time', 'part_time', 'contract', 'permanent').",
    )
    results_per_page: int = Field(
        default=50,
        ge=1,
        le=50,
        description="Number of postings per page (1-50).",
    )
    max_pages: int = Field(
        default=2,
        ge=1,
        le=10,
        description="Maximum number of paginated API pages to fetch.",
    )


def create_adzuna_search_tool(provider: JobsProvider | None = None) -> BaseTool:
    """Build a LangChain @tool bound to a specific JobsProvider instance."""
    active_provider = provider or AdzunaJobsProvider()

    @tool("search_jobs_adzuna", args_schema=AdzunaSearchInput)
    def search_jobs_adzuna_tool(
        what: str,
        where: str,
        country: str = "us",
        max_days_old: int | None = 30,
        employment_type: str | None = None,
        results_per_page: int = 50,
        max_pages: int = 2,
    ) -> str:
        """Search live job postings using the Adzuna Jobs API and return normalized JSON results."""
        spec = SearchQuerySpec(
            what=what,
            where=where,
            country=country.lower(),
            max_days_old=max_days_old,
            employment_type=employment_type if employment_type in {"full_time", "part_time", "contract", "permanent"} else None,
            results_per_page=results_per_page,
            max_pages=max_pages,
        )
        try:
            result = active_provider.search_jobs(spec)
            return result.model_dump_json()
        except JobsAuthError as exc:
            return JobSearchResult(
                query_what=what,
                query_where=where,
                country_code=country.lower(),
                error=f"AUTH_ERROR: {exc}",
            ).model_dump_json()
        except JobsProviderError as exc:
            return JobSearchResult(
                query_what=what,
                query_where=where,
                country_code=country.lower(),
                error=f"PROVIDER_ERROR: {exc}",
            ).model_dump_json()

    return search_jobs_adzuna_tool


search_jobs_adzuna = create_adzuna_search_tool()
