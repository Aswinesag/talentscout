import json
from dataclasses import dataclass, field

from langchain_core.tools import BaseTool, tool

from talent_scout.processing.deduplication import (
    deduplicate_postings,
)
from talent_scout.processing.normalization import (
    normalize_postings,
)
from talent_scout.providers.adzuna import (
    AdzunaAuthenticationError,
    AdzunaClient,
    AdzunaError,
    AdzunaRateLimitError,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import (
    SearchAttempt,
    SearchQuery,
)
from talent_scout.schemas.search import SearchPlan


@dataclass
class RetrievalSession:
    """Bounded runtime context for a retrieval attempt."""

    plan: SearchPlan
    client: AdzunaClient

    attempt: int
    lookback_days: int
    max_tool_calls: int
    max_postings: int

    postings: list[JobPosting] = field(default_factory=list)

    attempts: list[SearchAttempt] = field(default_factory=list)

    executed_queries: set[tuple[str, int, int]] = field(default_factory=set)

    tool_calls: int = 0
    duplicates_removed: int = 0
    dropped_due_to_cap: int = 0
    fatal_error: str | None = None

    @property
    def remaining_calls(self) -> int:
        return max(
            0,
            self.max_tool_calls - self.tool_calls,
        )


def create_search_tool(
    session: RetrievalSession,
) -> BaseTool:

    @tool
    def search_jobs(
        title: str,
        page: int = 1,
    ) -> str:
        """Search real job postings using an approved title.

        Args:
            title: An exact title from the approved search plan.
            page: Positive page number for paginated results.

        Returns:
            Compact metadata describing the real search results.
        """

        if session.fatal_error:
            return json.dumps(
                {
                    "status": "failed",
                    "error": session.fatal_error,
                }
            )

        if session.remaining_calls <= 0:
            return json.dumps(
                {
                    "status": "budget_exhausted",
                }
            )

        if len(session.postings) >= session.max_postings:
            return json.dumps(
                {
                    "status": "posting_limit_reached",
                }
            )

        session.tool_calls += 1

        approved_titles = {
            value.casefold(): value for value in session.plan.title_variants
        }

        approved_title = approved_titles.get(title.strip().casefold())

        if approved_title is None:
            return json.dumps(
                {
                    "status": "rejected",
                    "reason": "Title is not approved.",
                    "allowed_titles": (session.plan.title_variants),
                    "remaining_calls": (session.remaining_calls),
                }
            )

        if page < 1 or page > 100:
            return json.dumps(
                {
                    "status": "rejected",
                    "reason": "Invalid page number.",
                }
            )

        query_key = (
            approved_title.casefold(),
            page,
            session.lookback_days,
        )

        if query_key in session.executed_queries:
            return json.dumps(
                {
                    "status": "rejected",
                    "reason": ("This exact query was already executed."),
                    "remaining_calls": (session.remaining_calls),
                }
            )

        session.executed_queries.add(query_key)

        query = SearchQuery(
            title=approved_title,
            location=session.plan.location,
            country_code=session.plan.country_code,
            page=page,
            lookback_days=session.lookback_days,
            results_per_page=50,
        )

        record = SearchAttempt(
            attempt=session.attempt,
            title=query.title,
            location=query.location,
            country_code=query.country_code,
            page=query.page,
            lookback_days=query.lookback_days,
            status="failed",
        )

        try:
            response = session.client.search(query)

        except AdzunaError as exc:
            record.error = str(exc)
            session.attempts.append(record)

            if isinstance(
                exc,
                (
                    AdzunaAuthenticationError,
                    AdzunaRateLimitError,
                ),
            ):
                session.fatal_error = str(exc)

            return json.dumps(
                {
                    "status": "failed",
                    "error": str(exc),
                    "remaining_calls": (session.remaining_calls),
                }
            )

        raw_results = response["results"]

        normalized = normalize_postings(
            raw_results,
            query,
            session.attempt,
        )

        previous_count = len(session.postings)

        combined, duplicates = deduplicate_postings(session.postings + normalized)

        session.duplicates_removed += duplicates

        overflow = max(
            0,
            len(combined) - session.max_postings,
        )

        session.dropped_due_to_cap += overflow

        session.postings = combined[: session.max_postings]

        new_unique = len(session.postings) - previous_count

        record.provider_count = response["count"]
        record.received_count = len(raw_results)
        record.normalized_count = len(normalized)
        record.new_unique_count = new_unique

        record.status = "success" if raw_results else "empty"

        session.attempts.append(record)

        return json.dumps(
            {
                "status": record.status,
                "title": approved_title,
                "page": page,
                "provider_reported_count": (response["count"]),
                "received_count": len(raw_results),
                "new_unique_count": new_unique,
                "total_unique_postings": (len(session.postings)),
                "remaining_calls": (session.remaining_calls),
                "possibly_more_pages": (len(raw_results) == query.results_per_page),
            }
        )

    return search_jobs
