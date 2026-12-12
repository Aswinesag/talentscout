import json
from dataclasses import dataclass, field

from langchain_core.tools import BaseTool, tool

from talent_scout.processing.deduplication import (
    deduplicate_postings,
)
from talent_scout.processing.normalization import (
    normalize_postings,
)
from talent_scout.processing.query_scheduler import (
    build_query_candidates,
    executed_query_keys,
    query_key,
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

    previous_attempts: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Restore executed queries from previous attempts."""

        self.executed_queries.update(executed_query_keys(self.previous_attempts))

    @property
    def remaining_calls(self) -> int:
        """Return the remaining tool-call allowance."""

        return max(
            0,
            self.max_tool_calls - self.tool_calls,
        )

    @property
    def search_history(self) -> list[dict]:
        """Return complete history for the current run."""

        return self.previous_attempts + [
            record.model_dump(mode="json") for record in self.attempts
        ]


def create_search_tool(
    session: RetrievalSession,
) -> BaseTool:
    """Create a real, constrained Adzuna search tool."""

    @tool
    def search_jobs(
        title: str,
        page: int = 1,
    ) -> str:
        """Search real job postings using an approved title.

        Args:
            title: An exact title from the approved search plan.
            page: Positive page number from available candidates.

        Returns:
            Compact metadata describing the real search results.
        """

        # -------------------------------------------------
        # 1. Runtime guardrails
        # -------------------------------------------------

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
                    "remaining_calls": 0,
                }
            )

        if len(session.postings) >= session.max_postings:
            return json.dumps(
                {
                    "status": "posting_limit_reached",
                    "total_unique_postings": len(session.postings),
                }
            )

        # Rejected requests also consume budget.
        session.tool_calls += 1

        # -------------------------------------------------
        # 2. Approved-title validation
        # -------------------------------------------------

        approved_titles = {
            value.casefold(): value for value in session.plan.title_variants
        }

        approved_title = approved_titles.get(title.strip().casefold())

        if approved_title is None:
            return json.dumps(
                {
                    "status": "rejected",
                    "reason": ("Title is not approved."),
                    "allowed_titles": (session.plan.title_variants),
                    "remaining_calls": (session.remaining_calls),
                }
            )

        # -------------------------------------------------
        # 3. Pagination validation
        # -------------------------------------------------

        if page < 1 or page > 100:
            return json.dumps(
                {
                    "status": "rejected",
                    "reason": ("Invalid page number."),
                    "remaining_calls": (session.remaining_calls),
                }
            )

        # -------------------------------------------------
        # 4. Cross-attempt duplicate-query protection
        # -------------------------------------------------

        key = query_key(
            approved_title,
            page,
            session.lookback_days,
        )

        if key in session.executed_queries:
            return json.dumps(
                {
                    "status": "rejected",
                    "reason": ("This exact query was already executed."),
                    "remaining_calls": (session.remaining_calls),
                }
            )

        # -------------------------------------------------
        # 5. Query scheduler enforcement
        # -------------------------------------------------

        candidates = build_query_candidates(
            plan=session.plan,
            history=session.search_history,
            lookback_days=session.lookback_days,
        )

        allowed_queries = {
            (
                candidate.title.casefold(),
                candidate.page,
            )
            for candidate in candidates
        }

        requested_query = (
            approved_title.casefold(),
            page,
        )

        if requested_query not in allowed_queries:
            return json.dumps(
                {
                    "status": "rejected",
                    "reason": ("Query is not an available search candidate."),
                    "available_queries": [
                        candidate.as_dict() for candidate in candidates
                    ],
                    "remaining_calls": (session.remaining_calls),
                }
            )

        # -------------------------------------------------
        # 6. Construct validated provider query
        # -------------------------------------------------

        query = SearchQuery(
            title=approved_title,
            location=session.plan.location,
            country_code=session.plan.country_code,
            page=page,
            lookback_days=session.lookback_days,
            results_per_page=50,
        )

        session.executed_queries.add(key)

        record = SearchAttempt(
            attempt=session.attempt,
            title=query.title,
            location=query.location,
            country_code=query.country_code,
            page=query.page,
            lookback_days=query.lookback_days,
            status="failed",
        )

        # -------------------------------------------------
        # 7. Execute real Adzuna API request
        # -------------------------------------------------

        try:
            response = session.client.search(query)

        except AdzunaError as exc:
            # The provider implementation is responsible
            # for sanitizing its public error messages.
            error_message = str(exc)

            record.error = error_message

            session.attempts.append(record)

            if isinstance(
                exc,
                (
                    AdzunaAuthenticationError,
                    AdzunaRateLimitError,
                ),
            ):
                session.fatal_error = error_message

            return json.dumps(
                {
                    "status": "failed",
                    "title": approved_title,
                    "page": page,
                    "error": error_message,
                    "remaining_calls": (session.remaining_calls),
                }
            )

        # -------------------------------------------------
        # 8. Normalize provider results
        # -------------------------------------------------

        raw_results = response["results"]

        record.provider_count = response["count"]

        record.received_count = len(raw_results)

        try:
            normalized = normalize_postings(
                raw_results,
                query,
                session.attempt,
            )

            record.normalized_count = len(normalized)

            # ---------------------------------------------
            # 9. Deduplicate against all retained postings
            # ---------------------------------------------

            previous_count = len(session.postings)

            combined, duplicates = deduplicate_postings(session.postings + normalized)

        except Exception as exc:
            record.error = f"Posting processing failed: {type(exc).__name__}."

            session.attempts.append(record)

            return json.dumps(
                {
                    "status": "failed",
                    "title": approved_title,
                    "page": page,
                    "error": record.error,
                    "remaining_calls": (session.remaining_calls),
                }
            )

        session.duplicates_removed += duplicates

        # -------------------------------------------------
        # 10. Enforce maximum posting retention
        # -------------------------------------------------

        overflow = max(
            0,
            len(combined) - session.max_postings,
        )

        session.dropped_due_to_cap += overflow

        session.postings = combined[: session.max_postings]

        new_unique = len(session.postings) - previous_count

        # -------------------------------------------------
        # 11. Record authoritative search metadata
        # -------------------------------------------------

        record.new_unique_count = new_unique

        record.status = "success" if raw_results else "empty"

        session.attempts.append(record)

        # -------------------------------------------------
        # 12. Return compact tool output
        # -------------------------------------------------

        return json.dumps(
            {
                "status": record.status,
                "title": approved_title,
                "page": page,
                "lookback_days": (session.lookback_days),
                "provider_reported_count": (response["count"]),
                "received_count": len(raw_results),
                "normalized_count": len(normalized),
                "new_unique_count": (new_unique),
                "duplicates_removed": (duplicates),
                "total_unique_postings": len(session.postings),
                "remaining_calls": (session.remaining_calls),
                "possibly_more_pages": (
                    len(raw_results) == query.results_per_page
                    and new_unique > 0
                    and page < 100
                    and len(session.postings) < session.max_postings
                ),
            }
        )

    return search_jobs
