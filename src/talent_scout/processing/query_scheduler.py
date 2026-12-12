from dataclasses import dataclass

from talent_scout.schemas.search import SearchPlan

PAGE_SIZE = 50
MAX_PAGE = 100


@dataclass(frozen=True, slots=True)
class QueryCandidate:
    title: str
    page: int
    priority: int

    def as_dict(self) -> dict:
        return {
            "title": self.title,
            "page": self.page,
            "priority": self.priority,
        }


def query_key(
    title: str,
    page: int,
    lookback_days: int,
) -> tuple[str, int, int]:
    return (
        title.strip().casefold(),
        page,
        lookback_days,
    )


def executed_query_keys(
    history: list[dict],
) -> set[tuple[str, int, int]]:
    return {
        query_key(
            record["title"],
            record["page"],
            record["lookback_days"],
        )
        for record in history
    }


def build_query_candidates(
    plan: SearchPlan,
    history: list[dict],
    lookback_days: int,
) -> list[QueryCandidate]:
    """Return unexecuted queries in deterministic priority order."""

    executed = executed_query_keys(history)

    titles = list(dict.fromkeys([plan.primary_title, *plan.title_variants]))

    candidates: list[QueryCandidate] = []

    for title in titles:
        title_key = title.casefold()

        previous = [
            record for record in history if record["title"].casefold() == title_key
        ]

        current = [
            record for record in previous if record["lookback_days"] == lookback_days
        ]

        first_page = query_key(
            title,
            1,
            lookback_days,
        )

        if first_page not in executed:
            # Prefer titles never searched in any window.
            priority = 0 if not previous else 20

            candidates.append(
                QueryCandidate(
                    title=title,
                    page=1,
                    priority=priority,
                )
            )

            continue

        successful = [record for record in current if record["status"] == "success"]

        if not successful:
            continue

        latest = max(
            successful,
            key=lambda record: record["page"],
        )

        next_page = latest["page"] + 1

        if next_page > MAX_PAGE:
            continue

        if latest["received_count"] < PAGE_SIZE:
            continue

        if latest["new_unique_count"] == 0:
            continue

        if (
            query_key(
                title,
                next_page,
                lookback_days,
            )
            in executed
        ):
            continue

        candidates.append(
            QueryCandidate(
                title=title,
                page=next_page,
                priority=10,
            )
        )

    return sorted(
        candidates,
        key=lambda candidate: candidate.priority,
    )
