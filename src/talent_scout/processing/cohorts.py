from dataclasses import dataclass

from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import (
    RelevanceDecision,
)


@dataclass(slots=True)
class AnalyticalCohorts:
    occupational: list[JobPosting]
    exact: list[JobPosting]
    uncertain: list[JobPosting]
    excluded: list[JobPosting]

    def statistics(self) -> dict:
        return {
            "occupational_postings": len(self.occupational),
            "exact_match_postings": len(self.exact),
            "occupational_only_postings": (len(self.occupational) - len(self.exact)),
            "uncertain_exact_fit_postings": len(self.uncertain),
            "excluded_exact_fit_postings": len(self.excluded),
        }


def build_cohorts(
    postings: list[JobPosting],
    decisions: list[RelevanceDecision],
) -> AnalyticalCohorts:
    decision_index = {decision.posting_id: decision for decision in decisions}

    occupational: list[JobPosting] = []
    exact: list[JobPosting] = []
    uncertain: list[JobPosting] = []
    excluded: list[JobPosting] = []

    seen_ids: set[str] = set()

    for posting in postings:
        posting_id = posting.posting_id

        if posting_id in seen_ids:
            raise ValueError("Duplicate posting ID in cohort input.")

        seen_ids.add(posting_id)

        decision = decision_index.get(posting_id)

        if decision is None:
            uncertain.append(posting)
            continue

        if decision.verdict == "relevant":
            if decision.occupational_verdict != "relevant":
                raise ValueError(
                    "Exact-match posting must also belong to the occupational cohort."
                )

            exact.append(posting)

        elif decision.verdict == "uncertain":
            uncertain.append(posting)

        else:
            excluded.append(posting)

        if decision.occupational_verdict == "relevant":
            occupational.append(posting)

    return AnalyticalCohorts(
        occupational=occupational,
        exact=exact,
        uncertain=uncertain,
        excluded=excluded,
    )
