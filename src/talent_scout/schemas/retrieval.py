from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from talent_scout.schemas.relevance import PostingAssessment


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    location: str = Field(min_length=1, max_length=200)
    country_code: str = Field(pattern=r"^[a-z]{2}$")

    page: int = Field(default=1, ge=1, le=100)
    lookback_days: int = Field(ge=1, le=90)

    results_per_page: int = Field(
        default=50,
        ge=1,
        le=50,
    )


class SearchAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt: int = Field(ge=0)

    title: str
    location: str
    country_code: str

    page: int
    lookback_days: int

    provider_count: int | None = None

    received_count: int = 0
    normalized_count: int = 0
    new_unique_count: int = 0

    status: Literal[
        "success",
        "empty",
        "failed",
        "rejected",
    ]

    error: str | None = None


class RelevanceDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    posting_id: str

    verdict: Literal[
        "relevant",
        "irrelevant",
        "uncertain",
    ]

    reason: str

    occupational_verdict: Literal[
        "relevant",
        "irrelevant",
        "uncertain",
    ] = "uncertain"

    assessment: PostingAssessment | None = None

    policy_version: str = "legacy"

    execution_status: Literal[
        "completed",
        "failed",
        "pending",
    ] = "completed"

    @property
    def recoverable(self) -> bool:
        return self.execution_status in {
            "failed",
            "pending",
        }


class RelevanceBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[RelevanceDecision]


class RetrievalStatistics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_calls: int = 0
    successful_searches: int = 0
    failed_searches: int = 0

    raw_postings_received: int = 0
    normalized_postings: int = 0
    duplicates_removed: int = 0

    unique_postings: int = 0
    relevant_postings: int = 0
    irrelevant_postings: int = 0
    uncertain_postings: int = 0
    completed_assessments: int = 0
    failed_assessments: int = 0
    pending_assessments: int = 0
    broadening_attempts: int = 0

    coverage: Literal[
        "target_met",
        "sufficient",
        "limited",
        "empty",
        "incomplete",
    ] = "empty"
