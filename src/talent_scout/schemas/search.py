from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class TitleProposal(BaseModel):
    """Equivalent job titles proposed by the LLM."""

    model_config = ConfigDict(extra="forbid")

    title_variants: list[str] = Field(
        description="Equivalent job-title search variants."
    )


class SearchPlan(BaseModel):
    """Validated instructions for the retrieval pipeline."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    primary_title: str = Field(min_length=1)

    title_variants: list[str] = Field(
        min_length=1,
        max_length=6,
    )

    location: str = Field(min_length=1)

    country_code: str = Field(pattern=r"^[a-z]{2}$")

    lookback_days: int = Field(
        ge=1,
        le=90,
    )

    target_postings: int = Field(gt=0)

    minimum_postings: int = Field(gt=0)

    seniority: str | None = None

    work_mode: (
        Literal[
            "remote",
            "hybrid",
            "onsite",
        ]
        | None
    ) = None

    currency: str | None = Field(
        default=None,
        pattern=r"^[A-Z]{3}$",
    )

    details: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_plan(self) -> "SearchPlan":
        if self.minimum_postings > self.target_postings:
            raise ValueError("Minimum postings cannot exceed target postings.")

        normalized = [title.strip().casefold() for title in self.title_variants]

        if any(not title for title in normalized):
            raise ValueError("Search title variants cannot be empty.")

        if len(normalized) != len(set(normalized)):
            raise ValueError("Search title variants must be unique.")

        if self.primary_title.casefold() not in normalized:
            raise ValueError("Title variants must include the primary title.")

        return self
