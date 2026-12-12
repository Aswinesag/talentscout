from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HiringRequest(BaseModel):
    """Structured representation of the user's hiring intent."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    role: str | None = Field(description="Specific job title, if known.")

    location: str | None = Field(description="Requested geographic search scope.")

    country_code: str | None = Field(description="Lowercase ISO alpha-2 country code.")

    seniority: str | None = Field(description="Explicitly requested experience level.")

    work_mode: (
        Literal[
            "remote",
            "hybrid",
            "onsite",
        ]
        | None
    )

    currency: str | None = Field(description="Requested ISO currency code.")

    details: list[str] = Field(
        description=("Additional explicit hiring requirements, skills or constraints.")
    )
