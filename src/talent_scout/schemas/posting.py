from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SalaryPeriod = Literal[
    "hourly",
    "daily",
    "weekly",
    "monthly",
    "annual",
    "unknown",
]

WorkMode = Literal[
    "remote",
    "hybrid",
    "onsite",
    "unknown",
]


class JobPosting(BaseModel):
    """Canonical representation of a real job posting."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    posting_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    source: Literal["adzuna"] = "adzuna"

    title: str = Field(min_length=1)
    company: str | None = None
    location: str | None = None
    country_code: str = Field(pattern=r"^[a-z]{2}$")

    description: str = ""

    category: str | None = None
    contract_type: str | None = None
    contract_time: str | None = None

    salary_min: float | None = Field(default=None, ge=0)
    salary_max: float | None = Field(default=None, ge=0)
    salary_currency: str | None = None
    salary_period: SalaryPeriod = "unknown"
    salary_is_predicted: bool | None = None

    work_mode: WorkMode = "unknown"

    created_at: datetime | None = None
    retrieved_at: datetime

    source_url: str | None = None

    search_title: str
    search_attempt: int = Field(ge=0)
