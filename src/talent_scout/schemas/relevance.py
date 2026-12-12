from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MatchStatus = Literal[
    "match",
    "mismatch",
    "unknown",
    "not_applicable",
]

RelevanceVerdict = Literal[
    "relevant",
    "irrelevant",
    "uncertain",
]


class ConstraintAssessment(BaseModel):
    """Evidence supporting an individual hiring constraint."""

    model_config = ConfigDict(extra="forbid")

    status: MatchStatus

    evidence: str = Field(
        description=(
            "Short supporting excerpt from the supplied posting. "
            "Empty when evidence is unavailable."
        )
    )

    reason: str


class RequirementAssessment(BaseModel):
    """Assessment of an explicit additional hiring requirement."""

    model_config = ConfigDict(extra="forbid")

    requirement: str

    assessment: ConstraintAssessment


class PostingAssessment(BaseModel):
    """Independent semantic assessments for a job posting."""

    model_config = ConfigDict(extra="forbid")

    posting_id: str

    occupation: ConstraintAssessment
    geography: ConstraintAssessment
    seniority: ConstraintAssessment
    work_mode: ConstraintAssessment
    active_vacancy: ConstraintAssessment

    requirements: list[RequirementAssessment]


class PostingAssessmentBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assessments: list[PostingAssessment]
