from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SkillCategory = Literal[
    "technical",
    "tool",
    "domain",
    "interpersonal",
    "methodology",
    "certification",
    "other",
]

RequirementLevel = Literal[
    "required",
    "preferred",
    "mentioned",
]

ExtractionStatus = Literal[
    "completed",
    "failed",
    "pending",
]


class SkillMention(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    category: SkillCategory
    requirement_level: RequirementLevel
    evidence: str = Field(min_length=1, max_length=600)


class PostingSkillExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    posting_id: str
    skills: list[SkillMention] = Field(max_length=60)


class SkillExtractionBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    extractions: list[PostingSkillExtraction]


class VerifiedSkill(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_name: str
    original_name: str
    category: SkillCategory
    requirement_level: RequirementLevel
    evidence: str


class PostingSkillAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    posting_id: str
    execution_status: ExtractionStatus
    skills: list[VerifiedSkill] = Field(default_factory=list)
    rejected_mentions: int = Field(default=0, ge=0)
    failure_reason: str | None = None

    @model_validator(mode="after")
    def validate_assessment(self) -> PostingSkillAssessment:
        if self.execution_status != "completed" and self.skills:
            raise ValueError("Incomplete assessments cannot contain verified skills.")

        if self.execution_status == "completed" and self.failure_reason is not None:
            raise ValueError("Completed assessments cannot contain a failure reason.")

        names = [skill.canonical_name.casefold() for skill in self.skills]

        if len(names) != len(set(names)):
            raise ValueError("Duplicate canonical skills within a posting.")

        return self


class SkillFrequency(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_name: str
    category: SkillCategory

    posting_count: int = Field(ge=1)
    required_count: int = Field(ge=0)
    preferred_count: int = Field(ge=0)
    mentioned_count: int = Field(ge=0)

    frequency_percentage: float = Field(ge=0, le=100)

    posting_ids: list[str]

    @model_validator(mode="after")
    def validate_counts(self) -> SkillFrequency:
        if len(set(self.posting_ids)) != self.posting_count:
            raise ValueError("Skill evidence count mismatch.")

        if len(self.posting_ids) != self.posting_count:
            raise ValueError("Duplicate skill evidence IDs.")

        total = self.required_count + self.preferred_count + self.mentioned_count

        if total != self.posting_count:
            raise ValueError("Requirement counts do not reconcile.")

        return self


class SkillsIntelligence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cohort: Literal["exact_match", "occupational"]

    total_postings: int = Field(ge=0)
    completed_assessments: int = Field(ge=0)
    failed_assessments: int = Field(ge=0)
    pending_assessments: int = Field(ge=0)

    extraction_coverage_percentage: float = Field(
        ge=0,
        le=100,
    )

    unique_skills: int = Field(ge=0)
    rejected_mentions: int = Field(ge=0)

    frequencies: list[SkillFrequency] = Field(default_factory=list)

    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_statistics(self) -> SkillsIntelligence:
        total = (
            self.completed_assessments
            + self.failed_assessments
            + self.pending_assessments
        )

        if total != self.total_postings:
            raise ValueError("Extraction counts do not reconcile.")

        if self.unique_skills != len(self.frequencies):
            raise ValueError("Unique skill count mismatch.")

        names = [item.canonical_name.casefold() for item in self.frequencies]

        if len(names) != len(set(names)):
            raise ValueError("Duplicate skill frequencies.")

        expected_coverage = (
            round(
                100 * self.completed_assessments / self.total_postings,
                2,
            )
            if self.total_postings
            else 0.0
        )

        if abs(expected_coverage - self.extraction_coverage_percentage) > 0.01:
            raise ValueError("Invalid extraction coverage.")

        for frequency in self.frequencies:
            if frequency.posting_count > self.completed_assessments:
                raise ValueError("Skill count exceeds assessed postings.")

            expected = round(
                100 * frequency.posting_count / self.completed_assessments,
                2,
            )

            if abs(expected - frequency.frequency_percentage) > 0.01:
                raise ValueError("Invalid skill frequency.")

        return self
