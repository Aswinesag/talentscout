from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from talent_scout.analytics.confidence import ConfidenceAssessment
from talent_scout.analytics.outlook import OutlookAssessment
from talent_scout.schemas.analytics import MarketAnalytics
from talent_scout.schemas.skills import SkillsIntelligence


class CohortConfidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    demand: ConfidenceAssessment
    recency: ConfidenceAssessment
    compensation: ConfidenceAssessment
    skills: ConfidenceAssessment

    skill_metrics: dict[str, ConfidenceAssessment] = Field(default_factory=dict)


class MarketIntelligence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["3.1"] = "3.1"

    market: MarketAnalytics

    exact_match_skills: SkillsIntelligence
    occupational_skills: SkillsIntelligence

    exact_match_confidence: CohortConfidence
    occupational_confidence: CohortConfidence

    outlook: OutlookAssessment

    skill_inference_statistics: dict = Field(default_factory=dict)

    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_intelligence(self):
        pairs = [
            (
                self.market.exact_match,
                self.exact_match_skills,
                self.exact_match_confidence,
            ),
            (
                self.market.occupational,
                self.occupational_skills,
                self.occupational_confidence,
            ),
        ]

        for analytics, skills, confidence in pairs:
            if analytics.cohort != skills.cohort:
                raise ValueError("Skill cohort mismatch.")

            if analytics.demand.posting_count != skills.total_postings:
                raise ValueError("Skill sample size mismatch.")

            allowed_ids = set(analytics.demand.evidence.posting_ids)

            for frequency in skills.frequencies:
                if not set(frequency.posting_ids).issubset(allowed_ids):
                    raise ValueError("Skill evidence outside analytical cohort.")

                metric = confidence.skill_metrics.get(frequency.canonical_name)

                if metric is None:
                    raise ValueError("Missing skill confidence assessment.")

                if metric.supporting_postings != frequency.posting_count:
                    raise ValueError("Skill confidence evidence mismatch.")

        if (
            self.outlook.supporting_postings
            > self.market.occupational.demand.posting_count
        ):
            raise ValueError("Outlook evidence count mismatch.")

        return self
