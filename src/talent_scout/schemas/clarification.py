from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from talent_scout.schemas.request import HiringRequest


class IntakeResult(BaseModel):
    """Structured output of the intake assessment."""

    model_config = ConfigDict(extra="forbid")

    request: HiringRequest

    questions: list[str] = Field(
        description=("Zero to three targeted clarification questions.")
    )

    assumptions: list[str] = Field(
        description=("Explicitly recorded assumptions and inferences.")
    )


class ClarificationRound(BaseModel):
    """A completed human clarification interaction."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    questions: list[str]
    answers: list[str]

    @model_validator(mode="after")
    def validate_interaction(self) -> "ClarificationRound":
        if not 1 <= len(self.questions) <= 3:
            raise ValueError("Expected between one and three questions.")

        if len(self.questions) != len(self.answers):
            raise ValueError("Each question must have a corresponding answer.")

        return self
