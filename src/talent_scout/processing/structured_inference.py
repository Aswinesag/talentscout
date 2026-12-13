from __future__ import annotations

from pydantic import BaseModel

from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.rate_limiter import Reservation


class StructuredResponseError(ValueError):
    """The provider response failed structured parsing."""


def parse_structured_response[T: BaseModel](
    response: object,
    schema: type[T],
    *,
    controller: InferenceController | None = None,
    reservation: Reservation | None = None,
) -> T:
    if isinstance(response, schema):
        return response

    if not isinstance(response, dict):
        raise StructuredResponseError("Unexpected structured response type.")

    if "raw" not in response:
        return schema.model_validate(response)

    raw = response.get("raw")

    # Record provider usage even when parsing subsequently fails.
    if controller is not None and reservation is not None:
        controller.record_usage(
            reservation,
            raw,
        )

    if response.get("parsing_error") is not None:
        raise StructuredResponseError("Provider response failed structured parsing.")

    parsed = response.get("parsed")

    if parsed is None:
        raise StructuredResponseError("Provider returned no parsed structured output.")

    return schema.model_validate(parsed)
