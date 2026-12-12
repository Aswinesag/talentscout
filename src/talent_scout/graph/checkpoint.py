from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import (
    JsonPlusSerializer,
)

ALLOWED_CHECKPOINT_TYPES = [
    (
        "talent_scout.schemas.request",
        "HiringRequest",
    ),
    (
        "talent_scout.schemas.clarification",
        "ClarificationRound",
    ),
    (
        "talent_scout.schemas.search",
        "SearchPlan",
    ),
]


def create_checkpointer() -> InMemorySaver:
    """Create a checkpoint saver with trusted schema types."""

    serializer = JsonPlusSerializer(
        allowed_msgpack_modules=ALLOWED_CHECKPOINT_TYPES,
    )

    return InMemorySaver(
        serde=serializer,
    )
