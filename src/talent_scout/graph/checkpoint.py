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
    """Create a checkpoint saver with trusted schema types.

    Recovery scope note (Phase 5C): InMemorySaver supports
    native LangGraph interrupts and same-process
    ``Command(resume=...)`` continuation only. It does not
    provide cross-process graph-state recovery.

    Cross-process durability is provided at the assessment
    level instead: durable relevance and skill checkpoints
    under ``artifacts/checkpoints/<thread_id>/`` allow a new
    graph instance to reuse every completed provider
    assessment without re-invoking the provider. Full
    cross-process graph-state resumption would require a
    persistent LangGraph checkpointer (for example
    ``langgraph-checkpoint-sqlite``), which is deliberately
    not introduced here.
    """

    serializer = JsonPlusSerializer(
        allowed_msgpack_modules=ALLOWED_CHECKPOINT_TYPES,
    )

    return InMemorySaver(
        serde=serializer,
    )
