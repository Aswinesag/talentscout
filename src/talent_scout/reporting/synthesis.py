from __future__ import annotations

import json

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from talent_scout.prompts.brief import BRIEF_SYNTHESIS_PROMPT
from talent_scout.schemas.brief import (
    BriefSelection,
    EvidenceCatalog,
)


def build_synthesis_payload(
    catalog: EvidenceCatalog,
) -> dict:
    """
    Supply compact evidence without transmitting large
    posting-ID lists or raw job descriptions.
    """

    metrics = []

    for metric in catalog.metrics:
        if metric.cohort != "exact_match":
            continue

        metrics.append(
            {
                "id": metric.evidence_id,
                "category": metric.category,
                "kind": metric.kind,
                "label": metric.label,
                "statement": metric.statement,
                "confidence": metric.confidence,
                "support": metric.supporting_posting_count,
                "denominator": metric.denominator,
            }
        )

    return {
        "role": catalog.role,
        "location": catalog.location,
        "coverage": catalog.coverage,
        "exact_match_count": catalog.exact_match_count,
        "occupational_count": catalog.occupational_count,
        "metrics": metrics,
    }


def build_synthesis_messages(
    catalog: EvidenceCatalog,
) -> list:
    payload = build_synthesis_payload(catalog)

    return [
        SystemMessage(
            content=BRIEF_SYNTHESIS_PROMPT,
        ),
        HumanMessage(
            content=json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        ),
    ]


def generate_brief_selection(
    catalog: EvidenceCatalog,
    llm,
) -> BriefSelection:
    """
    Perform one logical structured synthesis invocation.

    Semantic validation is handled independently by the
    evidence verification layer.

    Provider retries remain controlled by the configured
    LangChain model.
    """

    structured_model = llm.with_structured_output(
        BriefSelection,
        method="json_schema",
    )

    response = structured_model.invoke(build_synthesis_messages(catalog))

    if isinstance(response, BriefSelection):
        return response

    return BriefSelection.model_validate(response)
