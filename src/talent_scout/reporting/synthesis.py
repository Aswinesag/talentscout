from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from groq import (
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from talent_scout.evidence.verification import (
    EvidenceVerificationError,
    build_verified_narrative,
    verify_catalog_integrity,
)
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.inference_policy import (
    InferenceTask,
)
from talent_scout.processing.rate_limiter import (
    InferenceWaitExceeded,
    TokenReservationExceeded,
)
from talent_scout.processing.structured_inference import (
    parse_structured_response,
)
from talent_scout.prompts.brief import (
    BRIEF_REPAIR_PROMPT,
    BRIEF_SYNTHESIS_PROMPT,
)
from talent_scout.reporting.selection import (
    DiscretionarySelection,
    assemble_selection,
    deterministic_selection,
    is_actionable_skill,
)
from talent_scout.schemas.brief import (
    BriefNarrative,
    BriefSelection,
    EvidenceCatalog,
)
from talent_scout.schemas.intelligence import MarketIntelligence

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SynthesisResult:
    selection: BriefSelection
    narrative: BriefNarrative
    statistics: dict


def build_synthesis_payload(
    catalog: EvidenceCatalog,
) -> dict:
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
    repair_reason: str | None = None,
) -> list:
    payload = build_compact_candidate_payload(catalog)

    allowed = {
        metric.evidence_id
        for metric in catalog.metrics
        if metric.cohort == "exact_match"
        and (
            (metric.category == "demand" and metric.kind != "posting_count")
            or is_actionable_skill(metric)
        )
    }

    payload["metrics"] = [
        metric for metric in payload["metrics"] if metric["id"] in allowed
    ]

    prompt = BRIEF_SYNTHESIS_PROMPT

    if repair_reason:
        prompt += "\n" + BRIEF_REPAIR_PROMPT
        payload["verification_error"] = repair_reason

    return [
        SystemMessage(content=prompt),
        HumanMessage(
            content=json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        ),
    ]


def invoke_discretionary_selection(
    structured_model,
    catalog: EvidenceCatalog,
    repair_reason: str | None = None,
) -> DiscretionarySelection:
    response = structured_model.invoke(
        build_synthesis_messages(
            catalog,
            repair_reason,
        )
    )

    if isinstance(response, DiscretionarySelection):
        return response

    return DiscretionarySelection.model_validate(response)


def generate_brief_selection(
    catalog: EvidenceCatalog,
    llm,
) -> BriefSelection:
    structured = llm.with_structured_output(
        DiscretionarySelection,
        method="json_schema",
    )

    discretionary = invoke_discretionary_selection(
        structured,
        catalog,
    )

    return assemble_selection(
        discretionary,
        catalog,
    )


def synthesize_narrative(
    catalog: EvidenceCatalog,
    intelligence: MarketIntelligence,
    llm=None,
    controller: InferenceController | None = None,
    *,
    max_attempts: int = 2,
) -> SynthesisResult:
    if not 1 <= max_attempts <= 2:
        raise ValueError("Synthesis attempts must be between one and two.")

    verify_catalog_integrity(
        catalog,
        intelligence,
    )

    statistics = {
        "max_attempts": max_attempts,
        "logical_invocations": 0,
        "successful_invocations": 0,
        "failed_invocations": 0,
        "semantic_rejections": 0,
        "repair_attempts": 0,
        "fallback_used": False,
        "failure_types": [],
    }

    repair_reason = None

    if llm is not None:
        try:
            structured = llm.with_structured_output(
                DiscretionarySelection,
                method="json_schema",
                include_raw=True,
            )
        except Exception as exc:
            statistics["failure_types"].append(type(exc).__name__)
            structured = None

        if structured is not None:
            for attempt in range(max_attempts):
                messages = build_synthesis_messages(
                    catalog,
                    repair_reason,
                )

                reservation = None

                if controller is not None:
                    try:
                        reservation = controller.acquire(
                            messages,
                            task=InferenceTask.SYNTHESIS,
                            posting_count=0,
                        )
                    except (
                        InferenceWaitExceeded,
                        TokenReservationExceeded,
                    ) as exc:
                        statistics["failure_types"].append(type(exc).__name__)
                        break

                statistics["logical_invocations"] += 1

                if attempt:
                    statistics["repair_attempts"] += 1

                try:
                    response = structured.invoke(messages)

                    if controller is not None:
                        controller.register_invocation(
                            1,
                            task=InferenceTask.SYNTHESIS,
                            is_retry=bool(attempt),
                        )

                        discretionary = parse_structured_response(
                            response,
                            DiscretionarySelection,
                            controller=controller,
                            reservation=reservation,
                        )

                    else:
                        discretionary = DiscretionarySelection.model_validate(response)

                    selection = assemble_selection(
                        discretionary,
                        catalog,
                    )

                    narrative = build_verified_narrative(
                        selection,
                        catalog,
                        intelligence,
                        synthesis_method="llm_verified",
                    )

                except EvidenceVerificationError as exc:
                    statistics["semantic_rejections"] += 1
                    statistics["failed_invocations"] += 1
                    statistics["failure_types"].append(type(exc).__name__)

                    if controller is not None:
                        if reservation is not None:
                            controller.reject_reconciliation(reservation)

                        controller.register_failure(task=InferenceTask.SYNTHESIS)

                    repair_reason = str(exc)

                    logger.warning(
                        "Synthesis selection rejected; attempt=%s",
                        attempt + 1,
                    )

                    continue

                except (
                    AuthenticationError,
                    PermissionDeniedError,
                ) as exc:
                    statistics["failed_invocations"] += 1
                    statistics["failure_types"].append(type(exc).__name__)

                    if controller is not None:
                        if reservation is not None:
                            controller.reject_reconciliation(reservation)

                        controller.register_failure(task=InferenceTask.SYNTHESIS)

                    break

                except RateLimitError as exc:
                    statistics["failed_invocations"] += 1
                    statistics["failure_types"].append(type(exc).__name__)

                    if controller is not None:
                        if reservation is not None:
                            controller.reject_reconciliation(reservation)

                        controller.register_failure(task=InferenceTask.SYNTHESIS)
                        controller.register_rate_limit(
                            exc,
                            attempt,
                            task=InferenceTask.SYNTHESIS,
                        )

                    # Prefer a verified report over another
                    # expensive rate-limit retry.
                    break

                except Exception as exc:
                    statistics["failed_invocations"] += 1
                    statistics["failure_types"].append(type(exc).__name__)

                    if controller is not None:
                        if reservation is not None:
                            controller.reject_reconciliation(reservation)

                        controller.register_failure(task=InferenceTask.SYNTHESIS)

                    repair_reason = (
                        "Previous response could not be "
                        "validated against the selection schema."
                    )

                    continue

                else:
                    statistics["successful_invocations"] += 1

                    if controller is not None:
                        if reservation is not None:
                            controller.authorize_reconciliation(reservation)

                        controller.register_success(task=InferenceTask.SYNTHESIS)

                    return SynthesisResult(
                        selection=selection,
                        narrative=narrative,
                        statistics=statistics,
                    )

    selection = deterministic_selection(catalog)

    narrative = build_verified_narrative(
        selection,
        catalog,
        intelligence,
        synthesis_method="deterministic_fallback",
    )

    statistics["fallback_used"] = True

    return SynthesisResult(
        selection=selection,
        narrative=narrative,
        statistics=statistics,
    )


def build_compact_candidate_payload(
    catalog: EvidenceCatalog,
) -> dict:
    metrics = []

    for metric in catalog.metrics:
        if metric.cohort != "exact_match":
            continue

        eligible = (
            metric.category == "demand" and metric.kind != "posting_count"
        ) or is_actionable_skill(metric)

        if not eligible:
            continue

        metrics.append(
            {
                "id": metric.evidence_id,
                "category": metric.category,
                "kind": metric.kind,
                "label": metric.label,
                "confidence": metric.confidence,
                "support": metric.supporting_posting_count,
                "denominator": metric.denominator,
                "value": metric.value,
                "percentage": metric.percentage,
            }
        )

    return {
        "role": catalog.role,
        "location": catalog.location,
        "coverage": catalog.coverage,
        "exact_match_count": catalog.exact_match_count,
        "metrics": metrics,
    }
