from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import BaseMessage

from talent_scout.config import Settings
from talent_scout.processing.inference_policy import (
    InferenceTask,
    get_policy,
)
from talent_scout.processing.rate_limiter import (
    RateLimiter,
    Reservation,
    estimate_tokens,
    parse_retry_after,
)

logger = logging.getLogger(__name__)


def extract_usage_details(raw_response: Any) -> dict[str, int] | None:
    """Extract provider usage metadata without fabricating values.

    Returns input/output/total token counts when valid metadata
    exists; ``None`` when the provider reported nothing usable.
    Missing metadata is never reported as measured zero
    consumption.
    """

    usage = getattr(raw_response, "usage_metadata", None)

    if not isinstance(usage, Mapping):
        metadata = getattr(
            raw_response,
            "response_metadata",
            None,
        )

        if isinstance(metadata, Mapping):
            usage = metadata.get("token_usage")

    if not isinstance(usage, Mapping):
        return None

    def read(*keys: str) -> int | None:
        for key in keys:
            value = usage.get(key)

            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value

        return None

    input_tokens = read("input_tokens", "prompt_tokens")
    output_tokens = read("output_tokens", "completion_tokens")
    total_tokens = read("total_tokens")

    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    if total_tokens is None or total_tokens <= 0:
        return None

    return {
        "input_tokens": input_tokens or 0,
        "output_tokens": output_tokens or 0,
        "total_tokens": total_tokens,
    }


def extract_token_usage(raw_response: Any) -> int | None:
    details = extract_usage_details(raw_response)

    return None if details is None else details["total_tokens"]


class InferenceController:
    """Shared, rate-aware inference admission and accounting."""

    def __init__(
        self,
        settings: Settings,
        limiter: RateLimiter | None = None,
        *,
        allow_token_refunds: bool = False,
        model_name: str | None = None,
    ) -> None:
        self.settings = settings

        # Resolved provider model identity served by this
        # controller. Used for sanitized rate-limit attribution
        # and model-level telemetry; never for credentials.
        self.model_name = (model_name or "").strip() or None

        self.limiter = limiter or RateLimiter(
            tokens_per_minute=(settings.relevance_tokens_per_minute),
            requests_per_minute=(settings.relevance_requests_per_minute),
            max_wait_seconds=(settings.relevance_max_wait_seconds),
        )

        self.allow_token_refunds = allow_token_refunds

        # Settings-driven reconciliation configuration with safe
        # defaults for lightweight test doubles that do not carry
        # the newer configuration fields.
        self.reconciliation_mode: str = getattr(
            settings,
            "inference_reconciliation_mode",
            "conservative",
        )

        self.reconciliation_margin: float = getattr(
            settings,
            "inference_reconciliation_margin",
            0.25,
        )

        self.min_charge_ratio: float = getattr(
            settings,
            "inference_min_charge_ratio",
            0.70,
        )

        # Downward reconciliation is disabled for the remainder
        # of the execution after any provider rate-limit event.
        self.buffered_reconciliation_enabled: bool = True

        self.rate_limit_events = 0
        self.successful_requests = 0
        self.failed_requests = 0

        # Sanitized provider rate-limit diagnostics. Only
        # provider-reported quota facts and local configuration
        # are recorded; authorization headers, API keys and
        # request payloads are never captured.
        self.rate_limit_diagnostics: list[dict[str, Any]] = []

        self.actual_tokens_reported = 0
        self.requests_with_usage = 0
        self.requests_without_usage = 0
        self.reconciled_requests = 0

        # Historical final charges (E1): every admitted request
        # contributes exactly once, independent of sliding-window
        # membership. Window adjustments are counted separately
        # because pruned reservations cannot adjust the window.
        self.effective_token_charges = 0
        self.active_window_adjustments = 0

        self.logical_invocations = 0
        self.oversized_records = 0
        self.restored_assessments = 0
        self.batch_count = 0
        self.batch_size_distribution: dict[int, int] = {}

        # Task-scoped telemetry (Phase 5.2C). Global counters
        # above remain the additive execution totals.
        self._stage_counters: dict[str, dict[str, Any]] = {}

        # Reservation bookkeeping: task attribution, observed
        # usage and single-shot reconciliation guards. The
        # controller holds strong references to active
        # reservations so their identity (``id``) cannot be
        # recycled by the allocator while bookkeeping is pending.
        self._reservation_objects: dict[int, Reservation] = {}
        self._reservation_tasks: dict[int, InferenceTask | None] = {}
        self._pending_usage: dict[int, dict[str, int]] = {}
        # Finalized reservations keep strong references so a
        # recycled object id cannot bypass or duplicate the
        # single-charge guard.
        self._finalized_reservations: dict[int, Reservation] = {}
        self._diagnostic_index: dict[int, dict[str, Any]] = {}

        # Reservation diagnostics (Phase 5.2B).
        self.reservation_diagnostics: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Stage bookkeeping helpers
    # ------------------------------------------------------------------

    def _stage(self, task: InferenceTask | str | None) -> dict[str, Any]:
        key = str(task) if task is not None else "legacy"

        if key not in self._stage_counters:
            self._stage_counters[key] = {
                "task": key,
                "planned_batches": 0,
                "attempted_batches": 0,
                "successful_batches": 0,
                "failed_batches": 0,
                "logical_invocations": 0,
                "retry_invocations": 0,
                "batch_size_distribution": {},
                "reserved_tokens": 0,
                "actual_tokens_reported": 0,
                "effective_token_charge": 0,
                "requests_with_usage": 0,
                "requests_without_usage": 0,
                "admission_waiting_seconds": 0.0,
                "provider_invocation_seconds": 0.0,
                "stage_wall_clock_seconds": 0.0,
                "rate_limit_events": 0,
                "oversized_records": 0,
                "restored_assessments": 0,
                "safety_fallbacks": 0,
            }

        return self._stage_counters[key]

    def register_planned_batches(
        self,
        count: int,
        *,
        task: InferenceTask | str | None = None,
    ) -> None:
        """Record the number of batches the planner produced."""

        if count < 0:
            raise ValueError("Planned batch count cannot be negative.")

        self._stage(task)["planned_batches"] += count

    def register_success(self, *, task: InferenceTask | str | None = None) -> None:
        self.successful_requests += 1
        self._stage(task)["successful_batches"] += 1

    def register_failure(self, *, task: InferenceTask | str | None = None) -> None:
        self.failed_requests += 1
        self._stage(task)["failed_batches"] += 1

    def register_invocation(
        self,
        batch_size: int,
        *,
        task: InferenceTask | str | None = None,
        is_retry: bool = False,
        duration_seconds: float | None = None,
    ) -> None:
        """Record one logical model invocation for a batch."""

        if batch_size < 1:
            raise ValueError("Batch size must be positive.")

        self.logical_invocations += 1
        self.batch_count += 1
        self.batch_size_distribution[batch_size] = (
            self.batch_size_distribution.get(batch_size, 0) + 1
        )

        stage = self._stage(task)
        stage["logical_invocations"] += 1
        stage["attempted_batches"] += 1

        if is_retry:
            stage["retry_invocations"] += 1

        stage["batch_size_distribution"][batch_size] = (
            stage["batch_size_distribution"].get(batch_size, 0) + 1
        )

        if duration_seconds is not None:
            if duration_seconds < 0:
                raise ValueError("Invocation duration cannot be negative.")

            stage["provider_invocation_seconds"] += duration_seconds

    def register_invocation_duration(
        self,
        seconds: float,
        *,
        task: InferenceTask | str | None = None,
    ) -> None:
        """Record provider invocation duration for the last attempt."""

        if seconds < 0:
            raise ValueError("Invocation duration cannot be negative.")

        self._stage(task)["provider_invocation_seconds"] += seconds

    def register_oversized(
        self,
        count: int = 1,
        *,
        task: InferenceTask | str | None = None,
    ) -> None:
        """Record records that exceeded the task token allowance."""

        if count < 1:
            raise ValueError("Oversized record count must be positive.")

        self.oversized_records += count
        self._stage(task)["oversized_records"] += count

    def register_restored(
        self,
        count: int = 1,
        *,
        task: InferenceTask | str | None = None,
    ) -> None:
        """Record assessments restored from durable checkpoints."""

        if count < 0:
            raise ValueError("Restored assessment count cannot be negative.")

        self.restored_assessments += count
        self._stage(task)["restored_assessments"] += count

    def register_stage_duration(
        self,
        seconds: float,
        *,
        task: InferenceTask | str | None = None,
    ) -> None:
        if seconds < 0:
            raise ValueError("Stage duration cannot be negative.")

        self._stage(task)["stage_wall_clock_seconds"] += seconds

    def _stage_token_charge(self, stage: dict[str, Any], charge: int) -> None:
        stage["effective_token_charge"] += charge

    # ------------------------------------------------------------------
    # Estimation and admission
    # ------------------------------------------------------------------

    def _policy(self, task: InferenceTask | str):
        return get_policy(task, self.settings)

    def estimate_request(
        self,
        messages: list[BaseMessage],
        *,
        task: InferenceTask | str | None = None,
        posting_count: int = 0,
    ) -> int:
        if task is not None:
            return self._policy(task).estimate(
                messages,
                posting_count,
            )

        # Backward-compatible estimation for existing callers.
        serialized = json.dumps(
            [
                {
                    "type": message.type,
                    "content": message.content,
                }
                for message in messages
            ],
            ensure_ascii=False,
        )

        return (
            estimate_tokens(serialized)
            + self.settings.relevance_schema_token_reserve
            + self.settings.relevance_output_token_reserve
        )

    def estimate_request_components(
        self,
        messages: list[BaseMessage],
        *,
        task: InferenceTask | str,
        posting_count: int = 0,
    ) -> dict[str, int]:
        """Return the reservation components of one request."""

        policy = self._policy(task)

        serialized = json.dumps(
            [
                {
                    "type": message.type,
                    "content": message.content,
                }
                for message in messages
            ],
            ensure_ascii=False,
        )

        message_tokens = estimate_tokens(serialized)
        schema_tokens = policy.schema_tokens
        output_tokens = policy.output_budget(posting_count)

        return {
            "estimated_message_tokens": message_tokens,
            "estimated_schema_tokens": schema_tokens,
            "estimated_output_tokens": output_tokens,
            "total_reservation": (message_tokens + schema_tokens + output_tokens),
        }

    def acquire(
        self,
        messages: list[BaseMessage],
        *,
        task: InferenceTask | str | None = None,
        posting_count: int = 0,
    ) -> Reservation:
        components: dict[str, int] = {}

        if task is not None:
            components = self.estimate_request_components(
                messages,
                task=task,
                posting_count=posting_count,
            )

            tokens = components["total_reservation"]

        else:
            tokens = self.estimate_request(
                messages,
                task=task,
                posting_count=posting_count,
            )

        logger.info(
            "Inference admission | task=%s | estimated tokens=%s",
            task or "legacy",
            tokens,
        )

        admitted_at = time.perf_counter()

        reservation = self.limiter.acquire(tokens)

        wait_seconds = time.perf_counter() - admitted_at

        self._reservation_objects[id(reservation)] = reservation

        if task is not None:
            stage = self._stage(task)
            stage["reserved_tokens"] += tokens
            stage["admission_waiting_seconds"] += wait_seconds

            self._reservation_tasks[id(reservation)] = InferenceTask(task)

            diagnostic = {
                "task": str(task),
                "posting_count": posting_count,
                **components,
                "total_reservation": tokens,
                "actual_input_tokens": None,
                "actual_output_tokens": None,
                "actual_total_tokens": None,
                "effective_charge": tokens,
                "reservation_overhead": 0,
                "estimation_error": None,
                "reconciliation_mode": self.reconciliation_mode,
                "safety_fallback": False,
                "admission_waiting_seconds": round(
                    wait_seconds,
                    6,
                ),
            }

            self.reservation_diagnostics.append(diagnostic)

            self._diagnostic_index[id(reservation)] = diagnostic

        return reservation

    # ------------------------------------------------------------------
    # Usage observation and reconciliation
    # ------------------------------------------------------------------

    def _effective_buffered_charge(
        self,
        reserved: int,
        actual: int,
    ) -> int:
        """Compute the buffered effective charge.

        The charge is the greatest of:

        1. Actual usage plus the configured safety margin.
        2. The original reservation scaled by the minimum
           charge ratio.
        3. Actual usage itself.

        All values are rounded upward; the provider is never
        charged less than its reported consumption.
        """

        with_margin = math.ceil(actual * (1.0 + self.reconciliation_margin))
        floor = math.ceil(reserved * self.min_charge_ratio)

        return max(with_margin, floor, actual)

    def record_usage(
        self,
        reservation: Reservation,
        raw_response: Any,
    ) -> None:
        """Observe provider usage for one admitted request.

        Conservative mode reconciles upward immediately
        (never below the original reservation). Buffered mode
        stages the observation until semantic validation
        authorizes downward reconciliation; failed or ineligible
        requests retain conservative accounting.
        """

        details = extract_usage_details(raw_response)
        actual = None if details is None else details["total_tokens"]

        task = self._reservation_tasks.get(id(reservation))
        stage = self._stage(task)

        if actual is None:
            self.requests_without_usage += 1
            stage["requests_without_usage"] += 1

            if details is None:
                logger.info(
                    "Inference usage | reserved=%s | actual=unavailable",
                    reservation.tokens,
                )

            return

        self.requests_with_usage += 1
        self.actual_tokens_reported += actual
        stage["requests_with_usage"] += 1
        stage["actual_tokens_reported"] += actual

        # Usage is associated with the admitted reservation by
        # stable object identity. Matching by token value would
        # misattribute usage between same-size reservations and
        # leave other diagnostics with unavailable actuals.
        diagnostic = self._diagnostic_index.get(id(reservation))

        if diagnostic is not None:
            diagnostic["actual_input_tokens"] = details["input_tokens"]
            diagnostic["actual_output_tokens"] = details["output_tokens"]
            diagnostic["actual_total_tokens"] = actual

        self._pending_usage[id(reservation)] = dict(details)

        if self.reconciliation_mode != "buffered_actual":
            self._apply_charge(
                reservation,
                max(reservation.tokens, actual),
                actual,
                safety_fallback=False,
            )

        logger.info(
            "Inference usage | reserved=%s | actual=%s | mode=%s",
            reservation.tokens,
            actual,
            self.reconciliation_mode,
        )

    def _apply_charge(
        self,
        reservation: Reservation,
        charge: int,
        actual: int | None,
        *,
        safety_fallback: bool,
    ) -> bool:
        """Apply the one final accounting record for a reservation.

        The historical effective charge is always recorded for
        every admitted request, including reservations whose
        sliding-window entry was already pruned; window pruning
        is a capacity mechanism and must not discard accounting.

        Returns ``True`` only when the limiter window was still
        holding the reservation and its active charge was
        adjusted; this is reported separately as a window
        adjustment, not as the accounting record itself.
        """

        key = id(reservation)

        if key in self._finalized_reservations:
            # Duplicate reconciliation would artificially create
            # window capacity; a reservation is charged once.
            return False

        task = self._reservation_tasks.get(key)

        window_adjusted = self.limiter.reconcile(
            reservation,
            charge,
            allow_refund=True,
        )

        self._finalized_reservations[key] = reservation

        self._reservation_objects.pop(key, None)
        self._pending_usage.pop(key, None)
        self._reservation_tasks.pop(key, None)

        if actual is not None:
            self.reconciled_requests += 1

        self.effective_token_charges += charge
        self.active_window_adjustments += int(window_adjusted)

        if task is not None:
            self._stage_token_charge(self._stage(task), charge)

        diagnostic = self._diagnostic_index.pop(key, None)

        if diagnostic is not None:
            diagnostic["effective_charge"] = charge
            diagnostic["reservation_overhead"] = (
                diagnostic["total_reservation"] - charge
            )
            diagnostic["estimation_error"] = (
                diagnostic["total_reservation"] - actual if actual is not None else None
            )
            diagnostic["safety_fallback"] = safety_fallback
            diagnostic["window_adjusted"] = window_adjusted

        return window_adjusted

    def authorize_reconciliation(
        self,
        reservation: Reservation,
    ) -> bool:
        """Apply buffered reconciliation after semantic validation.

        Only eligible successful requests reach this point:
        valid usage metadata exists, structured parsing and
        semantic validation both succeeded, buffered mode is
        active, and no rate-limit fallback was triggered.
        """

        if self.reconciliation_mode != "buffered_actual":
            return False

        if not self.buffered_reconciliation_enabled:
            return self.reject_reconciliation(reservation)

        key = id(reservation)

        pending = self._pending_usage.get(key)

        if pending is None:
            return False

        effective = self._effective_buffered_charge(
            reservation.tokens,
            pending["total_tokens"],
        )

        return bool(
            self._apply_charge(
                reservation,
                effective,
                pending["total_tokens"],
                safety_fallback=False,
            )
        )

    def reject_reconciliation(
        self,
        reservation: Reservation,
    ) -> bool:
        """Retain conservative accounting for an ineligible request.

        Used for malformed responses, semantic validation
        failures, missing metadata handling and rate-limit
        fallbacks. The reservation is charged the greater of
        its original estimate and the observed usage.
        """

        key = id(reservation)

        if key in self._finalized_reservations:
            return False

        pending = self._pending_usage.get(key)

        if pending is None:
            # No provider usage was observed: the request retains
            # its original conservative reservation as its final
            # accounting record.
            self._apply_charge(
                reservation,
                reservation.tokens,
                None,
                safety_fallback=True,
            )
            return False

        charge = max(reservation.tokens, pending["total_tokens"])

        task = self._reservation_tasks.get(key)

        applied = self._apply_charge(
            reservation,
            charge,
            pending["total_tokens"],
            safety_fallback=True,
        )

        if applied and task is not None:
            self._stage(task)["safety_fallbacks"] += 1

        return applied

    # ------------------------------------------------------------------
    # Failure handling
    # ------------------------------------------------------------------

    def register_rate_limit(
        self,
        error: Exception,
        attempt: int,
        *,
        task: InferenceTask | str | None = None,
    ) -> float:
        self.rate_limit_events += 1

        stage = self._stage(task)
        stage["rate_limit_events"] += 1

        # A provider rate-limit event proves that window
        # accounting matters; downward reconciliation is disabled
        # for the remainder of the execution and conservative
        # accounting is preserved for subsequent requests.
        self.buffered_reconciliation_enabled = False

        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {})

        raw_retry_after = headers.get("retry-after")

        delay = parse_retry_after(raw_retry_after)

        if delay is None:
            delay = min(
                60.0 * (2**attempt),
                120.0,
            )

        self.limiter.defer(delay)

        self._record_rate_limit_diagnostic(
            task=task,
            delay=delay,
            provider_retry_after=delay if raw_retry_after else None,
            headers=headers,
        )

        logger.warning(
            "Provider cooldown registered | %.2fs",
            delay,
        )

        return delay

    # Sanitized rate-limit header facts. Only these provider
    # headers are recorded; authorization and API-key headers are
    # never captured, logged or exported.
    _RATE_LIMIT_HEADERS = (
        "x-ratelimit-remaining-requests",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
    )

    def _record_rate_limit_diagnostic(
        self,
        *,
        task: InferenceTask | str | None,
        delay: float,
        provider_retry_after: float | None,
        headers: Any,
    ) -> None:
        """Record sanitized, provider-reported quota facts.

        Provider-reported values (retry-after, remaining quotas,
        reset information) are kept verbatim from the headers.
        Inferred causes (quota type, halt reason) are labeled as
        inferences. Nothing here can contain credentials.
        """

        facts: dict[str, str | None] = {}

        for name in self._RATE_LIMIT_HEADERS:
            value = headers.get(name) if headers else None

            facts[name] = str(value) if value is not None else None

        remaining_requests = facts["x-ratelimit-remaining-requests"]
        remaining_tokens = facts["x-ratelimit-remaining-tokens"]

        if remaining_requests == "0":
            quota_type = "requests"

        elif remaining_tokens == "0":
            quota_type = "tokens"

        else:
            quota_type = "unknown"

        diagnostic: dict[str, Any] = {
            "task": str(task) if task is not None else None,
            # Attribution prefers the controller's resolved model
            # identity; the legacy settings fallback preserves the
            # historical behavior for unscoped controllers.
            "model": self.model_name
            or getattr(self.settings, "relevance_model", "")
            or getattr(
                self.settings,
                "groq_model",
                "",
            ),
            "cooldown_seconds": round(delay, 2),
            # Provider-reported fact, when the header was present.
            "provider_retry_after_seconds": (
                round(provider_retry_after, 2)
                if provider_retry_after is not None
                else None
            ),
            "remaining_requests": remaining_requests,
            "remaining_tokens": remaining_tokens,
            "reset_requests": facts["x-ratelimit-reset-requests"],
            "reset_tokens": facts["x-ratelimit-reset-tokens"],
            # Inferred from which quota counter reached zero; not
            # a provider-reported field.
            "inferred_quota_type": quota_type,
            "configured_max_wait_seconds": self.limiter.max_wait_seconds,
        }

        self.rate_limit_diagnostics.append(diagnostic)

        # Bounded history: the most recent diagnostics are
        # sufficient for run reporting.
        del self.rate_limit_diagnostics[:-5]

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def stage_statistics(self, task: InferenceTask | str) -> dict[str, Any]:
        stage = self._stage(task)

        return {
            **stage,
            "batch_size_distribution": dict(
                sorted(
                    stage["batch_size_distribution"].items(),
                    key=lambda item: int(item[0]),
                ),
            ),
            "reconciliation_mode": self.reconciliation_mode,
            "buffered_reconciliation_enabled": (self.buffered_reconciliation_enabled),
        }

    def statistics(self) -> dict[str, Any]:
        return {
            **self.limiter.statistics(),
            "rate_limit_events": self.rate_limit_events,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "actual_tokens_reported": self.actual_tokens_reported,
            "requests_with_usage": self.requests_with_usage,
            "requests_without_usage": self.requests_without_usage,
            "reconciled_requests": self.reconciled_requests,
            "effective_token_charges": self.effective_token_charges,
            "active_window_adjustments": self.active_window_adjustments,
            "token_refunds_enabled": self.allow_token_refunds,
            "reconciliation_mode": self.reconciliation_mode,
            "buffered_reconciliation_enabled": (self.buffered_reconciliation_enabled),
            "logical_invocations": self.logical_invocations,
            "oversized_records": self.oversized_records,
            "restored_assessments": self.restored_assessments,
            "batch_count": self.batch_count,
            "batch_size_distribution": dict(
                sorted(self.batch_size_distribution.items()),
            ),
            "reservation_diagnostics": list(
                self.reservation_diagnostics,
            ),
            "rate_limit_diagnostics": list(
                self.rate_limit_diagnostics,
            ),
        }


class ModelControllerRegistry:
    """Model-aware admission registry over one conservative quota scope.

    Groq rate limits apply per organization; the applicable
    organization-level token and request allowances cannot be
    safely partitioned by model identifier. Until an explicit
    model-scoped quota policy is configured, every resolved model
    shares a single admission window so separate model IDs can
    never bypass shared organization limits. A cooldown registered
    by any model therefore blocks every model — the conservative
    interpretation of an unknown or provider-wide cooldown.

    Each resolved model receives its own
    :class:`InferenceController` instance so task-level telemetry,
    reconciliation state and rate-limit attribution stay scoped to
    the model that actually served the requests. Model-level
    telemetry is the per-controller view; aggregation across
    models sums each controller exactly once, so nothing is
    double-counted. Tasks resolving to the same model share one
    controller instance.
    """

    def __init__(
        self,
        settings: Settings,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.settings = settings

        # Shared admission window: one limiter for every model.
        # Constructed lazily so an injected limiter (tests) or the
        # configured relevance allowance is reused exactly once.
        self._shared_limiter = limiter

        self._controllers: dict[str, InferenceController] = {}

    def controller_for(self, model_name: str) -> InferenceController:
        """Return the shared controller for one resolved model."""

        key = (model_name or "").strip()

        if not key:
            raise ValueError("Resolved model name cannot be empty.")

        if self._shared_limiter is None:
            # One admission window for every model: constructed
            # once from the configured allowance and reused by
            # all controllers so shared organization limits can
            # never be bypassed by separate model identifiers.
            self._shared_limiter = RateLimiter(
                tokens_per_minute=(self.settings.relevance_tokens_per_minute),
                requests_per_minute=(self.settings.relevance_requests_per_minute),
                max_wait_seconds=(self.settings.relevance_max_wait_seconds),
            )

        if key not in self._controllers:
            self._controllers[key] = InferenceController(
                self.settings,
                self._shared_limiter,
                model_name=key,
            )

        return self._controllers[key]

    @property
    def models(self) -> list[str]:
        """Resolved models with at least one admitted invocation."""

        return sorted(self._controllers)

    def statistics(self) -> dict[str, Any]:
        """Aggregate telemetry with a per-model breakdown.

        Each controller contributes its own counters exactly once;
        the aggregate is the sum over models, never a duplicate.
        """

        per_model = {
            model: controller.statistics()
            for model, controller in sorted(self._controllers.items())
        }

        return {
            "quota_scope": "shared_organization_conservative",
            "models": per_model,
            "totals": {
                "successful_requests": sum(
                    model["successful_requests"] for model in per_model.values()
                ),
                "failed_requests": sum(
                    model["failed_requests"] for model in per_model.values()
                ),
                "actual_tokens_reported": sum(
                    model["actual_tokens_reported"] for model in per_model.values()
                ),
                "logical_invocations": sum(
                    model["logical_invocations"] for model in per_model.values()
                ),
                "rate_limit_events": sum(
                    model["rate_limit_events"] for model in per_model.values()
                ),
            },
        }
