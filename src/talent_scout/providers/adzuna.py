import logging
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from talent_scout.config import Settings, get_settings
from talent_scout.schemas.retrieval import SearchQuery

logger = logging.getLogger(__name__)


class AdzunaError(RuntimeError):
    """Base exception for sanitized Adzuna failures."""


class AdzunaAuthenticationError(AdzunaError):
    pass


class AdzunaRateLimitError(AdzunaError):
    pass


class AdzunaResponseError(AdzunaError):
    pass


class AdzunaClient:
    """Bounded, synchronous Adzuna HTTP client."""

    RETRYABLE_STATUS_CODES = {
        408,
        429,
        500,
        502,
        503,
        504,
    }

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.validate_jobs_credentials()

        self._owns_client = client is None

        self.client = (
            client
            if client is not None
            else httpx.Client(
                timeout=self.settings.http_timeout_seconds,
                follow_redirects=False,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "TalentScout/0.2",
                },
            )
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    @staticmethod
    def _retry_delay(
        attempt: int,
        response: httpx.Response | None = None,
    ) -> float:
        delay = min(2**attempt, 20)

        if response is None:
            return float(delay)

        retry_after = response.headers.get("Retry-After")

        if not retry_after:
            return float(delay)

        try:
            requested = float(retry_after)
        except ValueError:
            try:
                retry_date = parsedate_to_datetime(retry_after)

                if retry_date.tzinfo is None:
                    retry_date = retry_date.replace(tzinfo=UTC)

                requested = (retry_date - datetime.now(UTC)).total_seconds()

            except (ValueError, TypeError, OverflowError):
                return float(delay)

        if requested > 60:
            raise AdzunaRateLimitError(
                "Provider requested a retry delay exceeding "
                "the configured execution budget."
            )

        return max(float(delay), requested, 0.0)

    def search(
        self,
        query: SearchQuery,
    ) -> dict[str, Any]:
        base_url = str(self.settings.adzuna_base_url).rstrip("/")

        url = f"{base_url}/jobs/{query.country_code}/search/{query.page}"

        params = {
            "app_id": (self.settings.adzuna_app_id.get_secret_value()),
            "app_key": (self.settings.adzuna_app_key.get_secret_value()),
            "results_per_page": query.results_per_page,
            "what": query.title,
            "where": query.location,
            "max_days_old": query.lookback_days,
            "sort_by": "date",
            "content-type": "application/json",
        }

        max_attempts = self.settings.http_max_retries + 1

        for attempt in range(max_attempts):
            try:
                response = self.client.get(
                    url,
                    params=params,
                )

            except httpx.TransportError as exc:
                if attempt + 1 >= max_attempts:
                    raise AdzunaError(
                        "Adzuna network request failed after bounded retries."
                    ) from None

                logger.warning(
                    "Adzuna transport failure: %s",
                    type(exc).__name__,
                )

                time.sleep(self._retry_delay(attempt))
                continue

            status = response.status_code

            if status in {401, 403}:
                raise AdzunaAuthenticationError(
                    "Adzuna rejected the configured credentials."
                )

            if status in self.RETRYABLE_STATUS_CODES:
                if attempt + 1 >= max_attempts:
                    if status == 429:
                        raise AdzunaRateLimitError(
                            "Adzuna rate limit remained active after bounded retries."
                        )

                    raise AdzunaError(
                        f"Adzuna returned HTTP {status} after bounded retries."
                    )

                delay = self._retry_delay(
                    attempt,
                    response,
                )

                logger.warning(
                    "Adzuna HTTP %s; retrying in %.1fs",
                    status,
                    delay,
                )

                time.sleep(delay)
                continue

            if status != 200:
                raise AdzunaResponseError(f"Adzuna returned HTTP {status}.")

            try:
                payload = response.json()
            except ValueError:
                raise AdzunaResponseError("Adzuna returned invalid JSON.") from None

            if not isinstance(payload, dict):
                raise AdzunaResponseError("Unexpected Adzuna response structure.")

            results = payload.get("results")

            if not isinstance(results, list):
                raise AdzunaResponseError("Adzuna response has no valid results list.")

            count = payload.get("count")

            if type(count) is not int or count < 0:
                count = None

            return {
                "count": count,
                "results": results,
            }

        raise AdzunaError("Adzuna request execution exhausted.")
