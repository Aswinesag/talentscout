import html
import math
import re
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from pydantic import ValidationError

from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import SearchQuery

COUNTRY_CURRENCIES = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "au": "AUD",
    "ca": "CAD",
    "nz": "NZD",
    "sg": "SGD",
    "za": "ZAR",
    "br": "BRL",
    "mx": "MXN",
    "pl": "PLN",
    "ch": "CHF",
    "de": "EUR",
    "fr": "EUR",
    "it": "EUR",
    "es": "EUR",
    "nl": "EUR",
    "at": "EUR",
    "be": "EUR",
    "ie": "EUR",
    "pt": "EUR",
}


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""

    value = html.unescape(value)
    value = re.sub(r"<[^>]+>", " ", value)

    return re.sub(r"\s+", " ", value).strip()


def parse_salary(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(number) or number <= 0:
        return None

    return number


def parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None

    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))

        if result.tzinfo is None:
            result = result.replace(tzinfo=UTC)

        return result.astimezone(UTC)

    except ValueError:
        return None


def parse_predicted(value: Any) -> bool | None:
    if value is True or value in (1, "1", "true"):
        return True

    if value is False or value in (0, "0", "false"):
        return False

    return None


def infer_work_mode(title: str) -> str:
    text = title.casefold()

    if re.search(r"\bhybrid\b", text):
        return "hybrid"

    if re.search(
        r"\b(remote|work from home|fully remote)\b",
        text,
    ):
        return "remote"

    if re.search(r"\b(on[- ]?site|office[- ]based)\b", text):
        return "onsite"

    return "unknown"


def safe_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None

    try:
        parts = urlsplit(value)
    except ValueError:
        return None

    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username
        or parts.password
    ):
        return None

    return value


def nested_text(
    raw: dict,
    parent: str,
    child: str,
) -> str | None:
    value = raw.get(parent)

    if not isinstance(value, dict):
        return None

    return clean_text(value.get(child)) or None


def normalize_posting(
    raw: dict,
    query: SearchQuery,
    attempt: int,
) -> JobPosting | None:
    if not isinstance(raw, dict):
        return None

    source_id = raw.get("id")

    if not isinstance(source_id, (str, int)):
        return None

    source_id = str(source_id).strip()
    title = clean_text(raw.get("title"))

    if not source_id or not title:
        return None

    description = clean_text(raw.get("description"))

    salary_min = parse_salary(raw.get("salary_min"))
    salary_max = parse_salary(raw.get("salary_max"))

    if salary_min is not None and salary_max is not None and salary_min > salary_max:
        salary_min = None
        salary_max = None

    salary_currency = None
    salary_period = "unknown"

    if salary_min is not None or salary_max is not None:
        salary_currency = COUNTRY_CURRENCIES.get(query.country_code)

        # Adzuna's standard search salary fields are
        # treated as annualized provider salary values.
        salary_period = "annual"

    try:
        return JobPosting(
            posting_id=(f"adzuna:{query.country_code}:{source_id}"),
            source_id=source_id,
            title=title,
            company=nested_text(raw, "company", "display_name"),
            location=nested_text(raw, "location", "display_name"),
            country_code=query.country_code,
            description=description,
            category=nested_text(raw, "category", "label"),
            contract_type=(clean_text(raw.get("contract_type")) or None),
            contract_time=(clean_text(raw.get("contract_time")) or None),
            salary_min=salary_min,
            salary_max=salary_max,
            salary_currency=salary_currency,
            salary_period=salary_period,
            salary_is_predicted=parse_predicted(raw.get("salary_is_predicted")),
            work_mode=infer_work_mode(title),
            created_at=parse_datetime(raw.get("created")),
            retrieved_at=datetime.now(UTC),
            source_url=safe_url(raw.get("redirect_url")),
            search_title=query.title,
            search_attempt=attempt,
        )

    except ValidationError:
        return None


def normalize_postings(
    raw_postings: list,
    query: SearchQuery,
    attempt: int,
) -> list[JobPosting]:
    normalized = []

    for raw in raw_postings:
        posting = normalize_posting(
            raw,
            query,
            attempt,
        )

        if posting is not None:
            normalized.append(posting)

    return normalized
