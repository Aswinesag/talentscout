import hashlib
import re
from urllib.parse import (
    parse_qsl,
    urlencode,
    urlsplit,
    urlunsplit,
)

from talent_scout.schemas.posting import JobPosting

TRACKING_PARAMETERS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_content",
    "utm_term",
    "gclid",
    "fbclid",
}


def normalize_text(value: str | None) -> str:
    if not value:
        return ""

    return re.sub(
        r"\s+",
        " ",
        value.casefold(),
    ).strip()


def canonical_url(url: str | None) -> str | None:
    if not url:
        return None

    try:
        parts = urlsplit(url)

        query = [
            (key, value)
            for key, value in parse_qsl(
                parts.query,
                keep_blank_values=True,
            )
            if key.casefold() not in TRACKING_PARAMETERS
        ]

        return urlunsplit(
            (
                parts.scheme.casefold(),
                parts.netloc.casefold(),
                parts.path.rstrip("/"),
                urlencode(sorted(query)),
                "",
            )
        )

    except ValueError:
        return None


def posting_fingerprint(
    posting: JobPosting,
) -> str | None:
    title = normalize_text(posting.title)
    company = normalize_text(posting.company)
    location = normalize_text(posting.location)
    description = normalize_text(posting.description)

    # Avoid merging distinct vacancies solely because
    # they share a title, employer and location.
    if not title or not company or not location or len(description) < 100:
        return None

    created_date = posting.created_at.date().isoformat() if posting.created_at else ""

    if not created_date:
        return None

    payload = "|".join(
        (
            title,
            company,
            location,
            description,
            created_date,
        )
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def deduplicate_postings(
    postings: list[JobPosting],
) -> tuple[list[JobPosting], int]:
    unique: list[JobPosting] = []

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_fingerprints: set[str] = set()

    duplicates = 0

    for posting in postings:
        url = canonical_url(posting.source_url)
        fingerprint = posting_fingerprint(posting)

        is_duplicate = (
            posting.posting_id in seen_ids
            or (url is not None and url in seen_urls)
            or (fingerprint is not None and fingerprint in seen_fingerprints)
        )

        if is_duplicate:
            duplicates += 1
            continue

        seen_ids.add(posting.posting_id)

        if url:
            seen_urls.add(url)

        if fingerprint:
            seen_fingerprints.add(fingerprint)

        unique.append(posting)

    return unique, duplicates
