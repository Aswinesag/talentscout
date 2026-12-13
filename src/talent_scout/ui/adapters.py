"""Adapters between backend data and the UI layer.

Responsibilities:

- Adapt a terminal graph state into the validated,
  artifact-shaped result the workspace renders.
- Load existing verified artifact directories for offline
  artifact inspection mode (never writing to them).
- Extract safe source links from normalized postings, reusing
  the backend's URL validation.

No analytics are recomputed here: every number rendered by the
workspace originates from validated backend schemas.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from talent_scout.processing.normalization import safe_url
from talent_scout.schemas.brief import EvidenceCatalog, HiringBrief
from talent_scout.schemas.intelligence import MarketIntelligence

BRIEF_FILES = (
    "hiring_brief.json",
    "evidence_catalog.json",
    "verification_report.json",
)

# Verification-failure conditions are recorded as fixed backend
# diagnostic strings. The primary user-facing message stays
# non-technical; the sanitized diagnostics remain available in a
# secondary developer inspection section.
FAILURE_MESSAGES = {
    "EvidenceVerificationError": (
        "We completed part of your research, but could not verify "
        "the final report. The available research results have "
        "been preserved. Please try again or adjust your hiring "
        "requirements."
    ),
}

GENERIC_FAILURE_MESSAGE = (
    "We completed part of your research, but the run ended "
    "before a verified report could be produced. The available "
    "research results have been preserved. Please try again or "
    "adjust your hiring requirements."
)

ZERO_MATCH_MESSAGE = (
    "We assessed the available job postings, but none could be "
    "confirmed as matching your hiring requirements. There is "
    "insufficient evidence to establish reliable compensation "
    "or skill recommendations."
)


def humanize_failure(errors: list[str] | None) -> str:
    """Map sanitized backend error categories to analyst language."""

    for error in errors or []:
        for token, message in FAILURE_MESSAGES.items():
            if token in error:
                return message

    return GENERIC_FAILURE_MESSAGE


def zero_match_summary(
    retrieval_statistics: dict[str, Any] | None,
) -> str | None:
    """Human explanation for a verified zero-confirmed-match run."""

    statistics = retrieval_statistics or {}

    try:
        relevant = int(statistics.get("relevant_postings", 0))

    except (TypeError, ValueError):
        return None

    if relevant != 0:
        return None

    assessed = statistics.get("completed_assessments")

    if assessed is None:
        return ZERO_MATCH_MESSAGE

    # A run with zero completed assessments must never be
    # described as assessments finding no matches.
    if assessed == 0:
        retained = statistics.get("retained_postings")

        if isinstance(retained, int) and retained > 0:
            return (
                f"We could not complete any of the {retained} job "
                "posting assessments, so no posting could be "
                "confirmed as matching your hiring requirements. "
                "There is insufficient evidence to establish "
                "reliable compensation or skill recommendations."
            )

        return (
            "No job posting assessments could be completed, so no "
            "posting could be confirmed as matching your hiring "
            "requirements. There is insufficient evidence to "
            "establish reliable compensation or skill "
            "recommendations."
        )

    return (
        f"We assessed {assessed} available job postings, but none "
        "could be confirmed as matching your hiring requirements. "
        "There is insufficient evidence to establish reliable "
        "compensation or skill recommendations."
    )


class ArtifactError(ValueError):
    """A research artifact directory could not be loaded."""


def canonical_artifact_thread_id(value: str) -> str:
    """Validate and canonicalize a thread ID used for artifact paths."""

    try:
        return str(UUID(value))

    except (ValueError, AttributeError, TypeError) as exc:
        raise ArtifactError("Research identifiers must be canonical UUIDs.") from exc


def safe_source_link(url: Any) -> str | None:
    """Return the URL only when it passes backend validation."""

    return safe_url(url)


def adapt_terminal_state(state: dict[str, Any]) -> dict[str, Any]:
    """Adapt a terminal graph state into the render result.

    The graph's reporting node produces the verified artifact
    payload directly; this function validates the essential
    records so the UI renders only backend-verified data.
    """

    brief = HiringBrief.model_validate(state["hiring_brief"])

    catalog = EvidenceCatalog.model_validate(state["evidence_catalog"])

    # The verified brief export requires the market intelligence
    # record; a verified run must therefore always carry it here so
    # artifact persistence cannot silently fail for verified runs.
    market_intelligence = MarketIntelligence.model_validate(
        state["market_intelligence"]
    )

    return {
        "hiring_brief": brief.model_dump(mode="json"),
        "evidence_catalog": catalog.model_dump(mode="json"),
        "market_intelligence": market_intelligence.model_dump(mode="json"),
        "brief_selection": state.get("brief_selection", {}),
        "synthesis_statistics": state.get("synthesis_statistics", {}),
        "brief_verification": state.get("brief_verification", {}),
        "brief_status": state.get("brief_status"),
        "execution_status": state.get("execution_status"),
        "run_notes_source": {
            "search_plan": state.get("search_plan", {}),
            "search_attempts": state.get("search_attempts", []),
            "assumptions": state.get("assumptions", []),
            "retrieval_statistics": state.get("retrieval_statistics", {}),
            "relevance_inference_statistics": state.get(
                "relevance_inference_statistics", {}
            ),
            "skill_inference_statistics": state.get("skill_inference_statistics", {}),
            "stage_timings": state.get("stage_timings", {}),
            "cohort_statistics": state.get("cohort_statistics", {}),
        },
    }


def adapt_partial_state(state: dict[str, Any]) -> dict[str, Any]:
    """Adapt a failed terminal graph state for inspection.

    Preserves every available research result after the hiring
    brief could not be produced or verified: retrieval results,
    relevance assessments, market analytics, completed skill
    assessments and sanitized failure information. Nothing here
    is presented as a verified hiring brief, and no provider
    requests are restarted.
    """

    statistics = state.get("retrieval_statistics") or {}

    market_intelligence: dict[str, Any] | None = None

    raw_intelligence = state.get("market_intelligence")

    if raw_intelligence:
        try:
            market_intelligence = MarketIntelligence.model_validate(
                raw_intelligence
            ).model_dump(mode="json")

        except ValidationError:
            market_intelligence = None

    errors = [str(error) for error in state.get("errors", []) if isinstance(error, str)]

    raw_by_id: dict[str, dict[str, Any]] = {}

    for record in state.get("raw_postings", []) or []:
        if isinstance(record, dict) and record.get("posting_id"):
            raw_by_id[record["posting_id"]] = record

    decisions = []

    for record in state.get("relevance_decisions", []):
        if not isinstance(record, dict):
            continue

        source = raw_by_id.get(record.get("posting_id"), {})

        decisions.append(
            {
                "posting_id": record.get("posting_id"),
                "title": source.get("title") or "Untitled posting",
                "company": source.get("company") or "Unknown employer",
                "verdict": record.get("verdict"),
                "occupational_verdict": record.get("occupational_verdict"),
                "execution_status": record.get("execution_status"),
            }
        )

    skills = []

    for record in state.get("skill_assessments", []):
        if not isinstance(record, dict):
            continue

        skills.append(
            {
                "posting_id": record.get("posting_id"),
                "execution_status": record.get("execution_status"),
                "verified_skills": len(record.get("skills", []) or []),
            }
        )

    return {
        "partial": True,
        "brief_status": None,
        "execution_status": "failed",
        "status": state.get("status"),
        "raw_request": state.get("raw_request", ""),
        "human_message": humanize_failure(errors),
        "zero_match_message": zero_match_summary(statistics),
        "errors": errors,
        "retrieval_statistics": statistics,
        "search_plan": state.get("search_plan") or {},
        "search_attempts": state.get("search_attempts", []),
        "retrieval_warnings": state.get("retrieval_warnings", []),
        "assumptions": state.get("assumptions", []),
        "clarification_history": state.get("clarification_history", []),
        "relevance_decisions": decisions,
        "skill_assessments": skills,
        "retained_postings": len(state.get("raw_postings", []) or []),
        "relevant_postings": list(state.get("relevant_postings", []) or []),
        "occupational_postings": list(state.get("occupational_postings", []) or []),
        "market_intelligence": market_intelligence,
        "stage_timings": state.get("stage_timings", {}),
        "relevance_inference_statistics": state.get(
            "relevance_inference_statistics", {}
        ),
        "skill_inference_statistics": state.get("skill_inference_statistics", {}),
    }


def load_brief_artifacts(directory: Path) -> dict[str, Any]:
    """Load a verified brief artifact directory (read-only).

    Raises :class:`ArtifactError` when the directory is missing,
    incomplete or incompatible with the current report schemas.
    """

    if not directory.is_dir():
        raise ArtifactError(f"Artifact directory not found: {directory.name}")

    loaded: dict[str, Any] = {}

    for filename in BRIEF_FILES:
        path = directory / filename

        if not path.is_file():
            raise ArtifactError(f"Missing artifact file: {filename}")

        try:
            loaded[Path(filename).stem] = json.loads(path.read_text(encoding="utf-8"))

        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Artifact file {filename} could not be read.") from exc

    try:
        brief = HiringBrief.model_validate(loaded["hiring_brief"])
        catalog = EvidenceCatalog.model_validate(loaded["evidence_catalog"])

    except ValidationError as exc:
        raise ArtifactError(
            "Artifacts are incompatible with the current report "
            "schemas; this research run predates a schema change."
        ) from exc

    verification = loaded["verification_report"]

    # Execution completeness lives in the export manifest for runs
    # exported since the execution-status field was introduced.
    # Historical artifacts without it stay genuinely unknown.
    execution_status = loaded["hiring_brief"].get("execution_status")

    if execution_status is None:
        manifest_path = directory / "manifest.json"

        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            except (OSError, json.JSONDecodeError):
                manifest = {}

            status = manifest.get("execution_status")

            if isinstance(status, str):
                execution_status = status

    return {
        "hiring_brief": brief.model_dump(mode="json"),
        "evidence_catalog": catalog.model_dump(mode="json"),
        "brief_verification": verification,
        "brief_status": "verified",
        # Historical artifacts predate the execution-status field;
        # completeness is unknown rather than assumed.
        "execution_status": execution_status,
        "synthesis_statistics": {},
        "brief_selection": {},
        "run_notes_source": {},
    }


def load_source_postings(retrieval_dir: Path) -> dict[str, dict[str, Any]]:
    """Load normalized postings for source inspection (read-only).

    Returns a mapping from posting ID to a minimal, safe source
    record. Missing files yield an empty mapping; the evidence
    explorer degrades to evidence-only inspection.
    """

    path = retrieval_dir / "relevant_postings.json"

    if not path.is_file():
        return {}

    try:
        records = json.loads(path.read_text(encoding="utf-8"))

    except (OSError, json.JSONDecodeError):
        return {}

    if not isinstance(records, list):
        return {}

    sources: dict[str, dict[str, Any]] = {}

    for record in records:
        if not isinstance(record, dict):
            continue

        posting_id = record.get("posting_id")

        if not posting_id:
            continue

        sources[posting_id] = {
            "posting_id": posting_id,
            "title": record.get("title") or "Untitled posting",
            "company": record.get("company") or "Unknown employer",
            "location": record.get("location") or "Unknown location",
            "url": safe_source_link(record.get("source_url")),
            "description": record.get("description") or "",
            "created": record.get("created_at"),
        }

    return sources


def list_replay_candidates(root: Path) -> list[tuple[str, str]]:
    """List verified brief artifact directories available for replay."""

    briefs_root = root / "briefs"

    if not briefs_root.is_dir():
        return []

    candidates = []

    for directory in sorted(briefs_root.iterdir()):
        if not directory.is_dir():
            continue

        if not (directory / "hiring_brief.json").is_file():
            continue

        try:
            brief = json.loads(
                (directory / "hiring_brief.json").read_text(encoding="utf-8")
            )

        except (OSError, json.JSONDecodeError):
            continue

        role = brief.get("role", "Unknown role")
        location = brief.get("location", "Unknown location")

        candidates.append((directory.name, f"{role} — {location}"))

    return candidates
