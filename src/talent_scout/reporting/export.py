from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from uuid import UUID

from talent_scout.processing.persistence import atomic_write_json
from talent_scout.reporting.markdown import render_markdown
from talent_scout.reporting.verification import verify_hiring_brief
from talent_scout.schemas.brief import (
    BriefSelection,
    EvidenceCatalog,
    HiringBrief,
)
from talent_scout.schemas.intelligence import MarketIntelligence


def atomic_write_text(
    path: Path,
    content: str,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)

            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_brief_artifacts(
    result: dict,
    thread_id: str,
    root: Path = Path("artifacts"),
) -> Path:
    thread_id = str(UUID(thread_id))

    brief = HiringBrief.model_validate(result["hiring_brief"])

    catalog = EvidenceCatalog.model_validate(result["evidence_catalog"])

    selection = BriefSelection.model_validate(result["brief_selection"])

    intelligence = MarketIntelligence.model_validate(result["market_intelligence"])

    if brief.run_notes.thread_id != thread_id:
        raise ValueError("Brief thread identifier mismatch.")

    verification = verify_hiring_brief(
        brief,
        catalog,
        intelligence,
        result,
    )

    expected_selection = BriefSelection(
        summary_evidence_ids=brief.narrative.summary_evidence_ids,
        demand_evidence_ids=[
            item.evidence_id for item in brief.narrative.demand_insights
        ],
        compensation_evidence_ids=[
            item.evidence_id for item in brief.narrative.compensation_insights
        ],
        skill_evidence_ids=[
            item.evidence_id for item in brief.narrative.skill_insights
        ],
    )

    if selection != expected_selection:
        raise ValueError("Export selection differs from verified narrative.")

    output = root / "briefs" / thread_id

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove the previous completion marker before
    # replacing any report files.
    manifest_path = output / "manifest.json"
    manifest_path.unlink(missing_ok=True)

    files = {
        "hiring_brief.json": brief.model_dump(mode="json"),
        "evidence_catalog.json": catalog.model_dump(mode="json"),
        "brief_selection.json": selection.model_dump(mode="json"),
        "synthesis_statistics.json": result["synthesis_statistics"],
        "verification_report.json": verification,
    }

    for filename, content in files.items():
        atomic_write_json(
            output / filename,
            content,
        )

    markdown_path = output / "hiring_brief.md"

    atomic_write_text(
        markdown_path,
        render_markdown(brief),
    )

    filenames = [
        *files.keys(),
        "hiring_brief.md",
    ]

    atomic_write_json(
        manifest_path,
        {
            "thread_id": thread_id,
            "schema_version": brief.schema_version,
            "status": "verified",
            # Execution completeness is recorded separately from
            # report verification so a verified but limited run
            # survives the export-to-replay round trip.
            "execution_status": result.get("execution_status"),
            # Sanitized task-to-model allocation for this run
            # (model identifiers only, never credentials).
            "model_allocation": result.get("model_allocation"),
            "synthesis_method": (brief.narrative.synthesis_method),
            "files": {
                filename: {
                    "sha256": file_digest(output / filename),
                    "bytes": (output / filename).stat().st_size,
                }
                for filename in filenames
            },
        },
    )

    return output
