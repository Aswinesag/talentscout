"""Unit tests for UI adapters: safety, validation and replay loading."""

from pathlib import Path

import pytest

from talent_scout.ui.adapters import (
    ArtifactError,
    adapt_terminal_state,
    canonical_artifact_thread_id,
    list_replay_candidates,
    load_brief_artifacts,
    load_source_postings,
    safe_source_link,
)

LONDON_THREAD = "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99"

LONDON_ARTIFACT = Path("artifacts/briefs") / LONDON_THREAD


def test_canonical_thread_id_accepts_uuid():
    value = "5CD4A3AA-2F36-4A8A-9BE7-9D5F89F3F9D3"

    assert canonical_artifact_thread_id(value) == value.lower()


@pytest.mark.parametrize(
    "value",
    ["../e3dbd28b", "not-a-uuid", "", "../../etc", "e3dbd28b"],
)
def test_canonical_thread_id_rejects_non_uuid_paths(value):
    with pytest.raises(ArtifactError):
        canonical_artifact_thread_id(value)


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "ftp://example.com/posting",
        "https://user:pass@example.com/posting",
        "file:///etc/passwd",
    ],
)
def test_safe_source_link_rejects_unsafe_urls(url):
    assert safe_source_link(url) is None


def test_safe_source_link_allows_https():
    assert (
        safe_source_link("https://www.example.com/job/123")
        == "https://www.example.com/job/123"
    )


def test_adapt_terminal_state_validates_report_payload(make_ui_report):
    state = make_ui_report()

    adapted = adapt_terminal_state(state)

    assert adapted["hiring_brief"]["role"] == "Backend Developer"
    assert adapted["execution_status"] == "complete"
    assert adapted["brief_status"] == "verified"

    run_notes_source = adapted["run_notes_source"]

    assert "search_plan" in run_notes_source
    assert "retrieval_statistics" in run_notes_source
    assert "stage_timings" in run_notes_source


def test_adapt_terminal_state_rejects_invalid_brief(make_ui_report):
    state = make_ui_report()

    state["hiring_brief"]["narrative"]["summary_evidence_ids"] = [
        "exact_match.demand.count"
    ]

    with pytest.raises(ValueError):
        adapt_terminal_state(state)


def test_load_brief_artifacts_reads_verified_artifact():
    if not LONDON_ARTIFACT.is_dir():
        pytest.skip("London artifact not present in this checkout.")

    loaded = load_brief_artifacts(LONDON_ARTIFACT)

    assert loaded["brief_status"] == "verified"

    assert loaded["hiring_brief"]["role"] == "Backend Developer"

    # Historical artifacts predate the execution-status field;
    # it must stay explicitly unknown, not assumed complete.
    assert loaded["execution_status"] is None


def test_load_brief_artifacts_rejects_incompatible_schemas(tmp_path):
    (tmp_path / "hiring_brief.json").write_text(
        '{"schema_version": "1.0"}',
        encoding="utf-8",
    )

    (tmp_path / "evidence_catalog.json").write_text("{}", encoding="utf-8")

    (tmp_path / "verification_report.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ArtifactError, match="incompatible"):
        load_brief_artifacts(tmp_path)


def test_load_brief_artifacts_rejects_missing_directory(tmp_path):
    with pytest.raises(ArtifactError, match="not found"):
        load_brief_artifacts(tmp_path / "missing")


def test_load_source_postings_maps_safe_records(tmp_path):
    postings = [
        {
            "posting_id": "adzuna:gb:1",
            "title": "Backend Developer",
            "company": "Acme",
            "location": "London",
            "source_url": "https://www.example.com/job/1",
            "description": "Python role.",
            "created_at": "2026-12-01T00:00:00Z",
        },
        {
            "posting_id": "adzuna:gb:2",
            "title": "Backend Developer",
            "company": "Umbrella",
            "location": "London",
            "source_url": "javascript:alert(1)",
            "description": "Unsafe link is dropped.",
        },
    ]

    import json

    (tmp_path / "relevant_postings.json").write_text(
        json.dumps(postings),
        encoding="utf-8",
    )

    sources = load_source_postings(tmp_path)

    assert sources["adzuna:gb:1"]["url"] == "https://www.example.com/job/1"

    assert sources["adzuna:gb:2"]["url"] is None


def test_load_source_postings_handles_missing_file(tmp_path):
    assert load_source_postings(tmp_path) == {}


def test_replay_candidates_lists_brief_directories(tmp_path):
    briefs = tmp_path / "briefs" / LONDON_THREAD

    briefs.mkdir(parents=True)

    import json

    (briefs / "hiring_brief.json").write_text(
        json.dumps(
            {
                "role": "Backend Developer",
                "location": "London",
            }
        ),
        encoding="utf-8",
    )

    (tmp_path / "briefs" / "not-a-uuid").mkdir()

    candidates = list_replay_candidates(tmp_path)

    assert candidates == [(LONDON_THREAD, "Backend Developer — London")]
