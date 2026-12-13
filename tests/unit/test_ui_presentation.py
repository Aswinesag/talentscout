"""Presentation-layer regressions (Phase 6.3).

The centralized presentation module must produce natural
professional English while preserving verified values: correct
singular/plural grammar, readable country names and dates,
prominent incomplete-coverage explanations, honest zero and
single-observation compensation wording, and action-oriented
recommendation headings.
"""

from talent_scout.ui import navigation
from talent_scout.ui import session as session_module
from talent_scout.ui.presentation import (
    assessment_completeness_sentence,
    country_name,
    coverage_label,
    format_research_date,
    naturalize_statement,
    number_word,
    posting_count_sentence,
    posting_phrase,
    recommendation_heading,
    salary_unavailable_sentence,
    sidebar_status,
    single_salary_sentence,
    stage_description,
)

# ----------------------------------------------------------------------
# Grammar and counting
# ----------------------------------------------------------------------


def test_singular_posting_uses_singular_grammar():
    assert posting_phrase(1) == "one job posting"

    assert posting_phrase(0) == "no job postings"

    assert posting_phrase(12) == "12 job postings"


def test_posting_count_sentence_preserves_value():
    assert "one job posting" in posting_count_sentence(1)

    sentence = posting_count_sentence(6)

    assert "6 job postings" in sentence

    assert "matched your hiring requirements" in sentence


def test_zero_matches_never_claim_postings_were_found():
    sentence = posting_count_sentence(0)

    assert "None of the assessed" in sentence

    assert "matched your hiring requirements" not in sentence


def test_unknown_count_is_explicit_not_zero():
    sentence = posting_count_sentence(None)

    assert "was not recorded" in sentence

    assert "0" not in sentence


def test_assessment_completeness_uses_actual_counts():
    sentence = assessment_completeness_sentence(3, 20)

    assert "three of the 20" in sentence

    assert "additional research is needed" in sentence


def test_complete_assessment_coverage_needs_no_warning():
    assert assessment_completeness_sentence(20, 20) is None

    assert assessment_completeness_sentence(None, None) is None

    assert assessment_completeness_sentence(0, 0) is None


# ----------------------------------------------------------------------
# Countries, dates and coverage
# ----------------------------------------------------------------------


def test_country_names_are_readable():
    assert country_name("gb") == "United Kingdom"

    assert country_name("us") == "United States"

    assert country_name("in") == "India"

    # Unknown codes stay visible rather than being dropped.
    assert country_name("xx") == "XX"

    assert country_name("") == "Unknown location"


def test_dates_are_readable():
    formatted = format_research_date("2026-12-13T14:30:00+00:00")

    assert formatted == "13 December 2026"

    # Unparseable values pass through unchanged, never guessed.
    assert format_research_date("not-a-date") == "not-a-date"

    assert format_research_date(None) == ""


def test_coverage_labels_are_readable():
    assert coverage_label("empty") == "No matching postings found"

    assert coverage_label("sufficient") == "Sufficient coverage"

    assert coverage_label(None) == "Coverage not recorded"


# ----------------------------------------------------------------------
# Compensation wording
# ----------------------------------------------------------------------


def test_salary_unavailable_wording():
    sentence = salary_unavailable_sentence()

    assert "did not provide enough usable salary information" in sentence

    assert "0 usable salary observations" not in sentence


def test_single_salary_is_one_observation_not_a_market_range():
    sentence = single_salary_sentence("USD", 72000.0)

    assert "Only one usable salary observation" in sentence

    assert "USD 72,000" in sentence

    assert "not a reliable market salary range" in sentence


# ----------------------------------------------------------------------
# Recommendations and execution stages
# ----------------------------------------------------------------------


def test_recommendation_headings_are_action_oriented():
    assert recommendation_heading("title") == "Choose an appropriate job title"

    assert (
        recommendation_heading("compensation") == "Establish your compensation budget"
    )

    assert recommendation_heading("skills") == "Define candidate screening requirements"

    # Unknown categories degrade to readable text, not machine codes.
    assert recommendation_heading("screening_process") == "Screening process"

    assert recommendation_heading(None) == "Recommended action"


def test_execution_stages_use_plain_language():
    assert stage_description("Retrieving postings") == (
        "Searching available job postings."
    )

    assert stage_description("Synthesizing brief") == (
        "Preparing and verifying your report."
    )

    assert stage_description("Unknown stage") == ""


# ----------------------------------------------------------------------
# Historical artifact grammar repair
# ----------------------------------------------------------------------


def test_naturalize_statement_fixes_known_singular_patterns():
    assert (
        naturalize_statement(
            "The exact-match sample contains 1 confirmed job postings."
        )
        == "The exact-match sample contains one confirmed job posting."
    )

    assert (
        naturalize_statement(
            "The exact-match sample contains 1 identified employers, "
            "with employer information available for 1 of 1 postings."
        )
        == "The exact-match sample contains one identified employer, "
        "with employer information available for 1 of 1 postings."
    )


def test_naturalize_statement_preserves_verified_values():
    original = "The exact-match sample contains 12 confirmed job postings."

    assert naturalize_statement(original) == original


# ----------------------------------------------------------------------
# Sidebar status consistency
# ----------------------------------------------------------------------


def make_session() -> session_module.UISession:
    return session_module.UISession()


def test_sidebar_shows_report_status_when_report_is_visible():
    session = make_session()

    session.result = {"hiring_brief": {}}

    session.execution_status = "complete"

    session.execution = "finished"

    pills = " ".join(sidebar_status(session))

    assert "EXECUTION COMPLETE" in pills

    assert "NO REPORT LOADED" not in pills


def test_sidebar_fresh_run_without_status_is_not_unknown():
    session = make_session()

    session.result = {"hiring_brief": {}}

    session.execution = "finished"

    # A fresh live execution must never present UNKNOWN: a missing
    # status is surfaced without inventing metadata.
    pills = " ".join(sidebar_status(session))

    assert "STATUS NOT RECORDED" in pills

    assert "UNKNOWN" not in pills


def test_sidebar_historical_artifact_preserves_uncertainty():
    session = make_session()

    session.result = {"hiring_brief": {}}

    session.replay = True

    session.replay_label = "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99"

    session.execution_status = "unknown"

    pills = " ".join(sidebar_status(session))

    assert "HISTORICAL RESEARCH" in pills

    assert "STATUS NOT RECORDED" in pills


def test_sidebar_partial_research_shows_incomplete_not_loaded():
    session = make_session()

    session.partial_research = {"errors": ["generate_hiring_brief: ValueError."]}

    session.execution = "finished"

    pills = " ".join(sidebar_status(session))

    assert "RESEARCH INCOMPLETE" in pills

    assert "NO REPORT LOADED" not in pills


def test_sidebar_active_run_shows_stage_not_report_status():
    session = make_session()

    session.execution = "running"

    session.stage = "Retrieving postings"

    pills = " ".join(sidebar_status(session))

    assert "RESEARCH ACTIVE" in pills

    assert "RETRIEVING POSTINGS" in pills


def test_sidebar_empty_session_shows_no_report_loaded():
    pills = " ".join(sidebar_status(make_session()))

    assert "NO REPORT LOADED" in pills


# ----------------------------------------------------------------------
# Navigation model
# ----------------------------------------------------------------------


def test_navigation_resolves_page_from_group_selection():
    assert (
        navigation.resolve_page({"ts_nav_market": ["Compensation"]}) == "Compensation"
    )

    assert navigation.resolve_page({}) == navigation.DEFAULT_PAGE

    assert (
        navigation.resolve_page(
            {"ts_nav_research": [], "ts_nav_details": ["Research notes"]}
        )
        == "Research notes"
    )


def test_navigation_clear_other_groups_is_exclusive():
    store = {
        "ts_nav_research": ["Research overview"],
        "ts_nav_market": ["Skills"],
        "ts_nav_details": [],
    }

    navigation.clear_other_groups(store, "market")

    assert store["ts_nav_research"] == []

    assert store["ts_nav_market"] == ["Skills"]

    assert store["ts_nav_details"] == []


# ----------------------------------------------------------------------
# Number words
# ----------------------------------------------------------------------


def test_number_words_for_small_counts():
    assert number_word(0) == "no"

    assert number_word(3) == "three"

    assert number_word(20) == "20"

    assert number_word(1) == "one"


# ----------------------------------------------------------------------
# Live terminal coverage explanation (Phase 6.2/6.3 correction)
# ----------------------------------------------------------------------


def test_incomplete_coverage_folds_in_confirmed_matches():
    """The 3-of-20 explanation names the confirmed match count in
    one coherent sentence, generated from actual values."""

    sentence = assessment_completeness_sentence(3, 20, matched=1)

    assert (
        "We completed three of the 20 job posting assessments and "
        "identified one job posting that matched your hiring "
        "requirements" in sentence
    )

    assert "additional research is needed" in sentence


def test_incomplete_coverage_plural_matches_use_actual_counts():
    sentence = assessment_completeness_sentence(3, 20, matched=6)

    assert "identified 6 job postings" in sentence


def test_incomplete_coverage_without_match_count_is_unchanged():
    sentence = assessment_completeness_sentence(3, 20)

    assert "three of the 20" in sentence

    assert "matched your hiring requirements" not in sentence


def test_complete_coverage_has_no_match_clause():
    assert assessment_completeness_sentence(20, 20, matched=6) is None
