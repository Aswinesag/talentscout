from types import SimpleNamespace

from langgraph.types import Command

from talent_scout.graph.builder import build_graph
from talent_scout.schemas.clarification import IntakeResult
from talent_scout.schemas.request import HiringRequest
from talent_scout.schemas.search import TitleProposal


class ScriptedModel:
    """Deterministic model used exclusively for testing."""

    def __init__(self, results):
        self.results = iter(results)

    def with_structured_output(
        self,
        schema,
        **kwargs,
    ):
        return self

    def invoke(self, messages):
        result = next(self.results)

        if isinstance(result, Exception):
            raise result

        return result


def make_intake(
    clear: bool,
) -> IntakeResult:
    return IntakeResult(
        request=HiringRequest(
            role=("Software Engineer" if clear else "Engineer"),
            location=("Austin" if clear else "Texas"),
            country_code="us",
            seniority=None,
            work_mode=None,
            currency=None,
            details=[],
        ),
        questions=(
            []
            if clear
            else [
                "Which engineering discipline?",
                "Which city or statewide scope?",
            ]
        ),
        assumptions=[],
    )


def graph_for(*results):
    settings = SimpleNamespace(
        max_clarification_rounds=2,
        search_lookback_days=30,
        search_target_postings=250,
        search_min_postings=50,
        relevance_tokens_per_minute=6000,
        relevance_requests_per_minute=20,
        relevance_max_wait_seconds=120.0,
        groq_model="test-primary",
        skill_model="",
        synthesis_model="",
    )

    settings.resolved_relevance_model = lambda: "test-primary"
    settings.resolved_skill_model = lambda: "test-primary"
    settings.resolved_synthesis_model = lambda: "test-primary"

    return build_graph(
        settings=settings,
        llm=ScriptedModel(results),
    )


def thread_config(thread_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id,
        }
    }


def test_clear_request():
    graph = graph_for(
        make_intake(True),
        TitleProposal(title_variants=["Software Developer"]),
    )

    result = graph.invoke(
        {
            "raw_request": ("Software Engineer in Austin"),
        },
        config=thread_config("clear"),
    )

    assert result["status"] == "ready"

    assert not result.get("__interrupt__")

    assert result["search_plan"].location == "Austin"

    assert result["search_plan"].primary_title == "Software Engineer"

    assert "Software Developer" in result["search_plan"].title_variants


def test_native_interrupt():
    graph = graph_for(make_intake(False))

    config = thread_config("interrupt")

    result = graph.invoke(
        {"raw_request": "Engineer in Texas"},
        config=config,
    )

    assert result.get("__interrupt__")

    interruption = result["__interrupt__"][0]

    assert interruption.value["kind"] == "clarification"

    assert len(interruption.value["questions"]) == 2

    snapshot = graph.get_state(config)

    assert snapshot.next == ("clarify",)


def test_resume_same_thread():
    graph = graph_for(
        make_intake(False),
        make_intake(True),
        TitleProposal(title_variants=[]),
    )

    config = thread_config("resume")

    result = graph.invoke(
        {"raw_request": "Engineer in Texas"},
        config=config,
    )

    assert result.get("__interrupt__")

    result = graph.invoke(
        Command(
            resume=[
                "Software engineering",
                "Austin",
            ]
        ),
        config=config,
    )

    assert result["status"] == "ready"

    assert result["clarification_rounds"] == 1

    assert len(result["clarification_history"]) == 1

    assert result["clarification_history"][0].answers == [
        "Software engineering",
        "Austin",
    ]

    assert result["search_plan"].location == "Austin"


def test_vague_answers_stop():
    graph = graph_for(
        make_intake(False),
        make_intake(False),
        make_intake(False),
    )

    config = thread_config("vague")

    result = graph.invoke(
        {"raw_request": "Engineer in Texas"},
        config=config,
    )

    for _ in range(2):
        assert result.get("__interrupt__")

        result = graph.invoke(
            Command(
                resume=[
                    "Not sure",
                    "Anywhere",
                ]
            ),
            config=config,
        )

    assert result["status"] == "needs_input"

    assert result["clarification_rounds"] == 2

    assert "search_plan" not in result

    assert not result.get("__interrupt__")


def test_invalid_resume_payload():
    graph = graph_for(make_intake(False))

    config = thread_config("invalid-resume")

    result = graph.invoke(
        {"raw_request": "Engineer in Texas"},
        config=config,
    )

    assert result.get("__interrupt__")

    result = graph.invoke(
        Command(resume="Software Engineer"),
        config=config,
    )

    assert result["status"] == "needs_input"
    assert "search_plan" not in result


def test_thread_isolation():
    graph = graph_for(
        make_intake(False),
        make_intake(True),
        TitleProposal(title_variants=[]),
    )

    first_config = thread_config("thread-a")
    second_config = thread_config("thread-b")

    first_result = graph.invoke(
        {"raw_request": "Engineer in Texas"},
        config=first_config,
    )

    assert first_result.get("__interrupt__")

    second_result = graph.invoke(
        {"raw_request": ("Software Engineer in Austin")},
        config=second_config,
    )

    assert second_result["status"] == "ready"

    first_snapshot = graph.get_state(first_config)

    second_snapshot = graph.get_state(second_config)

    assert first_snapshot.next == ("clarify",)
    assert second_snapshot.next == ()

    assert first_snapshot.values["raw_request"] == "Engineer in Texas"

    assert second_snapshot.values["raw_request"] == "Software Engineer in Austin"


def test_model_failure():
    graph = graph_for(RuntimeError("Simulated provider failure"))

    result = graph.invoke(
        {"raw_request": ("Software Engineer in Austin")},
        config=thread_config("failure"),
    )

    assert result["status"] == "failed"

    assert result["errors"]

    assert "search_plan" not in result


def test_title_deduplication():
    graph = graph_for(
        make_intake(True),
        TitleProposal(
            title_variants=[
                "Software Engineer",
                "software engineer",
                "Software Developer",
                "Software Developer",
                "",
            ]
        ),
    )

    result = graph.invoke(
        {"raw_request": ("Software Engineer in Austin")},
        config=thread_config("dedup"),
    )

    assert result["status"] == "ready"

    assert result["search_plan"].title_variants == [
        "Software Engineer",
        "Software Developer",
    ]


def test_missing_required_fields():
    incomplete = IntakeResult(
        request=HiringRequest(
            role=None,
            location=None,
            country_code=None,
            seniority=None,
            work_mode=None,
            currency=None,
            details=[],
        ),
        questions=[],
        assumptions=[],
    )

    graph = graph_for(incomplete)

    result = graph.invoke(
        {"raw_request": "Find some jobs"},
        config=thread_config("incomplete"),
    )

    assert result.get("__interrupt__")

    questions = result["__interrupt__"][0].value["questions"]

    assert len(questions) >= 2

    assert len(questions) <= 3
