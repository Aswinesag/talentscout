from typing import Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv(override=True)

MODEL_ID = "qwen/qwen3.8-27b"

POSTING_SOURCE = """Posting ID: test-001
Title: Data Analyst
Location: London, United Kingdom
Description:
We are hiring a Data Analyst with experience
in SQL, Python and Power BI."""

HIRING_REQUEST = "Data Analyst in London, United Kingdom."


class PostingAssessment(BaseModel):
    posting_id: str
    relevance: Literal["match", "mismatch", "unknown"]
    evidence: list[str] = Field(min_length=1, max_length=5)
    reason: str


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def main() -> None:
    print(f"Testing model: {MODEL_ID}")

    model = ChatGroq(
        model=MODEL_ID,
        temperature=0,
        max_retries=0,
        timeout=60,
    )

    structured_model = model.with_structured_output(
        PostingAssessment,
        method="json_schema",
        include_raw=True,
    )

    result = structured_model.invoke(
        [
            (
                "system",
                "Assess the job posting against the hiring request. "
                "Use only evidence explicitly present in the posting. "
                "Evidence must be quoted verbatim. "
                "Do not invent qualifications or locations. "
                "Quote meaningful posting content rather than "
                "the posting identifier.",
            ),
            (
                "human",
                f"Hiring request:\n{HIRING_REQUEST}\n\n"
                f"Job posting:\n{POSTING_SOURCE}",
            ),
        ]
    )

    raw = result.get("raw")

    print("\nToken usage:")
    print(getattr(raw, "usage_metadata", None))

    print("\nResponse metadata:")
    print(getattr(raw, "response_metadata", None))

    if result.get("parsing_error"):
        raise RuntimeError(
            f"Structured parsing failed: "
            f"{result['parsing_error']}"
        )

    assessment = result.get("parsed")

    if not isinstance(assessment, PostingAssessment):
        raise RuntimeError(
            "No valid structured assessment returned."
        )

    print("\nStructured response:")
    print(assessment.model_dump_json(indent=2))

    assert assessment.posting_id == "test-001", (
        "Posting identity mismatch."
    )

    assert assessment.relevance == "match", (
        "Incorrect relevance classification."
    )

    assert assessment.evidence, (
        "No supporting evidence returned."
    )

    normalized_source = normalize(POSTING_SOURCE)

    print("\nEvidence verification:")

    for evidence in assessment.evidence:
        normalized_evidence = normalize(evidence)

        assert normalized_evidence, (
            "Empty evidence quotation."
        )

        assert normalized_evidence in normalized_source, (
            f"Unsupported evidence: {evidence}"
        )

        print(f"  [PASS] {evidence}")

    print("\nValidation results:")
    print("  [PASS] API inference")
    print("  [PASS] Native JSON schema")
    print("  [PASS] Pydantic validation")
    print("  [PASS] Posting identity")
    print("  [PASS] Relevance classification")
    print("  [PASS] Evidence grounding")

    print("\nQWEN COMPATIBILITY SMOKE TEST: PASSED")


if __name__ == "__main__":
    main()