# ruff: noqa: E402
from dotenv import load_dotenv

load_dotenv(override=True)

import time
from collections.abc import Callable

from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, ConfigDict, Field

from talent_scout.config import Settings, get_settings
from talent_scout.providers.llm import create_llm


class HiringRequestProbe(BaseModel):
    """Schema used to verify structured extraction."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(description="Requested job title.")

    location: str = Field(description="Requested city or region.")

    seniority: str | None = Field(
        description=("Explicitly specified seniority, or null when unspecified."),
    )


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return their product."""
    return a * b


def extract_text(content: str | list) -> str:
    """Extract readable text from model content."""

    if isinstance(content, str):
        return content.strip()

    parts = []

    for block in content:
        if isinstance(block, str):
            parts.append(block)

        elif isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(block.get("text", ""))

    return "\n".join(parts).strip()


def sanitize_error(
    exc: Exception,
    settings: Settings,
) -> str:
    """Prevent configured secrets from entering logs."""

    message = str(exc)

    secrets = (
        settings.groq_api_key,
        settings.adzuna_app_id,
        settings.adzuna_app_key,
    )

    for secret in secrets:
        value = secret.get_secret_value()

        if value:
            message = message.replace(
                value,
                "[REDACTED]",
            )

    return message


def test_basic_invocation(
    llm: ChatGroq,
) -> None:
    """Verify authentication and basic generation."""

    response = llm.invoke("Reply with exactly one word: READY")

    text = extract_text(response.content)

    if text.upper() != "READY":
        raise ValueError(f"Unexpected response: {text}")

    print(f"Response: {text}")


def validate_hiring_request(
    result: HiringRequestProbe,
) -> None:
    """Validate semantic correctness of extracted data."""

    if not isinstance(result, HiringRequestProbe):
        raise TypeError("Expected a validated Pydantic object.")

    if "data analyst" not in result.role.lower():
        raise ValueError("Incorrect role extraction.")

    if result.location.lower() not in {
        "bangalore",
        "bengaluru",
    }:
        raise ValueError("Incorrect location extraction.")

    if not result.seniority or "senior" not in result.seniority.lower():
        raise ValueError("Incorrect seniority extraction.")


def test_structured_output(
    llm: ChatGroq,
    method: str,
) -> None:
    """Verify Pydantic structured output."""

    structured_llm = llm.with_structured_output(
        HiringRequestProbe,
        method=method,
    )

    result = structured_llm.invoke(
        "Extract the hiring request from this text: "
        "Senior Data Analyst in Bangalore. "
        "Use only explicitly stated information."
    )

    validate_hiring_request(result)

    print(f"Method: {method}")
    print(result.model_dump_json(indent=2))


def test_tool_calling(
    llm: ChatGroq,
) -> None:
    """Verify model-selected local tool execution."""

    tool_llm = llm.bind_tools([multiply])

    messages = [
        HumanMessage(
            content=(
                "Use the multiply tool to calculate "
                "127 multiplied by 349. "
                "Call the tool before answering."
            )
        )
    ]

    response = tool_llm.invoke(messages)

    if not response.tool_calls:
        raise RuntimeError("Model did not generate a tool call.")

    messages.append(response)

    for call in response.tool_calls:
        if call["name"] != "multiply":
            raise RuntimeError("Unexpected tool requested.")

        arguments = call["args"]

        if set(arguments) != {"a", "b"}:
            raise ValueError("Invalid tool argument schema.")

        if sorted(arguments.values()) != [127, 349]:
            raise ValueError("Incorrect tool arguments.")

        result = multiply.invoke(arguments)

        if result != 44323:
            raise ValueError("Incorrect tool execution result.")

        print(f"Tool selected: {call['name']}")
        print(f"Arguments: {arguments}")
        print(f"Tool result: {result}")

        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=call["id"],
                name=call["name"],
            )
        )

    final_response = tool_llm.invoke(messages)

    if final_response.tool_calls:
        raise RuntimeError("Unexpected additional tool calls.")

    text = extract_text(final_response.content)

    normalized = text.replace(",", "")

    if "44323" not in normalized:
        raise RuntimeError("Model failed to consume the tool result.")

    print(f"Final response: {text}")


def run_test(
    name: str,
    test: Callable[[], None],
    settings: Settings,
) -> bool:
    """Run an independent capability test."""

    print(f"\n{name}")

    start = time.perf_counter()

    try:
        test()

    except Exception as exc:
        elapsed = time.perf_counter() - start

        print(f"[FAIL] {name}")
        print(f"Error type: {type(exc).__name__}")
        print(f"Error details: {sanitize_error(exc, settings)}")
        print(f"Duration: {elapsed:.2f}s")

        return False

    elapsed = time.perf_counter() - start

    print(f"[PASS] {name}")
    print(f"Duration: {elapsed:.2f}s")

    return True


def main() -> int:
    print("=" * 60)
    print("TALENTSCOUT | GROQ CAPABILITY VERIFICATION")
    print("=" * 60)

    try:
        settings = get_settings()
        llm = create_llm(settings)

    except Exception as exc:
        print("[FAIL] Provider initialization")
        print(f"Error type: {type(exc).__name__}")
        print("Check GROQ_API_KEY, GROQ_MODEL and application configuration.")
        return 1

    print(f"Provider: {settings.llm_provider}")
    print(f"Model: {settings.groq_model}")
    print(f"Timeout: {settings.llm_timeout_seconds}s")
    print(f"Maximum retries: {settings.llm_max_retries}")

    tests = [
        (
            "TEST A: Basic invocation",
            lambda: test_basic_invocation(llm),
        ),
        (
            "TEST B: Native JSON schema output",
            lambda: test_structured_output(
                llm,
                "json_schema",
            ),
        ),
        (
            "TEST C: Function-calling structured output",
            lambda: test_structured_output(
                llm,
                "function_calling",
            ),
        ),
        (
            "TEST D: Model-driven tool calling",
            lambda: test_tool_calling(llm),
        ),
    ]

    results = {}

    for name, test in tests:
        results[name] = run_test(
            name,
            test,
            settings,
        )

    print("\n" + "=" * 60)
    print("CAPABILITY VERIFICATION SUMMARY")
    print("=" * 60)

    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    passed_count = sum(results.values())

    print(f"\nPassed: {passed_count}/{len(results)}")

    basic_ok = results["TEST A: Basic invocation"]

    native_schema_ok = results["TEST B: Native JSON schema output"]

    function_schema_ok = results["TEST C: Function-calling structured output"]

    tool_calling_ok = results["TEST D: Model-driven tool calling"]

    structured_ok = native_schema_ok or function_schema_ok

    if basic_ok and structured_ok and tool_calling_ok:
        preferred_method = "json_schema" if native_schema_ok else "function_calling"

        print(f"\nVerified structured output method: {preferred_method}")

        print("\nGROQ CAPABILITY SMOKE TEST: PASSED")

        return 0

    print("\nGROQ CAPABILITY SMOKE TEST: FAILED")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
