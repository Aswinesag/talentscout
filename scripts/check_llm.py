from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from talent_scout.config import get_settings
from talent_scout.providers.llm import create_llm


class HiringRequestProbe(BaseModel):
    role: str = Field(description="Requested job title.")

    location: str = Field(description="Requested city or region.")

    seniority: str | None = Field(
        default=None,
        description="Seniority if explicitly specified.",
    )


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return their product."""
    return a * b


def main() -> int:
    print("=" * 60)
    print("TALENTSCOUT | LLM CAPABILITY VERIFICATION")
    print("=" * 60)

    stage = "Initialization"

    try:
        settings = get_settings()
        llm = create_llm(settings)

        model_name = (
            settings.gemini_model
            if settings.llm_provider == "gemini"
            else settings.groq_model
        )

        print(f"Provider: {settings.llm_provider}")
        print(f"Model: {model_name}")

        # Test A: Basic invocation
        stage = "Basic invocation"

        print("\nTEST A: Basic invocation")

        response = llm.invoke("Reply with the single word READY.")

        if not response.content:
            raise RuntimeError("Empty model response.")

        print(f"Response: {response.content}")
        print("[PASS] Model invocation")

        # Test B: Structured output
        stage = "Structured output"

        print("\nTEST B: Pydantic structured output")

        structured_llm = llm.with_structured_output(HiringRequestProbe)

        result = structured_llm.invoke(
            "Extract the hiring request: "
            "Senior Data Analyst in Bangalore. "
            "Do not invent unspecified information."
        )

        if not isinstance(result, HiringRequestProbe):
            raise TypeError("Expected a validated Pydantic object.")

        if "data analyst" not in result.role.lower():
            raise ValueError("Incorrect role extraction.")

        if result.location.lower() not in {
            "bangalore",
            "bengaluru",
        }:
            raise ValueError("Incorrect location extraction.")

        if not result.seniority or ("senior" not in result.seniority.lower()):
            raise ValueError("Incorrect seniority extraction.")

        print(result.model_dump_json(indent=2))
        print("[PASS] Pydantic structured output")

        # Test C: Model-driven tool calling
        stage = "Tool calling"

        print("\nTEST C: Model-driven tool calling")

        tool_llm = llm.bind_tools([multiply])

        messages = [
            HumanMessage(
                content=(
                    "Use the multiply tool to calculate "
                    "127 multiplied by 349. "
                    "You must call the tool before answering."
                )
            )
        ]

        tool_response = tool_llm.invoke(messages)

        if not tool_response.tool_calls:
            raise RuntimeError("The model did not generate a tool call.")

        messages.append(tool_response)

        verified_call = False

        for call in tool_response.tool_calls:
            if call["name"] != "multiply":
                raise RuntimeError("Unexpected tool requested.")

            arguments = call["args"]

            if sorted(arguments.values()) != [127, 349]:
                raise ValueError("Incorrect tool arguments.")

            output = multiply.invoke(arguments)

            if output != 44323:
                raise ValueError("Unexpected tool execution result.")

            print(f"Tool selected: {call['name']}")
            print(f"Arguments: {arguments}")
            print(f"Tool result: {output}")

            messages.append(
                ToolMessage(
                    content=str(output),
                    tool_call_id=call["id"],
                )
            )

            verified_call = True

        if not verified_call:
            raise RuntimeError("No valid tool execution occurred.")

        final_response = tool_llm.invoke(messages)

        normalized_content = str(final_response.content).replace(",", "")

        if final_response.tool_calls or "44323" not in normalized_content:
            raise RuntimeError("Model failed to consume the tool result.")

        print(f"Final response: {final_response.content}")
        print("[PASS] Tool calling and result processing")

    except Exception as exc:
        print(f"\n[FAIL] Stage: {stage}")
        print(f"Error type: {type(exc).__name__}")

        print(
            "Check model availability, credentials, "
            "API quotas and provider compatibility."
        )

        return 1

    print("\nLLM CAPABILITY SMOKE TEST: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
