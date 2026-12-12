# ruff: noqa: E402
from dotenv import load_dotenv

load_dotenv(override=True)

import httpx

from talent_scout.config import get_settings


def main() -> int:
    settings = get_settings()
    api_key = settings.groq_api_key.get_secret_value()

    print("=" * 60)
    print("TALENTSCOUT | GROQ API DIAGNOSTICS")
    print("=" * 60)

    if not api_key:
        print("[FAIL] GROQ_API_KEY is missing.")
        return 1

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        with httpx.Client(timeout=30) as client:
            response = client.get(
                "https://api.groq.com/openai/v1/models",
                headers=headers,
            )

        print(f"HTTP status: {response.status_code}")

        if response.status_code != 200:
            print(
                response.text.replace(
                    api_key, "[REDACTED]"
                )
            )
            return 1

        print("[PASS] Groq API authentication")

        models = response.json().get("data", [])
        model_ids = {model["id"] for model in models}

        print("\nAvailable models:")

        for model_id in sorted(model_ids):
            print(f"  {model_id}")

        print(f"\nConfigured model: {settings.groq_model}")

        if settings.groq_model not in model_ids:
            print("[FAIL] Configured model unavailable.")
            return 1

        print("[PASS] Configured model is available")

    except httpx.RequestError as exc:
        print(f"[FAIL] Network error: {type(exc).__name__}")
        return 1

    print("\nGROQ API DIAGNOSTICS: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())