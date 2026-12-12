# ruff: noqa: E402
from dotenv import load_dotenv

load_dotenv(override=True)

import importlib
import platform
import sys
from importlib.metadata import version

from talent_scout.config import get_settings

PACKAGES = {
    "langgraph": "langgraph",
    "langchain": "langchain",
    "langchain-core": "langchain_core",
    "langchain-groq": "langchain_groq",
    "groq": "groq",
    "pydantic": "pydantic",
    "pydantic-settings": "pydantic_settings",
    "httpx": "httpx",
    "tenacity": "tenacity",
    "numpy": "numpy",
    "streamlit": "streamlit",
    "langgraph-checkpoint-sqlite": ("langgraph.checkpoint.sqlite"),
    "pytest": "pytest",
    "respx": "respx",
}


def main() -> int:
    print("=" * 60)
    print("TALENTSCOUT | ENVIRONMENT VERIFICATION")
    print("=" * 60)

    print(f"OS: {platform.platform()}")
    print(f"Python: {platform.python_version()}")
    print(f"Executable: {sys.executable}")

    if sys.version_info[:2] != (3, 12):
        print("[FAIL] Python 3.12 is required.")
        return 1

    failures = []

    print("\nDependency verification:")

    for distribution, module in PACKAGES.items():
        try:
            importlib.import_module(module)

            print(f"[PASS] {distribution}: {version(distribution)}")

        except Exception as exc:
            failures.append(distribution)

            print(f"[FAIL] {distribution}: {type(exc).__name__}")

    if failures:
        print("\nFailed dependencies:")
        print(", ".join(failures))
        return 1

    try:
        settings = get_settings()

        settings.validate_llm_credentials()
        settings.validate_jobs_credentials()

        print("\nConfiguration verification:")

        print(f"Application: {settings.app_name}")
        print(f"Environment: {settings.app_env}")
        print(f"LLM provider: {settings.llm_provider}")
        print(f"Groq model: {settings.groq_model}")

        print("Groq credentials: CONFIGURED")
        print("Adzuna credentials: CONFIGURED")

        print(f"Target postings: {settings.search_target_postings}")

        print(f"Maximum search retries: {settings.search_max_retries}")

    except Exception as exc:
        print(f"[FAIL] Configuration: {type(exc).__name__}")
        return 1

    print("\nENVIRONMENT SMOKE TEST: PASSED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
